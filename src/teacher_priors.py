"""Offline Minitaur-8B scenario priors and empirical-teacher probability pooling."""
from functools import lru_cache
from itertools import product
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import expit, logit, softmax

from .paths import PROCESSED_DIR
from . import preprocess_game as game_mod

TEACHER_REVISION = "7e784a8933931f4e8a6954aa0d8dae5f5b0b764d"
TEACHER_WEIGHT = 0.05


def scenario_grid():
    """Construct the discrete scenario prompts scored offline by Minitaur-8B."""
    act_q = "Press A to keep waiting or B to start evacuating."
    msg_q = "Press A to send no signal, B to signal safety, or C to signal danger."
    rows = []

    def add(task, idx, ctx, answer):
        rows.append((task, idx, f"{ctx}\n{answer}\nYou press <<"))

    for t, w, a, r in product(range(2), range(4), range(3), range(4)):
        concern = ["low", "moderate", "high", "unknown"][w]
        plan = ["already made", "not made", "unknown"][a]
        risk = ["low", "moderate", "high", "unknown"][r]
        ctx = (
            f"You are a Florida resident during a hurricane. It is survey wave {t + 1}. "
            f"You have not evacuated. Concern: {concern}. Perceived risk: {risk}. "
            f"Evacuation arrangements: {plan}. Choose what you do before the next survey."
        )
        add("ian", (((t * 4 + w) * 3 + a) * 4 + r), ctx, act_q)

    for t, z, o, k, b in product(range(4), range(3), range(4), range(3), range(3)):
        day = ["September 3-5", "September 6-7", "September 8-9", "September 10 or later"][t]
        zone = ["yes", "no", "unknown"][z]
        order = ["no confirmed orders", "mandatory only", "voluntary only", "both voluntary and mandatory"][o]
        kids = ["no children", "one or more children", "unknown number of children"][k]
        prior = ["never evacuated before", "evacuated before", "past evacuations unknown"][b]
        ctx = (
            f"Your Florida household has not evacuated in this hurricane. It is {day}. "
            f"In evacuation zone: {zone}. Orders received so far: {order}. "
            f"Household: {kids}, {prior}. What do you do today?"
        )
        add("irma", ((((t * 3 + z) * 4 + o) * 3 + k) * 3 + b), ctx, act_q)

    for t, prev, obs in product(range(4), range(4), range(7)):
        before = ["no previous turn", "no signal", "safety", "danger"][prev]
        seen = [
            "no visible signals",
            "a minority show danger, none safety",
            "at least half show danger, none safety",
            "a minority show safety, none danger",
            "at least half show safety, none danger",
            "both signals, more danger",
            "both signals, at least as much safety",
        ][obs]
        ctx = (
            f"You play an evacuation game. You do not know if there is a disaster. "
            f"Evacuating costs points. Staying during a disaster costs more. "
            f"You are still playing, about {10 * t} seconds in. Your previous signal: {before}. "
            f"Among people you follow: {seen}. Choose for the next 5 seconds."
        )
        for tag, opt in [("game", act_q), ("msg", msg_q)]:
            add(tag, (t * 4 + prev) * 7 + obs, ctx, opt)
    return rows


def score_teacher_grid(model_dir: Path | None = None):
    """Score scenario prompts using local Llama-3.1-Minitaur-8B weights if available."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(model_dir or os.environ["MINITAUR_PATH"])
    expected = json.loads((PROCESSED_DIR / "teacher_expected_weights.json").read_text(encoding="utf-8"))
    for name, meta in expected.items():
        fpath = model_path / name
        assert fpath.stat().st_size == meta["size"]
        with fpath.open("rb") as fh:
            assert hashlib.file_digest(fh, "sha256").hexdigest() == meta["sha256"]

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    answers = [tok.encode(ch, add_special_tokens=False)[0] for ch in "ABC"]
    rows = scenario_grid()
    net = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    net.requires_grad_(False)

    out = []
    with torch.inference_mode():
        for j in range(0, len(rows), 16):
            batch = rows[j : j + 16]
            tokens = tok([r[2] for r in batch], return_tensors="pt", padding=True).to("cuda")
            hidden = net.model(input_ids=tokens.input_ids, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(batch), device="cuda"), tokens.attention_mask.sum(1) - 1]
            raw = (last.float() @ net.lm_head.weight[answers].float().T).cpu()
            for (tag, idx, text), logits in zip(batch, raw):
                k = 3 if tag == "msg" else 2
                probs = logits[:k].softmax(0).tolist()
                out.append([tag, idx, *probs, *([""] * (3 - k)), text])

    with (PROCESSED_DIR / "teacher_scores.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["task", "idx", "A", "B", "C", "prompt"])
        writer.writerows(out)


def social_index(t, prev, danger, safe):
    d, s = np.nan_to_num(danger), np.nan_to_num(safe)
    obs = np.select(
        [(d > 0) & (s > 0), d > 0, s > 0],
        [np.where(d > s, 5, 6), np.where(d >= 0.5, 2, 1), np.where(s >= 0.5, 4, 3)],
        0,
    )
    return (t // 2 * 4 + prev) * 7 + obs


def survey_index(df: pd.DataFrame, task: str):
    if task == "ian":
        w = np.array([0, 0, 1, 2, 2, 3])[df.c6]
        a = np.minimum(2, df.c7.to_numpy())
        r = np.where(df.risk.isna(), 3, np.where(df.risk < 0.33, 0, np.where(df.risk < 0.67, 1, 2)))
        return ((df.t.to_numpy() * 4 + w) * 3 + a) * 4 + r
    period = np.searchsorted([3, 5, 7], df.t, side="right")
    zone = np.minimum(2, df.c3.to_numpy())
    order = (df.c4 == 0).to_numpy().astype(int) + 2 * (df.c5 == 0).to_numpy()
    k = np.where(df.c1 == 4, 2, (df.c1 > 0).astype(int))
    b = np.where(df.c2 == 6, 2, (df.c2 > 0).astype(int))
    return (((period * 3 + zone) * 4 + order) * 3 + k) * 3 + b


class CalibratedTeacher:
    """Combine empirical log-odds/log-probabilities (0.95) with Minitaur-8B priors (0.05)."""

    def __init__(self):
        score = pd.read_csv(PROCESSED_DIR / "teacher_scores.csv")
        self.table = {}
        for k, x in score.groupby("task"):
            x = x.sort_values("idx")
            assert np.array_equal(x.idx, np.arange(len(x)))
            self.table[k] = x[["A", "B", "C"] if k == "msg" else ["A", "B"]].to_numpy()
            assert np.allclose(self.table[k].sum(axis=1), 1.0, atol=1e-6)

        self.cfg = {"fixed_weight": TEACHER_WEIGHT}
        base_sources = [
            ("ian", PROCESSED_DIR / "ian_survey_base.csv"),
            ("irma", PROCESSED_DIR / "irma_survey_base.csv"),
            ("game", PROCESSED_DIR / "game_intervals_base.csv.gz"),
        ]
        for task, path in base_sources:
            data = pd.read_csv(path)
            data = data.loc[(data.split == "train") & data.y.notna()]
            if task == "game":
                data = data[data.network > 0]
                ix = social_index(data.t.to_numpy(), data.prev.to_numpy(), data.danger.to_numpy(), data.safe.to_numpy())
            else:
                ix = survey_index(data, task)
            raw = self.binary(task, ix, data.p.to_numpy())
            target = data.y.mean()
            b = brentq(lambda v: expit(raw + v).mean() - target, -50, 50)
            self.cfg[task] = dict(
                intercept=float(b),
                n=len(data),
                raw_teacher=float(self.table[task][ix, 1].mean()),
                target=float(target),
                calibrated=float(expit(raw + b).mean()),
            )
            if task == "game":
                raw_m = self.multinomial(ix, data[["m0", "m1", "m2"]].to_numpy())
                target_m = np.bincount(data.msg, minlength=3) / len(data)
                res = root(lambda v: (softmax(raw_m + np.r_[0.0, v], axis=1).mean(axis=0) - target_m)[1:], np.zeros(2))
                assert res.success
                bias = np.r_[0.0, res.x]
                self.cfg["msg"] = dict(
                    intercept=bias.tolist(),
                    n=len(data),
                    target=target_m.tolist(),
                    raw_teacher=self.table["msg"][ix].mean(axis=0).tolist(),
                    calibrated=softmax(raw_m + bias, axis=1).mean(axis=0).tolist(),
                )

    def binary(self, task, ix, p):
        w = self.cfg["fixed_weight"]
        return (1.0 - w) * logit(np.clip(p, 1e-7, 1.0 - 1e-7)) + w * logit(self.table[task][ix, 1].clip(1e-5, 1.0 - 1e-5))

    def multinomial(self, ix, m):
        w = self.cfg["fixed_weight"]
        return (1.0 - w) * np.log(m.clip(1e-7)) + w * np.log(self.table["msg"][ix].clip(1e-5))

    def survey_p(self, df, task):
        return expit(self.binary(task, survey_index(df, task), df.p.to_numpy()) + self.cfg[task]["intercept"])

    def game_p(self, pid, t, prev, degree, danger, safe, network):
        p, m = game_mod.predict_base_game(t, prev, degree, danger, safe, network)
        i = social_index(t, prev, danger, safe)
        q = expit(self.binary("game", i, p) + self.cfg["game"]["intercept"])
        u = softmax(self.multinomial(i, m) + self.cfg["msg"]["intercept"], axis=1)
        return np.where(network > 0, q, p), np.where(network[:, None] > 0, u, m)


@lru_cache(None)
def calibrated_teacher() -> CalibratedTeacher:
    obj = CalibratedTeacher()
    for task in ["ian", "irma"]:
        d = pd.read_csv(PROCESSED_DIR / f"{task}_survey.csv")
        f = d[(d.split == "train") & d.y.notna()]
        x = obj.binary(task, survey_index(f, task), f.p.to_numpy())
        b = brentq(lambda val: expit(x + val).mean() - f.y.mean(), -50, 50)
        obj.cfg[task]["intercept"] = float(b)
        obj.cfg[task]["calibrated"] = float(expit(x + b).mean())

    d = pd.read_csv(PROCESSED_DIR / "game_intervals.csv.gz")
    f = d[(d.split == "train") & (d.network > 0)]
    ix = social_index(*[f[k].to_numpy() for k in ["t", "prev", "danger", "safe"]])
    p, m = game_mod.predict(**{k: f[k].to_numpy() for k in game_mod.KEYS})
    x = obj.binary("game", ix, p)
    b = brentq(lambda val: expit(x + val).mean() - p.mean(), -50, 50)
    q = obj.multinomial(ix, m)
    bias = root(lambda val: (softmax(q + np.r_[0.0, val], axis=1).mean(0) - m.mean(0))[1:], np.zeros(2))
    assert bias.success
    obj.cfg["game2"] = dict(
        offset=float(b),
        mark_bias=np.r_[0.0, bias.x].tolist(),
        target=float(p.mean()),
        mark_target=m.mean(0).tolist(),
    )
    return obj


def game_teacher_policy(**kw):
    obj = calibrated_teacher()
    p, m = game_mod.predict(**kw)
    ix = social_index(*[kw[k] for k in ["t", "prev", "danger", "safe"]])
    a = obj.cfg["game2"]
    q = expit(obj.binary("game", ix, p) + a["offset"])
    r = softmax(obj.multinomial(ix, m) + a["mark_bias"], axis=1)
    return np.where(kw["network"] > 0, q, p), r
