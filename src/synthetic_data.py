"""Observable 155-dimensional state encoding and synthetic sequence generation."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from .model import BLOCK_LEN, NUM_FEATURES
from .paths import PROCESSED_DIR, SYNTHETIC_DIR
from . import preprocess_game as game_mod
from .regional_hazard import (
    SLOTS,
    WIND_COLS,
    environment_matrix,
    initial_population,
    load_regional_hazard,
    predict_hazard,
)
from .teacher_priors import calibrated_teacher, game_teacher_policy

CAT_COLS = [f"c{k}" for k in range(8)]
SURVEY_EXTRA = [f"x{k}" for k in range(8)]
GAME_HISTORY_COLS = game_mod.HISTORY + ["lag_danger", "lag_safe"]
TASKS = ["ian", "irma", "game", "off", "on"]


def _base_arrays(c, prev, domain_idx, z=None):
    n = len(c)
    if z is None:
        z = np.zeros((n, NUM_FEATURES), np.float32)
    z[:, 10 + domain_idx] = 1.0
    out = np.zeros((n, 9), np.int8)
    out[:, :8] = c
    out[:, 8] = prev
    return out, z


def encode_table(f: pd.DataFrame, domain: str):
    """Map survey or experimental records into categorical indices and 83 numeric features."""
    n = len(f)
    if domain in ["ian", "irma"]:
        c, z = _base_arrays(f[CAT_COLS].to_numpy(), np.where(f.t == 0, 0, 4), int(domain == "irma"))
        for k, x in [(0, f.risk.to_numpy()), (4, np.log1p(f.days.to_numpy()))]:
            z[:, k] = np.nan_to_num(x)
            z[:, k + 5] = np.isfinite(x)
        xx = f[SURVEY_EXTRA].to_numpy(dtype=float)
        z[:, 14:22] = np.nan_to_num(xx)
        z[:, 22:30] = np.isfinite(xx)
        z[np.arange(n), 69 + f.t.to_numpy()] = 1.0
        return c, z

    c, z = _base_arrays(np.broadcast_to([6, 4, 6, 3, 2, 2, 5, 3], (n, 8)), f.prev.to_numpy(), 2)
    z[:, 1] = np.log1p(f.degree)
    z[:, 6] = 1.0
    z[:, 2:4] = f[["danger", "safe"]].fillna(0)
    z[:, 7:9] = (f.degree.to_numpy() > 0)[:, None]
    z[:, 30:36] = f[GAME_HISTORY_COLS].to_numpy() / np.array([3, 3, 3, 3, 1, 1])
    z[:, 36:42] = np.column_stack(
        [f.network > 0, f.danger > 0, f.safe > 0, f.lag_danger > 0, f.lag_safe > 0, f.past_loss > 0]
    )
    return c, z


def encode_regional(cats, zone, received, step, seen, prev, weather_only=False):
    """Construct six-hour household inputs from forecasts, order receipt, and contact signals."""
    ts, env = environment_matrix()
    c, z = _base_arrays(cats, prev, 3)
    w = env[zone, step]
    z[:, 42:49] = w
    z[:, 49 + step % 4] = 1.0
    lag = step * 6 - ts[zone]
    public_now = (lag >= 0) & (not weather_only)
    got = received & public_now
    c[:, 4] = np.where(got, 0, 2)
    z[:, 1] = np.log(5.0)
    z[:, 2:4] = seen
    z[:, 6:9] = 1.0
    z[:, 4] = np.where(got, np.log1p(np.maximum(lag, 0) / 24), 0.0)
    z[:, 9] = got
    bins = np.searchsorted([6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 96], lag, side="right")
    z[np.flatnonzero(got), 53 + bins[got]] = 1.0
    z[:, 65] = public_now
    z[:, 66] = w[:, 0] > 0.4
    z[:, 67:69] = seen > 0
    return c, z


def regional_generator_rule(params, c, z, zone, step, scenario="full"):
    w = {k: z[:, 42 + j] for j, k in enumerate(WIND_COLS)}
    lag = np.where(c[:, 4] == 0, step * 6 - environment_matrix()[0][zone], np.nan)
    post = predict_hazard(params, c[:, 3], (step % 4) * 6, w, lag)
    weather = predict_hazard(params, c[:, 3], (step % 4) * 6, w, lag, "weather")
    p0 = weather if scenario == "weather" else np.where((z[:, 65] > 0) & np.isnan(lag), weather, post)

    exposure = np.column_stack((z[:, 2:4], z[:, 67:69]))
    p = expit(logit(p0) + 0.25 * (exposure @ game_mod.signal_transfer_weights()))
    send = 1.0 - 0.75 ** 0.25
    ag = np.full(len(p), 4)
    _, m = calibrated_teacher().game_p(ag, ag, c[:, 8], ag, z[:, 2], z[:, 3], np.ones_like(ag))
    q = expit(np.log(m[:, 2] / m[:, 1]) + 2.5 * (c[:, 4] == 0))
    return p, np.column_stack([np.full(len(q), 1.0 - send), send * (1.0 - q), send * q])


def pack_blocks(c, z, ix, t, p, y, m=None, msg=None, valid=None):
    ix = np.asarray(ix, dtype=int)
    t = np.asarray(t, dtype=int)
    n = ix.max() + 1

    def pad(x, shape, dtype):
        arr = np.zeros((n, BLOCK_LEN, *shape), dtype=dtype)
        arr[ix, t] = x
        return arr

    out = np.zeros((len(t), 8), np.float32)
    out[:, 0] = p
    out[:, 1] = y
    out[:, 2] = 1.0
    if m is not None:
        out[:, 3:6] = m
        out[:, 6] = msg
        out[:, 7] = valid
    return pad(c, [9], np.int8), pad(z, [NUM_FEATURES], np.float32), pad(out, [8], np.float32)


def sample_survey_blocks(name: str, n: int, seed: int):
    raw = pd.read_csv(PROCESSED_DIR / f"{name}_survey.csv")
    train = raw[raw.split == "train"].copy()
    rng = np.random.default_rng(seed)
    train["p"] = calibrated_teacher().survey_p(train, name)
    ids = rng.choice(train.pid.unique(), n)
    f = pd.DataFrame({"pid": ids, "seq": range(n)}).merge(train, on="pid").sort_values(["seq", "t"])
    f["y"] = (rng.random(len(f)) < f.p).astype(int)
    f = f[f.groupby("seq").y.cumsum().eq(f.y)]
    ix = pd.factorize(f.seq * 2 + f.t // BLOCK_LEN)[0]
    return pack_blocks(*encode_table(f, name), ix, f.t % BLOCK_LEN, f.p, f.y)


def sample_game_blocks(groups: int, seed: int):
    f = game_mod.rollout(seed, groups, policy=game_teacher_policy)
    return pack_blocks(*encode_table(f, "game"), f.pid, f.t, f.p, f.y, f[["m0", "m1", "m2"]], f.msg, f.network.gt(0))


def sample_regional_blocks(seed: int, n: int, mode: str, reach: float = 0.7):
    params = load_regional_hazard()
    cats, zone, receipt, edges, u = initial_population(seed, n, reach)
    live = np.arange(n)
    prev = np.zeros(n, np.int8)
    last = np.zeros(n, np.int8)
    cs = np.zeros((SLOTS, n, 9), np.int8)
    zs = np.zeros((SLOTS, n, NUM_FEATURES), np.float32)
    rs = np.zeros((SLOTS, n, 8), np.float32)

    for step in range(SLOTS):
        inbox = last[edges[live]]
        seen = np.column_stack(((inbox == 2).mean(1), (inbox == 1).mean(1)))
        c, z = encode_regional(cats[live], zone[live], receipt[live], step, seen, prev[live])
        p, m = regional_generator_rule(params, c, z, zone[live], step)
        y = u[step, 0, live] < p
        v = u[step, 1, live]
        msg = (v >= m[:, 0]).astype("int8") + (v >= m[:, 0] + m[:, 1]).astype("int8")
        cs[step, live] = c
        zs[step, live] = z
        rs[step, live] = np.column_stack([p, y, np.ones(len(y)), m, msg, np.ones(len(y))])
        last[live] = msg * (~y) if mode == "on" else 0
        prev[live] = 1 + msg
        live = live[~y]

    def to_blocks(arr):
        return arr.reshape(SLOTS // BLOCK_LEN, BLOCK_LEN, n, -1).transpose(0, 2, 1, 3).reshape(-1, BLOCK_LEN, arr.shape[-1])

    keep = to_blocks(rs)[:, 0, 2] > 0
    return tuple(to_blocks(a)[keep] for a in (cs, zs, rs))


def verify_synthetic_hashes():
    hashes = json.loads((SYNTHETIC_DIR / "hashes.json").read_text(encoding="utf-8"))
    assert len(hashes) == 15
    for fname, expected in hashes.items():
        actual = hashlib.sha256((SYNTHETIC_DIR / fname).read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {fname}"
    return hashes


def generate_all_synthetic():
    """Rebuild train, validation, and held-out test synthetic corpora."""
    configs = [("train", 12288, 16384, 288 * 9, 9600, 1100), ("valid", 1536, 2048, 288, 1200, 1300)]
    hashes = {}
    for split, a, b, k, n, seed in configs:
        builders = [
            ("ian", lambda: sample_survey_blocks("ian", a, seed)),
            ("irma", lambda: sample_survey_blocks("irma", b, seed + 1)),
            ("game", lambda: sample_game_blocks(k, seed + 2)),
            ("off", lambda: sample_regional_blocks(seed + 3, n, "off")),
            ("on", lambda: sample_regional_blocks(seed + 3, n, "on")),
        ]
        for name, fn in builders:
            c, z, r = fn()
            path = SYNTHETIC_DIR / f"{split}_{name}.npz"
            np.savez_compressed(path, c=c, z=z, r=r)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    rows = []
    test_specs = [("on", 192, 24, 881103), ("off", 192, 24, 881103), ("game", 2592, 288, 881102), ("ian", 12288, 1536, 881100), ("irma", 16384, 2048, 881101)]
    for task, a, b, s in test_specs:
        n = (a + b) // 4
        if task in ["on", "off"]:
            total_n = n * 50
            c, z, r = sample_regional_blocks(s, total_n, task)
            cats, zone_init, receipt, edges, u = initial_population(s, total_n)
            active = np.arange(total_n)
            pid, starts = [], []
            for blk in range(7):
                lo = len(pid)
                pid.extend(active)
                starts.extend([blk * 8] * len(active))
                active = active[r[lo : len(pid), :, 1].sum(1) == 0]
            pid = np.array(pid)
            extra = dict(pid=pid, zone=zone_init[pid], block_start=np.array(starts), cluster=(pid % (total_n // 2)) // 50)
        elif task == "game":
            f = game_mod.rollout(s, n, policy=game_teacher_policy)
            c, z, r = pack_blocks(*encode_table(f, task), f.pid, f.t, f.p, f.y, f[["m0", "m1", "m2"]], f.msg, f.network.gt(0))
            extra = dict(cluster=f.groupby("pid").group.first().to_numpy())
        else:
            c, z, r = sample_survey_blocks(task, n, s)
            start = z[:, 0, 69] > 0.5
            extra = dict(cluster=np.cumsum(start) - 1)
        path = SYNTHETIC_DIR / f"test_{task}.npz"
        np.savez_compressed(path, c=c, z=z, r=r, **extra)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(
            dict(
                task=task, train=a, valid=b, test=n, seed=s, blocks=len(c),
                steps=int(r[:, :, 2].sum()), action=int(r[:, :, 1].sum()),
                messages=int(r[:, :, 7].sum()), danger=int(((r[:, :, 6] == 2) * r[:, :, 7]).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(SYNTHETIC_DIR / "split.csv", index=False)
    (SYNTHETIC_DIR / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        generate_all_synthetic()
    print("Generated synthetic train, validation, and test datasets.")
