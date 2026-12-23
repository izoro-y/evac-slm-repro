"""Synthetic-test evaluation of Evac-SLM against logistic regression and LightGBM baselines."""
import gc
import json
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax, xlogy
from threadpoolctl import threadpool_limits
import torch

from .model import VOCAB, load_checkpoint, resolve_device
from .paths import PRIMARY_CHECKPOINT, PRIMARY_SEED, SYNTHETIC_DIR, TABLES_DIR
from .synthetic_data import TASKS, verify_synthetic_hashes

PAIRS = [("main", "lr"), ("main", "lgb"), ("main", "lr_soft"), ("main", "lgb_soft")]


def iter_split(split: str):
    hashes = verify_synthetic_hashes()
    for n, task in enumerate(TASKS):
        path = SYNTHETIC_DIR / f"{split}_{task}.npz"
        assert path.name in hashes
        with np.load(path) as d:
            a, b, r = d["c"], d["z"], d["r"]
            group = d["cluster"] if split == "test" else np.arange(len(a))
            yield n, a, b, r, group


def reference_rows(split: str, head: int):
    values = []
    for n, _, _, r, group in iter_split(split):
        i, j = np.where(r[:, :, 2 if head == 0 else 7] > 0)
        y = r[i, j, 1 if head == 0 else 6].astype(int)
        probs = np.c_[1.0 - r[i, j, 0], r[i, j, 0]] if head == 0 else r[i, j, 3:6]
        values.append(np.column_stack((np.full(len(i), n), group[i], i, j, y, probs)))
    return np.concatenate(values)


def lagged_tree_features(split: str, head: int):
    """Stack current and up to 7 lagged step features with shifted categorical codes for padding."""
    arrays = []
    for _, a, b, r, _ in iter_split(split):
        i, j = np.where(r[:, :, 2 if head == 0 else 7] > 0)
        if not len(i):
            continue
        base = np.concatenate([a + 1, b], axis=-1)
        mat = np.zeros((len(i), 8, 92), np.float32)
        for k in range(8):
            ok = j >= k
            mat[ok, k] = base[i[ok], j[ok] - k]
        arrays.append(mat.reshape(len(i), -1))
    return np.concatenate(arrays)


def lagged_onehot_features(split: str, head: int, device: torch.device):
    count = len(reference_rows(split, head))
    mat = torch.zeros((count, 8, 127), device=device)
    base = torch.tensor(np.cumsum([0] + list(VOCAB[:-1])), device=device)
    start = 0
    for _, c, z, r, _ in iter_split(split):
        i, j = np.where(r[:, :, 2 if head == 0 else 7] > 0)
        if not len(i):
            continue
        single = torch.zeros((*c.shape[:2], 127), device=device)
        single.scatter_(2, torch.tensor(c, device=device).long() + base, 1.0)
        single[:, :, 44:] = torch.tensor(z, device=device)
        ii = torch.tensor(i, device=device)
        jj = torch.tensor(j, device=device)
        for lag in range(8):
            take = jj >= lag
            mat[start : start + len(i), lag] = single[ii, (jj - lag).clamp_min(0)] * take[:, None]
        start += len(i)
    assert start == count
    return mat.reshape(count, -1)


@torch.inference_mode()
def predict_evac_slm(out_dir):
    device = resolve_device()
    use_bf16 = device.type == "cuda"
    net = load_checkpoint(PRIMARY_CHECKPOINT, device=device)
    for split in ["valid", "test"]:
        probs = [[], []]
        for _, c, z, r, _ in iter_split(split):
            ct = torch.tensor(c, device=device).long()
            zt = torch.tensor(z, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                preds = [net(x, y) for x, y in zip(ct.split(768), zt.split(768))]
            for h, mask_col in enumerate([2, 7]):
                arr = torch.cat([p[h] for p in preds], 0).softmax(-1).cpu().numpy()
                probs[h].append(arr[r[:, :, mask_col] == 1])
        for h in range(2):
            np.save(out_dir / f"main_{split}_{h}.npy", np.concatenate(probs[h]).astype(np.float32))


def fit_logistic_baseline(head: int, soft_targets: bool, out_dir):
    device = resolve_device()
    X = lagged_onehot_features("train", head, device)
    ref = reference_rows("train", head)
    y = torch.tensor(ref[:, 4], device=device).long()
    classes = head + 2
    dim = 8 * (44 + 83)
    scale = (torch.linalg.vector_norm(X, dim=0) / np.sqrt(len(y))).clamp_min(0.02)
    k = 1 if not head else 3

    def unpack(w):
        B = torch.tensor(w, device=device).float().view(dim + 1, k)
        return B[:-1] / scale[:, None], B[-1]

    Y = torch.nn.functional.one_hot(y, classes).float() if head else y[:, None].float()
    if soft_targets:
        soft = torch.tensor(ref[:, 5:], device=device).float()
        Y = 0.05 * Y + 0.95 * (soft if head else soft[:, 1:2])

    def objective(w):
        coef, intercept = unpack(w)
        logits = X @ coef + intercept
        if head:
            loss_vec = torch.nn.functional.cross_entropy(logits, Y if soft_targets else y, reduction="none")
            residual = logits.softmax(1) - Y
        else:
            loss_vec = torch.nn.functional.binary_cross_entropy_with_logits(logits, Y, reduction="none")
            residual = logits.sigmoid() - Y
        val = loss_vec.double().sum() + 0.5 * coef.double().square().sum()
        dw = (X.T @ residual + coef) / scale[:, None]
        db = residual.double().sum(dim=0, keepdim=True)
        grad = torch.cat([dw, db], 0).flatten()
        return val.item(), grad.cpu().numpy()

    res = minimize(
        objective,
        np.zeros((dim + 1) * k),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=3500, maxcor=24, ftol=1e-8, gtol=1e-4),
    )
    coef, intercept = unpack(res.x)
    del X
    prefix = "lr_soft" if soft_targets else "lr"
    for split in ["valid", "test"]:
        pred = lagged_onehot_features(split, head, device) @ coef + intercept
        prob = pred.softmax(1) if head else torch.stack([1.0 - pred.sigmoid().flatten(), pred.sigmoid().flatten()], 1)
        np.save(out_dir / f"{prefix}_{split}_{head}.npy", prob.cpu().numpy().astype(np.float32))


def fit_lightgbm_baseline(head: int, soft_targets: bool, out_dir):
    cats = [92 * t + j for t in range(8) for j in range(9)]
    train_ref = reference_rows("train", head)
    y_train = train_ref[:, 4].astype(int)
    x_train = lagged_tree_features("train", head)
    x_val = lagged_tree_features("valid", head)
    y_val = reference_rows("valid", head)[:, 4].astype(int)

    params = dict(
        num_leaves=31,
        learning_rate=0.08,
        min_data_in_leaf=80,
        lambda_l2=1.0,
        max_bin=127,
        num_threads=4,
        seed=PRIMARY_SEED,
        force_col_wise=True,
        deterministic=True,
        verbosity=-1,
    )

    tr = lgb.Dataset(x_train, label=y_train, categorical_feature=cats)
    va = lgb.Dataset(x_val, label=y_val, reference=tr)

    if not soft_targets:
        params["objective"] = "binary" if not head else "multiclass"
        if head:
            params["num_class"] = 3
        booster = lgb.train(params, tr, num_boost_round=400, valid_sets=[va], callbacks=[lgb.early_stopping(25, verbose=False)])
        for split, feats in [("valid", x_val), ("test", lagged_tree_features("test", head))]:
            pred = booster.predict(feats)
            if pred.ndim == 1:
                pred = np.column_stack([1.0 - pred, pred])
            np.save(out_dir / f"lgb_{split}_{head}.npy", pred.astype(np.float32))
    else:
        q = 0.95 * train_ref[:, 5:] + 0.05 * np.eye(2 + head)[y_train]
        q /= q.sum(1, keepdims=True)
        bias = np.log(q.mean(0)) if head else np.log(q[:, 1].mean() / q[:, 0].mean())
        if head:
            params["num_class"] = 3

        def to_prob(raw):
            return softmax(raw + bias, axis=1) if head else expit(raw + bias)

        def soft_obj(raw, _):
            p = to_prob(raw)
            grad = p - q if head else p - q[:, 1]
            hess = np.maximum(p * (1.0 - p) * (1.5 if head else 1.0), 1e-10)
            return grad, hess

        def hard_nll(raw, dataset):
            p = to_prob(raw)
            target = dataset.get_label().astype(int)
            chosen = p[np.arange(len(p)), target] if head else np.where(target, p, 1.0 - p)
            return "hard_nll", float(-np.log(chosen.clip(1e-12)).mean()), False

        params.update(objective=soft_obj, metric="None")
        booster = lgb.train(params, tr, num_boost_round=400, valid_sets=[va], feval=hard_nll, callbacks=[lgb.early_stopping(25, verbose=False)])
        for split, feats in [("valid", x_val), ("test", lagged_tree_features("test", head))]:
            pred = to_prob(booster.predict(feats, raw_score=True))
            if pred.ndim == 1:
                pred = np.column_stack([1.0 - pred, pred])
            np.save(out_dir / f"lgb_soft_{split}_{head}.npy", pred.astype(np.float32))


def cluster_bootstrap(refs: np.ndarray, delta: np.ndarray, seed: int, n_boot: int = 5000):
    """Resample whole simulation units within each data source."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((n_boot, delta.shape[1] + 1))
    for domain_group in [0, 1, 2, 3]:
        sel = np.minimum(refs[:, 0], 3) == domain_group
        if not sel.any():
            continue
        _, ids = np.unique(refs[sel, 1], return_inverse=True)
        unit_sums = np.column_stack([np.bincount(ids)] + [np.bincount(ids, weights=col) for col in delta[sel].T])
        for a in range(0, n_boot, 125):
            ix = rng.integers(0, len(unit_sums), (min(n_boot - a, 125), len(unit_sums)))
            w = np.stack([np.bincount(r, minlength=len(unit_sums)) for r in ix])
            draws[a : a + len(ix)] += w @ unit_sums
    return np.quantile(draws[:, 1:] / draws[:, :1], [0.025, 0.975], axis=0)


def run_all_baselines():
    methods = ["main", "lr", "lgb", "lr_soft", "lgb_soft"]
    with TemporaryDirectory() as tmp:
        tmp_dir = TABLES_DIR if tmp is None else pd.io.common.stringify_path(tmp)
        from pathlib import Path
        work = Path(tmp_dir)
        predict_evac_slm(work)
        for h in [0, 1]:
            fit_logistic_baseline(h, False, work)
            fit_logistic_baseline(h, True, work)
            fit_lightgbm_baseline(h, False, work)
            fit_lightgbm_baseline(h, True, work)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        overall_rows, boot_rows, cal_rows = [], [], []
        for h, label in enumerate(["action", "message"]):
            r = reference_rows("test", h)
            y = r[:, 4].astype(int)
            q = r[:, 5:] / r[:, 5:].sum(1, keepdims=True)
            losses = {}
            for m in methods:
                p = np.load(work / f"{m}_test_{h}.npy").astype(float)
                p /= p.sum(1, keepdims=True)
                losses[m] = -np.log(p[np.arange(len(y)), y].clip(1e-12))
                kl = xlogy(q, q / p.clip(1e-12)).sum(1)
                top = p.argmax(1)
                overall_rows.append(
                    dict(
                        task=label, model=m, n=len(y), rare_n=int((y == h + 1).sum()),
                        nll=float(losses[m].mean()), kl=float(kl.mean()),
                        accuracy=float((top == y).mean()),
                    )
                )
                if m == "main":
                    conf = p.max(1)
                    correct = (top == y).astype(float)
                    bins = np.minimum(14, (conf * 15).astype(int))
                    for b_idx in range(15):
                        mask = bins == b_idx
                        if mask.any():
                            cal_rows.append(
                                dict(head=h, bin=b_idx, n=int(mask.sum()), confidence=float(conf[mask].mean()), accuracy=float(correct[mask].mean()))
                            )
            contrasts = np.column_stack([losses[a] - losses[b] for a, b in PAIRS])
            ci = cluster_bootstrap(r, contrasts, 881104 + h)
            for k, (a, b) in enumerate(PAIRS):
                boot_rows.append(dict(task=label, first=a, reference=b, delta=float(contrasts[:, k].mean()), lo=float(ci[0, k]), hi=float(ci[1, k])))

        pd.DataFrame(overall_rows).to_csv(TABLES_DIR / "synthetic_overall.csv", index=False)
        pd.DataFrame(boot_rows).to_csv(TABLES_DIR / "synthetic_paired_ci.csv", index=False)
        pd.DataFrame(cal_rows).to_csv(TABLES_DIR / "synthetic_calibration.csv", index=False)
        print(pd.DataFrame(overall_rows).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(2):
        run_all_baselines()
