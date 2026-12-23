"""Held-out survey/experiment evaluation and regional participation/timing summaries."""
from collections import defaultdict
import csv
from statistics import mean

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .paths import PRIMARY_SEED, PROCESSED_DIR, RAW_DIR, TABLES_DIR

N_BOOT = 5000
GAME_SECONDS = np.arange(5, 41, 5)


def _ci_bounds(arr):
    return tuple(np.quantile(arr, [0.025, 0.975], axis=0))


def _incidence_row(obs, predictions, seed):
    n = len(obs)
    lo, hi = binomtest(int(obs.sum()), n).proportion_ci(method="wilson")
    row = dict(n=n, events=int(obs.sum()), observed_pct=obs.mean() * 100, observed_lo_pct=lo * 100, observed_hi_pct=hi * 100)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.ones(n) / n, N_BOOT) / n
    diff = {}
    for name, p in predictions.items():
        err = (p - obs) * 100
        diff[name] = w @ err
        row[f"{name}_pct"] = p.mean() * 100
        row[f"{name}_bias_pp"] = err.mean()
        row[f"{name}_abs_pp"] = abs(err.mean())
        row[f"{name}_bias_lo_pp"], row[f"{name}_bias_hi_pp"] = _ci_bounds(diff[name])
    return row


def evaluate_held_out_irma():
    data = pd.read_csv(TABLES_DIR / "irma_test_predictions.csv.gz").sort_values(["pid", "t"])
    master = pd.read_csv(PROCESSED_DIR / "irma_survey.csv")
    assert (data.split == "test").all() and master.groupby("pid").split.nunique().eq(1).all()

    raw = pd.read_csv(
        RAW_DIR / "irma_survey" / "Wong_Hurricane_Irma_Dataset_Original.csv",
        dtype=str, skiprows=[1, 2], keep_default_na=False,
    )
    df = data[data.t == 0].set_index("pid").sort_index()
    h = raw.loc[df.index].copy()
    df["mandatory"] = h.Q13_1.replace({"": "unknown"})
    df["all"] = "all"

    obs = data.pivot(index="pid", columns="t", values="y").fillna(0).to_numpy().cumsum(1)
    event = obs[:, -1].astype(bool)
    assert obs.shape == (164, 14) and event.sum() == 94

    sim = {}
    for name, col in [("student", "student"), ("rule", "p")]:
        x = data.pivot(index="pid", columns="t", values=col)
        sim[name] = 1.0 - np.cumprod(1.0 - x.to_numpy(), axis=1)
        df[name] = sim[name][:, -1]
    df["observed"] = event.astype(int)

    rows = []
    for feature in (["all"], ["mandatory"]):
        for levels, b in df.groupby(feature):
            lvl = levels if isinstance(levels, str) else "|".join(levels)
            rows.append(
                dict(
                    variable="x".join(feature),
                    level=lvl,
                    **_incidence_row(b.observed.to_numpy(), {k: b[k].to_numpy() for k in ("student", "rule")}, PRIMARY_SEED + len(rows)),
                )
            )
    pd.DataFrame(rows).to_csv(TABLES_DIR / "irma_groups.csv", index=False)

    rng = np.random.default_rng(PRIMARY_SEED)
    pair = {}
    for level in ["Yes", "No"]:
        a = df[df.mandatory == level]
        weights = np.vstack([np.ones(len(a)), rng.multinomial(len(a), np.ones(len(a)) / len(a), N_BOOT)])
        pair[level] = weights @ a[["observed", "student", "rule"]].to_numpy() * 100 / len(a)
    gap = pair["Yes"] - pair["No"]
    contrasts = []
    for j, name in enumerate(["observed", "student", "rule"]):
        lo, hi = _ci_bounds(gap[1:, j])
        delta = gap[:, j] - gap[:, 0]
        elo, ehi = _ci_bounds(delta[1:])
        contrasts.append(
            dict(method=name, yes_minus_no_pp=float(gap[0, j]), lo_pp=float(lo), hi_pp=float(hi), bias_pp=float(delta[0]), bias_lo_pp=float(elo), bias_hi_pp=float(ehi))
        )
    pd.DataFrame(contrasts).to_csv(TABLES_DIR / "irma_mandatory.csv", index=False)
    return pd.DataFrame(contrasts)


def evaluate_held_out_game():
    f = pd.read_csv(TABLES_DIR / "game_rollout_counts.csv.gz")
    seq = (
        f[["disaster_pattern", "round", "disaster"]]
        .drop_duplicates()
        .pivot(index="disaster_pattern", columns="round", values="disaster")
        .to_numpy()
    )
    names = [f"n{t}" for t in GAME_SECONDS]
    f[names] = f[names].astype(float).div(f.n, axis=0) * 100
    order = ["network", "disaster_pattern", "game_id", "round"]
    test = f[f.method == "observed"].sort_values(order)
    truth = test[names].to_numpy().reshape(2, 4, 2, 4, 8)

    def contrast(x):
        return np.stack([(x * (seq == d)[None, None, :, :, None]).sum(axis=2) / 2 for d in [0, 1]], axis=2)

    weights = np.arange(4 ** 8)[:, None] // (4 ** np.arange(8)) % 4
    powers = np.array([0.0, 0.5, 0.5, 1.0])[weights].reshape(-1, 2, 4, 1, 1)
    obs_draw = truth[None, :, :, 0] + powers * (truth[None, :, :, 1] - truth[None, :, :, 0])
    observed = contrast(truth.mean(2)[None])[0]
    boot = contrast(obs_draw)[:, 1] - contrast(obs_draw)[:, 0]
    actual = observed[1] - observed[0]

    details, metrics = [], []
    for method in ("student", "rule"):
        d = f[f.method == method].sort_values(["seed"] + order)
        curves = d[names].to_numpy().reshape(40, 2, 4, 6, 4, 8)
        trial = contrast(curves.mean(axis=3))
        prediction = trial.mean(0)
        gap = prediction[1] - prediction[0]
        for hazard in (0, 1):
            tr = actual[hazard].mean(axis=0)
            gen = gap[hazard].mean(axis=0)
            lower, upper = _ci_bounds(boot[:, hazard].mean(axis=1))
            for j, sec in enumerate(GAME_SECONDS):
                details.append(
                    dict(
                        method=method, disaster=hazard, round=0, seconds=int(sec),
                        independent_pct=float(observed[0, hazard].mean(axis=0)[j]),
                        static_pct=float(observed[1, hazard].mean(axis=0)[j]),
                        observed_gap_pp=float(tr[j]), obs_lo_pp=float(lower[j]), obs_hi_pp=float(upper[j]),
                        sim_independent_pct=float(prediction[0, hazard].mean(axis=0)[j]),
                        sim_static_pct=float(prediction[1, hazard].mean(axis=0)[j]),
                        predicted_gap_pp=float(gen[j]),
                    )
                )
            mae = float(np.abs(actual[hazard] - gap[hazard]).mean())
            metrics.append(dict(method=method, disaster=hazard, curve_mae_pp=mae, gap40_obs_pp=float(tr[-1]), gap40_pred_pp=float(gen[-1])))

    pd.DataFrame(details).to_csv(TABLES_DIR / "game_curves.csv", index=False)
    return pd.DataFrame(metrics)


def summarize_peak_partition():
    """Partition departures before/through/after each region's six-hour S0 peak."""
    modes = ("S0", "S1", "S2", "S3")
    steps = range(56)
    runs = defaultdict(lambda: {m: {} for m in modes})
    with (TABLES_DIR / "rollout_s0_s3.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            runs[int(row["seed"]), row["region"]][row["mode"]][int(row["step"])] = int(row["departures"])

    def peak_step(series):
        return max(steps, key=series.__getitem__)

    by_seed = defaultdict(lambda: defaultdict(int))
    same_peak = 0
    for (seed, _), c in runs.items():
        same_peak += peak_step(c["S0"]) == peak_step(c["S3"])
        k = peak_step(c["S0"])
        for t in steps:
            phase = "before" if t < k else "peak" if t == k else "after"
            for m in modes:
                by_seed[seed][phase, m] += c[m][t]

    def paired_diff(phases, left, right):
        return [sum(v[p, left] - v[p, right] for p in phases) for v in by_seed.values()]

    through = ["before", "peak"]
    s1_pre = mean(paired_diff(through, "S1", "S0"))
    s3_pre = mean(paired_diff(through, "S3", "S0"))
    s3_post = mean(paired_diff(["after"], "S3", "S0"))
    s3_total = mean(paired_diff(through + ["after"], "S3", "S0"))
    return dict(
        unchanged_peaks_s3_vs_s0=same_peak,
        total_regional_comparisons=len(runs),
        through_peak_s1_minus_s0=round(s1_pre, 2),
        through_peak_s3_minus_s0=round(s3_pre, 2),
        safety_offset_through_peak_pct=round(100 * (1.0 - s3_pre / s1_pre), 1),
        post_peak_s3_minus_s0=round(s3_post, 2),
        total_s3_minus_s0=round(s3_total, 2),
        post_peak_share_pct=round(100 * s3_post / s3_total, 1),
    )


def run_all_evaluations():
    irma_summary = evaluate_held_out_irma()
    game_summary = evaluate_held_out_game()
    peak_summary = summarize_peak_partition()
    print("Irma mandatory-order contrast:\n", irma_summary.to_string(index=False))
    print("\nGame static-vs-independent summary:\n", game_summary.to_string(index=False))
    print("\nRegional peak partition:\n", peak_summary)
    return irma_summary, game_summary, peak_summary


if __name__ == "__main__":
    run_all_evaluations()
