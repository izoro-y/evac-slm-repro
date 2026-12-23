"""Command-line entry point for verifying data, training Evac-SLM, running simulations, and generating figures."""
import argparse
import hashlib
import json

import pandas as pd

from src.paths import PRIMARY_CHECKPOINT, PRIMARY_SEED, SYNTHETIC_DIR, TABLES_DIR
from src.synthetic_data import verify_synthetic_hashes


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_repository():
    hashes = verify_synthetic_hashes()
    split = pd.read_csv(SYNTHETIC_DIR / "split.csv")
    assert ((split.train + split.valid) == 4 * split.test).all()
    assert int(split.steps.sum()) == 306693 and int(split.messages.sum()) == 234340
    assert PRIMARY_CHECKPOINT.is_file()

    overall = pd.read_csv(TABLES_DIR / "synthetic_overall.csv")
    act = overall[(overall.task == "action") & (overall.model == "main")].nll.iloc[0]
    msg = overall[(overall.task == "message") & (overall.model == "main")].nll.iloc[0]
    assert round(act, 6) == 0.101172 and round(msg, 6) == 0.378164

    per_10k = pd.read_csv(TABLES_DIR / "departures_per_10000.csv").groupby("mode").additional_departures_per_10000.mean()
    assert round(float(per_10k.loc["S1"]), 1) == 48.5
    assert round(float(per_10k.loc["S2"]), 1) == -21.5
    assert round(float(per_10k.loc["S3"]), 1) == 28.0

    from src.evaluate import summarize_peak_partition
    peaks = summarize_peak_partition()
    assert peaks["unchanged_peaks_s3_vs_s0"] == 39

    summary = dict(
        status="OK",
        primary_seed=PRIMARY_SEED,
        checkpoint_sha256=sha256_file(PRIMARY_CHECKPOINT),
        synthetic_files=len(hashes),
        test_action_decisions=int(split.steps.sum()),
        test_messaging_decisions=int(split.messages.sum()),
        action_logloss=round(float(act), 6),
        messaging_logloss=round(float(msg), 6),
        peak_partition=peaks,
    )
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evac-SLM reproducibility pipeline.")
    parser.add_argument("--verify", action="store_true", help="Verify synthetic hashes, checkpoint, and archived metrics.")
    parser.add_argument("--preprocess", action="store_true", help="Rebuild orders, wind forecasts, survey rules, and regional hazards.")
    parser.add_argument("--synthetic", action="store_true", help="Regenerate synthetic train/valid/test decision sequences.")
    parser.add_argument("--train", action="store_true", help="Train Evac-SLM from synthetic decision histories.")
    parser.add_argument("--baselines", action="store_true", help="Fit and evaluate logistic regression and LightGBM baselines.")
    parser.add_argument("--simulate", action="store_true", help="Run paired 10,000-household regional simulations (S0-S3 and A0-A1).")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate held-out survey/game cohorts and peak departure partitions.")
    parser.add_argument("--figures", action="store_true", help="Render manuscript Figures 1-8 and Supplementary Figure S1.")
    args = parser.parse_args()

    if args.preprocess:
        from src.preprocess_env import build_evacuation_orders, build_wind_forecasts
        from src.preprocess_surveys import fit_all_surveys
        from src.regional_hazard import fit_regional_hazard
        build_evacuation_orders()
        build_wind_forecasts()
        fit_all_surveys()
        fit_regional_hazard()

    if args.synthetic:
        from src.synthetic_data import generate_all_synthetic
        generate_all_synthetic()

    if args.train:
        from src.train import train_model
        train_model(seed=PRIMARY_SEED)

    if args.baselines:
        from src.baselines import run_all_baselines
        run_all_baselines()

    if args.simulate:
        from src.simulate import run_all_simulations
        run_all_simulations()

    if args.evaluate:
        from src.evaluate import run_all_evaluations
        run_all_evaluations()

    if args.figures:
        from src.figures import build_all_figures
        build_all_figures()

    if args.verify or not any(vars(args).values()):
        verify_repository()


if __name__ == "__main__":
    main()
