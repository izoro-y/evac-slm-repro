"""Paired 10,000-household regional evacuation simulations across S0-S3 and stepwise A0-A4."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

from .model import Policy, load_checkpoint
from .paths import PRIMARY_CHECKPOINT, PRIMARY_SEED, TABLES_DIR
from . import preprocess_game as game_mod
from .regional_hazard import (
    SLOTS,
    WIND_COLS,
    environment_matrix,
    initial_population,
    load_regional_hazard,
    predict_hazard,
)
from .synthetic_data import encode_regional, encode_table, regional_generator_rule

MODES = {
    "S0": (False, False),
    "S1": (True, False),
    "S2": (False, True),
    "S3": (True, True),
    "ABM": (True, True),
    "Generator": (True, True),
}
REPLICATE_SEEDS = range(6100, 6120)


def empirical_abm_rule(c, z, zone, step):
    params = load_regional_hazard()
    w = {k: z[:, 42 + j] for j, k in enumerate(WIND_COLS)}
    lag = np.where(c[:, 4] == 0, step * 6 - environment_matrix()[0][zone], np.nan)
    post = predict_hazard(params, c[:, 3], (step % 4) * 6, w, lag)
    weather = predict_hazard(params, c[:, 3], (step % 4) * 6, w, lag, "weather")
    p0 = np.where((z[:, 65] > 0) & np.isnan(lag), weather, post)

    exposure = np.column_stack((z[:, 2:4], z[:, 67:69]))
    p = expit(logit(p0) + 0.25 * (exposure @ game_mod.signal_transfer_weights()))
    ag = np.full(len(p), 4)
    _, m = game_mod.predict_base_game(ag, c[:, 8], ag, z[:, 2], z[:, 3], np.ones_like(ag))
    q = expit(np.log(m[:, 2] / m[:, 1]) + 2.5 * (c[:, 4] == 0))
    send = 1.0 - 0.75 ** 0.25
    return p, np.column_stack([np.full(len(q), 1.0 - send), send * (1.0 - q), send * q])


def run_replicate(seed: int, mode: str, state, policy=None, stepwise_stage: str | None = None):
    cats, zone, receipt, edges, u = state
    n = len(cats)
    danger_on, safe_on = MODES[mode]
    live = np.arange(n)
    prev = np.zeros(n, np.int8)
    last = np.zeros(n, np.int8)
    _, wind = environment_matrix()
    hazard_params = load_regional_hazard()
    records = []

    for step in range(SLOTS):
        inbox = last[edges[live]]
        seen = np.column_stack(((inbox == 2).mean(1), (inbox == 1).mean(1)))
        if stepwise_stage in ("A0", "A1"):
            c, z = encode_regional(cats[live], zone[live], receipt[live], step, seen, prev[live], weather_only=True)
            if stepwise_stage == "A0":
                z[:, 42:49] = wind[zone[live], 0]
                z[:, 66] = z[:, 42] > 0.4
        else:
            c, z = encode_regional(cats[live], zone[live], receipt[live], step, seen, prev[live])

        if mode == "ABM":
            p, m = empirical_abm_rule(c, z, zone[live], step)
        elif mode == "Generator":
            p, m = regional_generator_rule(hazard_params, c, z, zone[live], step)
        else:
            p, m = policy(live, step, c, z)

        y = u[step, 0, live] < p
        v = u[step, 1, live]
        msg = (v >= m[:, 0]).astype("int8") + (v >= m[:, 0] + m[:, 1]).astype("int8")
        out_mode = stepwise_stage if stepwise_stage else mode

        for region, ix in [("Keys", live < n // 2), ("Tampa", live >= n // 2)]:
            records.append(
                (
                    seed, out_mode, region, step, step // 4, 6 * (step % 4), n // 2,
                    int(ix.sum()), int(y[ix].sum()), int((msg[ix] > 0).sum()),
                    float(p[ix].sum()), float(seen[ix, 0].sum()), float(seen[ix, 1].sum()),
                )
            )
        allowed = ((msg == 2) & danger_on) | ((msg == 1) & safe_on)
        last[live] = msg * allowed * (~y)
        prev[live] = 1 + msg
        live = live[~y]

    cols = "seed mode region step t hour n active departures sent expected danger safe".split()
    return pd.DataFrame(records, columns=cols)


def run_all_simulations(include_rules: bool = True, include_stepwise: bool = True):
    torch.set_num_threads(4)
    policy = Policy(load_checkpoint(PRIMARY_CHECKPOINT), encode_table_fn=encode_table)
    main_frames, rule_frames, step_frames = [], [], []

    for seed in REPLICATE_SEEDS:
        state = initial_population(seed, 10000, 0.7)
        for mode in ["S0", "S1", "S2", "S3"]:
            main_frames.append(run_replicate(seed, mode, state, policy=policy).assign(train_seed=PRIMARY_SEED))
        if include_rules:
            for mode in ["ABM", "Generator"]:
                rule_frames.append(run_replicate(seed, mode, state).assign(train_seed=0))
        if include_stepwise:
            for stage in ["A0", "A1"]:
                step_frames.append(run_replicate(seed, "S0", state, policy=policy, stepwise_stage=stage).assign(train_seed=PRIMARY_SEED))

    full = pd.concat(main_frames, ignore_index=True).sort_values(["mode", "region", "seed", "step"])
    full.to_csv(TABLES_DIR / "rollout_s0_s3.csv", index=False)
    if rule_frames:
        pd.concat(rule_frames, ignore_index=True).sort_values(["mode", "region", "seed", "step"]).to_csv(
            TABLES_DIR / "rollout_rules.csv", index=False
        )
    if step_frames:
        pd.concat(step_frames, ignore_index=True).to_csv(TABLES_DIR / "rollout_stepwise_a0_a1.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paired 10,000-household regional simulations.")
    parser.add_argument("--no-rules", action="store_true")
    parser.add_argument("--no-stepwise", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run_all_simulations(include_rules=not args.no_rules, include_stepwise=not args.no_stepwise)
