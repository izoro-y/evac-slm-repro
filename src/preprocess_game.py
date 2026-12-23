"""Five-second behavioral response rules and topology reconstruction for the evacuation game."""
import functools
import json

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

from .paths import PROCESSED_DIR, RAW_DIR

STEPS = 8
DT = 5
HORIZON = DT * STEPS
GAME_SEED = 20262221
HISTORY = ["round_idx", "past_disaster", "past_loss", "past_evac"]
KEYS = ["t", "prev", "degree", "danger", "safe", "network"] + HISTORY + ["lag_danger", "lag_safe"]


@functools.lru_cache(maxsize=1)
def load_base_game_rules():
    return json.loads((PROCESSED_DIR / "game_base_rules.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load_selected_rules():
    return json.loads((PROCESSED_DIR / "game_rules.json").read_text(encoding="utf-8"))


def signal_transfer_weights() -> np.ndarray:
    """Extract experimental evacuation log-odds coefficients for visible danger and safety signals."""
    rule = load_base_game_rules()
    names = rule["features"]
    coef = np.array(rule["evac"]["coef"])[0]
    return np.array([coef[names.index(k)] for k in ("danger", "safe", "any_danger", "any_safe")])


def predict_base_game(t, prev, degree, danger, safe, network=None):
    if network is None:
        network = np.asarray(degree) > 0
    t, prev, degree, danger, safe, network = (
        a.ravel() for a in np.broadcast_arrays(t, prev, degree, danger, safe, network)
    )
    has = degree > 0
    danger, safe = np.where(has, danger, 0.0), np.where(has, safe, 0.0)
    online = network > 0
    x = {
        "online": online,
        "log_degree": np.log1p(degree),
        "prev_safe": prev == 2,
        "prev_danger": prev == 3,
    }
    for k in range(1, STEPS):
        x[f"step_{k}"] = t == k
        x[f"online_step_{k}"] = online & (t == k)
    x.update(danger=danger, safe=safe, any_danger=danger > 0, any_safe=safe > 0)
    mat = np.column_stack(list(x.values()))

    rules = load_base_game_rules()
    a, m = rules["evac"], rules["message"]
    p = expit(mat @ np.asarray(a["coef"]).T + a["intercept"]).ravel()
    probs = softmax(mat @ np.asarray(m["coef"]).T + m["intercept"], axis=1)
    probs[~online] = [1.0, 0.0, 0.0]
    return p, probs


def _build_features(
    t, prev, degree, danger, safe, network,
    round_idx, past_disaster, past_loss, past_evac,
    lag_danger, lag_safe, use_lag,
):
    online = network > 0
    d, s = np.where(degree > 0, danger, 0), np.where(degree > 0, safe, 0)
    ds, ss = d > 0, s > 0
    prior = past_disaster > 0
    hit = past_loss > 0
    v = dict(online=online, log_degree=np.log1p(degree), sent_safe=prev == 2, sent_danger=prev == 3)
    for k in range(1, STEPS):
        v[f"t{k}"] = t == k
        v[f"online_t{k}"] = (t == k) & online
    v.update(
        danger=d, safe=s, any_danger=ds, any_safe=ss,
        round_idx=round_idx, past_disaster=past_disaster, past_loss=past_loss,
        past_evac=past_evac, any_loss=hit, any_evac=past_evac > 0,
        any_disaster=prior, first_round=round_idx == 0,
        online_past_disaster=online * past_disaster, online_past_loss=online * past_loss,
        online_round=online * round_idx, online_past_evac=online * past_evac,
        experienced_danger=prior * ds, experienced_safe=prior * ss,
        prior_loss_danger=hit * d, prior_loss_safe=hit * s,
        early_danger=(t <= 2) * ds, early_safe=(t <= 2) * ss,
        both=ds & ss,
    )
    if use_lag:
        v.update(
            previous_danger=lag_danger, previous_safe=lag_safe,
            persistent_danger=(lag_danger > 0) & ds, persistent_safe=(lag_safe > 0) & ss,
            old_danger=(lag_danger > 0) & ~ds, old_safe=(lag_safe > 0) & ~ss,
            more_danger=np.maximum(d - lag_danger, 0), more_safe=np.maximum(s - lag_safe, 0),
        )
    return np.column_stack(list(v.values())), list(v)


def predict(
    t, prev, degree, danger, safe, network,
    round_idx, past_disaster, past_loss, past_evac,
    lag_danger, lag_safe, pid=None, rules=None,
):
    """Predict five-second evacuation and messaging probabilities from observable history."""
    if rules is None:
        rules = load_selected_rules()
    args = [
        x.ravel()
        for x in np.broadcast_arrays(
            t, prev, degree, danger, safe, network,
            round_idx, past_disaster, past_loss, past_evac,
            lag_danger, lag_safe,
        )
    ]
    x, names = _build_features(*args, rules["lag"])
    assert names == rules["features"]
    t, prev, degree, danger, safe, network = args[:6]
    online = network > 0
    danger = np.where(degree > 0, danger, 0)
    lag = args[-2]
    seen = (danger > 0) | (lag > 0)
    continuing = (danger > 0) & (lag > 0)

    ycoef, yi = rules["y"]
    mcoef, mi = rules["msg"]
    y = np.einsum("ij,j->i", x, np.asarray(ycoef[0])) + yi[0]
    m = np.einsum("ij,kj->ik", x, np.asarray(mcoef)) + mi

    a, b, c, e = rules.get("adjust", [0.0, 0.0, 0.0, 0.0])
    m[:, 2] += np.where(seen, b, -a)
    m[:, 1] += np.where(seen, 0.0, a * 0.25)
    y += online * (e + c * np.where(seen, 1.0 + 0.3 * continuing, -0.6))
    probs = softmax(m, axis=1)
    probs[~online] = [1.0, 0.0, 0.0]
    return expit(y), probs


@functools.lru_cache(maxsize=1)
def _templates():
    sessions = pd.read_csv(PROCESSED_DIR / "game_sessions.csv")
    ids = sessions.loc[sessions.split == "train", "game_id"]
    cols = [
        "game_id", "round", "is_informant", "network_setting", "disaster",
        "disaster_pattern", "out_degree", "distance_from_informant",
    ]
    people = pd.read_csv(RAW_DIR / "evacuation_game" / "data_player_evacuation.csv", usecols=cols)
    people = people.loc[people.game_id.isin(ids) & people.is_informant.eq(0)].copy()
    people["dist"] = people.distance_from_informant.fillna(999).astype(int)

    informants = pd.read_csv(PROCESSED_DIR / "game_informants.csv")
    informants = informants[informants.split.eq("train")]
    trajectories = informants.groupby(["game_id", "round"])

    templates = []
    for (gid, r), w in people.groupby(["game_id", "round"]):
        info = trajectories.get_group((gid, r))
        assert info.t.tolist() == list(range(len(info)))
        q = w.iloc[0]
        templates.append(
            (
                gid, int(r), int(q.network_setting), int(q.disaster), int(q.disaster_pattern),
                w.out_degree.to_numpy(), w.dist.to_numpy(), info.msg.to_numpy(), info.y.to_numpy(),
            )
        )
    assert len(templates) == 288
    return templates


@functools.lru_cache(maxsize=1)
def _prior_history_index():
    g = pd.read_csv(PROCESSED_DIR / "game_intervals.csv.gz")
    train_sessions = set(pd.read_csv(PROCESSED_DIR / "game_sessions.csv").query("split == 'train'").game_id)
    t0 = g[(g.t == 0) & g.game_id.isin(train_sessions)].sort_values("pid")
    index = {k: w[HISTORY].to_numpy() for k, w in t0.groupby(["game_id", "round"])}
    assert len(index) == 288
    return index


def _sample_templates(groups: int, rng: np.random.Generator):
    lib = _templates()
    by_cell = [
        np.array([i for i, w in enumerate(lib) if w[2:4] == (k, d)])
        for k in range(3)
        for d in range(2)
    ]
    indices = []
    for _ in range((groups + 287) // 288):
        block = np.column_stack([rng.permutation(ids) for ids in by_cell])
        block = np.take_along_axis(block, rng.random(block.shape).argsort(axis=1), axis=1)
        indices.extend(block.ravel().tolist())
    return [lib[i] for i in indices[:groups]]


def _reconstruct_graph(samples, rng: np.random.Generator):
    """Preserve each participant's out-degree and shortest-path distance to the informant."""
    n = np.asarray([len(v[5]) for v in samples])
    starts = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    num = len(group)
    pid = np.arange(num)
    degree = np.concatenate([v[5] for v in samples])
    distance = np.concatenate([v[6] for v in samples])

    col = np.arange(n.max() + 1)[None, :]
    candidate = starts[group, None] + col - 1
    candidate[:, 0] = num + group
    valid = (col <= n[group, None]) & (candidate != pid[:, None])
    candidate[~valid] = 0
    distances = np.r_[distance, np.zeros(len(n), dtype=int)][candidate]
    valid &= distances >= distance[:, None] - 1

    from_previous = valid & (distances == distance[:, None] - 1)
    forced = pid[distance < 999]
    closest = np.where(from_previous, rng.random(valid.shape), 2.0).argmin(1)
    score = np.where(valid, rng.random(valid.shape), 2.0)
    score[forced, closest[forced]] = -1.0
    chosen = score.argsort(1).argsort(1) < degree[:, None]

    receiver = np.repeat(pid, degree)
    sender = candidate[chosen]
    return group, pid, degree, distance, receiver, sender


def initialize_sessions(seed: int, groups: int):
    rng = np.random.default_rng(seed)
    samples = _sample_templates(groups, rng)
    group, pid, degree, _, receiver, sender = _reconstruct_graph(samples, rng)
    network = np.array([v[2] for v in samples])[group]
    disaster = np.array([v[3] for v in samples])[group]
    external = np.zeros((STEPS, groups), dtype=np.int8)
    for g_idx, v in enumerate(samples):
        external[: len(v[7]), g_idx] = v[7] * (1 - v[8])
    index = _prior_history_index()
    history = np.concatenate([index[v[0], v[1]] for v in samples])
    uv = rng.random((STEPS, 2, len(pid)))
    return samples, group, pid, degree, receiver, sender, network, disaster, external, history, uv


def simulate_sessions(state, policy_fn):
    samples, group, pid, degree, receiver, sender, network, disaster, external, history, uv = state
    num = len(pid)
    visible = np.zeros(num + len(samples), dtype=np.int8)
    prev = np.zeros(num, dtype=np.int64)
    active = np.ones(num, dtype=bool)
    lag_d, lag_s = np.zeros(num), np.zeros(num)
    rows = []

    for step in range(STEPS):
        ids = pid[active]
        if not len(ids):
            break
        values = visible[sender]

        def ratio(code):
            counts = np.bincount(receiver[values == code], minlength=num)
            return np.divide(counts, degree, out=np.full(num, np.nan), where=degree > 0)[ids]

        args = dict(
            t=np.full(len(ids), step),
            prev=prev[ids],
            degree=degree[ids],
            danger=ratio(2),
            safe=ratio(1),
            network=network[ids],
            lag_danger=lag_d[ids],
            lag_safe=lag_s[ids],
        )
        args.update(zip(HISTORY, history[ids].T))
        p, m = policy_fn(pid=ids, **args)
        p = np.asarray(p, float).ravel()
        m = np.array(m, float, copy=True)
        m /= m.sum(axis=1, keepdims=True)
        m[network[ids] == 0] = [1.0, 0.0, 0.0]

        u, v = uv[step][:, ids]
        y = (u < p).astype(int)
        msg = (v >= m[:, 0]).astype(int) + (v >= m[:, 0] + m[:, 1]).astype(int)
        prev[ids] = msg + 1
        active[ids[y == 1]] = False
        lag_d[ids] = np.nan_to_num(args["danger"])
        lag_s[ids] = np.nan_to_num(args["safe"])
        visible[ids] = msg * (1 - y)
        visible[num:] = external[step]
        rows.append(
            pd.DataFrame(
                dict(
                    group=group[ids], pid=ids, disaster=disaster[ids],
                    **args, y=y, msg=msg, p=p, m0=m[:, 0], m1=m[:, 1], m2=m[:, 2],
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def rollout(seed: int, groups: int, policy=None):
    return simulate_sessions(initialize_sessions(seed, groups), predict if policy is None else policy)
