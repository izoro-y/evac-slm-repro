"""Six-hour regional departure hazards and matched 10,000-household initialization."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .paths import PROCESSED_DIR, RAW_DIR

WIND_COLS = ["p34", "p50", "p64", "p34_24", "p34_48", "p34_72", "available"]
COUNTIES = ["Monroe", "Hillsborough", "Pinellas", "Pinellas"]
ZONES = ["Monroe_resident", "Hillsborough_A", "Pinellas_A", "Pinellas_B"]
SLOTS = 56
START_DATE = pd.Timestamp("2017-09-03")


@lru_cache(None)
def public_environment():
    orders = pd.read_csv(PROCESSED_DIR / "orders_audit.csv")
    a = orders[
        (orders.Year == 2017)
        & (orders["Order Type Code"] == 1)
        & ~orders["Evacuation Area"].str.startswith("All visitors")
    ].copy()
    a["county"] = a.County.str.removesuffix(" County")
    a["announce"] = (pd.to_datetime(a.Announcement) - START_DATE).dt.total_seconds() / 3600
    first = a.groupby("county").announce.min()
    dates = np.array([first[c] for c in COUNTIES])
    dates[3] = a[(a.county == "Pinellas") & a["Evacuation Area"].str.contains("Zone B")].announce.min()
    assert np.isfinite(dates).all()

    met = pd.read_csv(PROCESSED_DIR / "county_wind_6h.csv")
    ok = met.available.eq(1)
    assert (pd.to_datetime(met.loc[ok, "issue_utc"], utc=True) <= pd.to_datetime(met.loc[ok, "decision_utc"], utc=True)).all()
    met["step"] = met.t * 4 + met.hour // 6
    assert met.groupby("county").size().eq(SLOTS).all()
    return first, dates, met.set_index(["county", "step"])[WIND_COLS].fillna(0)


@lru_cache(None)
def environment_matrix():
    _, ts, met = public_environment()
    env = np.stack([met.loc[c].sort_index().to_numpy(dtype=np.float32) for c in COUNTIES])
    return ts, env


@lru_cache(None)
def load_regional_hazard():
    return json.loads((PROCESSED_DIR / "regional_hazard.json").read_text(encoding="utf-8"))


def _hazard_design(c3, hour, w, lag, stage):
    a = np.asarray(c3)
    hour = np.broadcast_to(hour, a.shape)
    f = {"in_zone": a == 0, "unknown_zone": a >= 2}
    for k in (0, 6, 12):
        f[f"h{k}"] = hour == k
    if stage == "response":
        edges = [0, 6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 96]
        for k, stop in zip(edges, edges[1:]):
            f[f"elapsed_{k}"] = ((lag >= k) & (lag < stop)) * 2.0
    else:
        f.update({k: np.asarray(w[k]) for k in WIND_COLS})
        f["near"] = np.asarray(w["p34_24"]) > 0.5
        f["moderate"] = np.asarray(w["p34"]) > 0.4
        f["severe"] = np.asarray(w["p34"]) > 0.75
        f["window"] = np.asarray(w["p34_72"]) - np.asarray(w["p34_24"])
    return np.stack([np.broadcast_to(v, a.shape) for v in f.values()], -1).astype(float), list(f)


def predict_hazard(params, c3, hour, w, lag, which="main"):
    def rule(phase):
        spec = params[phase]
        x, names = _hazard_design(c3, hour, w, lag, phase)
        assert spec["names"] == names
        return expit(np.einsum("...k,k->...", x, np.array(spec["coef"])) + spec["bias"])

    if which == "weather":
        return rule("weather")
    return np.where(np.isfinite(lag), rule("response"), rule("pre"))


def fit_regional_hazard():
    """Fit six-hour departure rules on 542 Irma training households outside the study counties."""
    f = pd.read_csv(PROCESSED_DIR / "irma_survey.csv")
    h = f[f.t == 0][["pid", "split", "county", "region", "c3"]].copy()
    h = h[h.county.ne("Unknown")]
    raw = pd.read_csv(RAW_DIR / "irma_survey" / "Wong_Hurricane_Irma_Dataset_Original.csv", skiprows=[1, 2])
    hour = pd.to_datetime(raw.Q29, format="%I:%M %p", errors="coerce").dt.hour
    h["hour"] = h.pid.map(hour)
    h["depart"] = h.pid.map(f[f.y == 1].set_index("pid").t)
    h = h[h.depart.isna() | h.hour.notna()].copy()
    h["end"] = (h.depart * 4 + h.hour // 6).fillna(SLOTS).astype(int)

    first, _, met = public_environment()
    h["announcement"] = h.county.map(first)
    h = h.drop(columns=["hour"]).merge(pd.DataFrame({"step": np.arange(SLOTS)}), how="cross").join(met, on=["county", "step"])
    h["lag"] = (h.step * 6 - h.announcement).where(h.step * 6 >= h.announcement)
    h["y"] = (h.end == h.step).astype(int)

    tr = h[h.region.eq("Other") & h.split.eq("train")]
    assert tr.pid.nunique() == 542 and tr.county.nunique() == 18
    assert not (set(tr.county) & set(COUNTIES))

    out = {}
    for phase in ["pre", "response", "weather"]:
        sub = tr[tr.step <= tr.end]
        if phase == "pre":
            sub = sub[sub.lag.isna()]
        if phase == "response":
            sub = sub[sub.lag.notna()]
        x, names = _hazard_design(sub.c3, (sub.step % 4) * 6, sub, sub.lag.to_numpy(), phase)
        kwargs = {"alpha": 2.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.5}
        reg = LogisticRegression(**kwargs, max_iter=1500, tol=1e-9).fit(x, sub.y)
        out[phase] = dict(
            coef=reg.coef_[0].tolist(),
            bias=float(reg.intercept_[0]),
            names=names,
            events=int(sub.y.sum()),
            windows=len(sub),
        )
    (PROCESSED_DIR / "regional_hazard.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def initial_population(seed: int, n: int = 10000, reach: float = 0.7):
    """Sample matched household profiles, zones, order receipt, and k=4 contact networks."""
    rng = np.random.default_rng(seed)
    irma = pd.read_csv(PROCESSED_DIR / "irma_survey.csv")
    people = irma[(irma.split == "train") & (irma.t == 0)]
    idx = np.tile(rng.choice(len(people), n // 2), 2)
    cats = people.iloc[idx][[f"c{k}" for k in range(8)]].to_numpy(dtype=np.int64)
    zone = np.r_[np.zeros(n // 2, dtype=int), np.tile([1, 2, 3], n // 6 + 1)[: n // 2]]
    rng.shuffle(zone[n // 2 :])
    reached = np.tile(rng.random(n // 2) < reach, 2)
    donors = np.zeros((n, 4), dtype=np.int32)
    for k in range(0, n, 50):
        z = rng.random((50, 50))
        np.fill_diagonal(z, np.inf)
        donors[k : k + 50] = k + z.argsort(1)[:, :4]
    return cats, zone, reached, donors, rng.random((SLOTS, 2, n))


if __name__ == "__main__":
    with threadpool_limits(1):
        fit_regional_hazard()
    print("Fitted six-hour regional departure rules.")
