"""Regularized logistic departure models for the Hurricane Ian and Hurricane Irma surveys."""
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .paths import PRIMARY_SEED, PROCESSED_DIR, RAW_DIR

EXTRA_COLS = [f"x{i}" for i in range(8)]


@lru_cache(maxsize=1)
def county_order_days():
    source = RAW_DIR / "hevod" / "HEvOD_2014-2022.csv"
    raw = pd.read_csv(source, sep="|")
    mask = (raw["Event Name"] == "Hurricane Irma") & raw.State.eq("FL") & raw["Order Type Code"].eq(1)
    a = raw[mask].copy()
    a = a[~a["Evacuation Area"].str.startswith("All visitors", na=False)]
    a["county"] = a.County.str.removesuffix(" County")
    a["first"] = (pd.to_datetime(a["Announcement Date"]) - pd.Timestamp("2017-09-03")).dt.days
    return a.groupby("county")["first"].min().to_dict()


def add_features_irma(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["x0"] = df["x1"] = np.nan
    county = df.county.fillna("Unknown")
    known = county.ne("Unknown")
    county_groups = [["Monroe"], ["Pinellas", "Hillsborough"], ["Brevard"], ["Lee"], ["Collier"]]
    for i, names in enumerate(county_groups, start=2):
        df[f"x{i}"] = county.isin(names).astype(float).where(known)
    delta = (df.t - county.map(county_order_days())).fillna(0).clip(lower=0)
    df["x7"] = (np.log1p(delta) / 3).where(known)
    return df


def add_features_ian(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df[EXTRA_COLS] = np.nan
    df["x0"], df["x1"] = df.cue.astype(float), df.cone.astype(float)
    return df


def design_matrix(df: pd.DataFrame, case: str, version: str) -> pd.DataFrame:
    if case == "ian":
        x = dict(
            t=df.t,
            worry=df.c6 - 2,
            arranged=df.c7.eq(0),
            inapplicable=df.c7.eq(2),
            risk=(df.risk - 0.5) * 2,
        )
        if version != "old":
            x["cue"] = df.x0
        if version in ("context", "context_time"):
            x["cone"] = df.x1
        if version == "context_time":
            x["cue_by_time"] = df.x0 * (df.t - 0.5)
            x["cone_by_time"] = df.x1 * (df.t - 0.5)
        return pd.DataFrame(x).astype(float)

    x = {f"day{i}": df.t.eq(i).astype(float) * 5 for i in range(14)}
    for j, n in enumerate((7, 5, 7, 4)):
        if j < 3 and version.endswith("_lean"):
            continue
        x.update({f"c{j}_{k}": df[f"c{j}"].eq(k) for k in range(n)})
    x["mandatory"], x["voluntary"] = df.c4.eq(0), df.c5.eq(0)
    x["elapsed"] = np.log1p(df.days.fillna(0))
    if version != "old":
        x["county_unknown"] = df.x2.isna()
        x["public"] = df.x7.gt(0)
        x["public_elapsed"] = df.x7.fillna(0) * 3
        for k in EXTRA_COLS[2:7]:
            area = df[k].fillna(0)
            x[k] = area
            if version.startswith("trend"):
                x[k + "_time"] = area * (df.t - 4.5).clip(-3, 3)
            if version.startswith("daily"):
                for j in range(2, 8):
                    x[k + f"_day{j}"] = area * df.t.eq(j)
    return pd.DataFrame(x).astype(float)


def predict_irma_daily(frame: pd.DataFrame) -> np.ndarray:
    params = json.loads((PROCESSED_DIR / "irma_model.json").read_text(encoding="utf-8"))
    df = add_features_irma(frame)
    block = design_matrix(df, "irma", params["version"])
    return expit(block.dot(pd.Series(params["weights"])).to_numpy() + params["intercept"])


def _logistic_estimator(alpha: float):
    penalty = {"alpha": alpha} if "alpha" in LogisticRegression().get_params() else {"C": 1.0 / alpha}
    return LogisticRegression(**penalty, max_iter=2000, tol=1e-8)


def _candidate_specs(case: str):
    yield "old", 2
    keys = ("cue", "context", "context_time") if case == "ian" else (
        "area", "area_lean", "trend", "trend_lean", "daily", "daily_lean"
    )
    for key in keys:
        for alpha in (1, 2, 5):
            yield key, alpha


def select_and_fit_survey(frame: pd.DataFrame, case: str):
    """Select specification via fivefold respondent-grouped cross-validation within train."""
    train = frame.loc[frame.split.eq("train") & frame.y.notna()].copy()
    y = train.y.to_numpy()
    people = train.groupby("pid").y.max()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=PRIMARY_SEED)
    folds = [train.pid.isin(people.index[held]).to_numpy() for _, held in cv.split(people, people)]

    rows = []
    for key, alpha in _candidate_specs(case):
        X = design_matrix(train, case, key).to_numpy()
        pred = np.full(len(y), np.nan)
        for held in folds:
            reg = _logistic_estimator(alpha).fit(X[~held], y[~held])
            pred[held] = reg.predict_proba(X[held])[:, 1]
        delta = (y - pred) ** 2
        rows.append(
            dict(
                version=key,
                alpha=alpha,
                brier=delta.mean(),
                logloss=log_loss(y, pred),
                auc=roc_auc_score(y, pred),
            )
        )
    best = pd.DataFrame(rows).sort_values(["brier", "logloss"]).iloc[0]
    D = design_matrix(train, case, best.version)
    fitted = _logistic_estimator(float(best.alpha)).fit(D.to_numpy(), y)
    params = dict(
        version=best.version,
        alpha=int(best.alpha),
        intercept=float(fitted.intercept_[0]),
        weights=dict(zip(D.columns, fitted.coef_[0])),
    )
    (PROCESSED_DIR / f"{case}_model.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return fitted, best.version


def fit_all_surveys():
    inputs = {
        "ian": add_features_ian(pd.read_csv(PROCESSED_DIR / "ian_survey_base.csv")),
        "irma": add_features_irma(pd.read_csv(PROCESSED_DIR / "irma_survey_base.csv")),
    }
    for case, df in inputs.items():
        reg, version = select_and_fit_survey(df, case)
        df["p_v1"] = df.p
        df["p"] = reg.predict_proba(design_matrix(df, case, version).to_numpy())[:, 1]
        if case == "irma":
            assert np.allclose(df.p, predict_irma_daily(df))
        df.to_csv(PROCESSED_DIR / f"{case}_survey.csv", index=False, encoding="utf-8-sig", float_format="%.12g")


if __name__ == "__main__":
    with threadpool_limits(1):
        fit_all_surveys()
    print("Fitted Ian and Irma survey rules.")
