"""Train flight arrival-delay models on official BTS On-Time Performance data.

Prediction point: BEFORE departure (at booking / schedule time).
Only schedule-known features are used: airline, origin, destination, date,
scheduled departure/arrival times, scheduled elapsed time and distance.
Actual departure delay, taxi times, wheels-off/on and delay-cause columns are
deliberately excluded because they are unknown before departure (leakage).

Train month: May 2025. Held-out test month: June 2025 (temporal split).
Outputs: model.json (coefficients + lookup tables for the browser demo)
         metrics.json (held-out metrics vs simple baselines)
"""
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, recall_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = {
    "2025_5": "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_5.zip",
    "2025_6": "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_6.zip",
}
COLS = [
    "FlightDate", "Month", "DayofMonth", "DayOfWeek", "Reporting_Airline",
    "Origin", "Dest", "CRSDepTime", "CRSArrTime", "CRSElapsedTime",
    "Distance", "ArrDelay", "ArrDel15", "Cancelled", "Diverted",
]
TOP_N = 40  # one-hot only the busiest airports; others fall into "OTHER"


def load_month(tag: str) -> pd.DataFrame:
    path = DATA / f"bts_{tag}.zip"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Download it from {SOURCES[tag]} (see README).")
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(z.open(name), usecols=COLS, low_memory=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]
    df = df.dropna(subset=["ArrDelay", "ArrDel15", "CRSDepTime",
                           "CRSArrTime", "CRSElapsedTime", "Distance"])
    return df.reset_index(drop=True)


def hhmm_to_minutes(v: pd.Series) -> pd.Series:
    v = v.astype(int)
    return (v // 100) * 60 + (v % 100)


class FeatureBuilder:
    """Schedule-known features + train-only historical delay-rate lookups."""

    def __init__(self, top_n: int = TOP_N):
        self.top_n = top_n

    def fit(self, df: pd.DataFrame):
        self.airlines = sorted(df["Reporting_Airline"].dropna().unique())
        self.origins = df["Origin"].value_counts().head(self.top_n).index.tolist()
        self.dests = df["Dest"].value_counts().head(self.top_n).index.tolist()
        self.global_rate = float(df["ArrDel15"].mean())
        self.global_mean_delay = float(df["ArrDelay"].mean())

        def rate_table(key_cols, min_count=200):
            g = df.groupby(key_cols)["ArrDel15"].agg(["mean", "count"])
            g = g[g["count"] >= min_count]
            if len(key_cols) == 1:
                return {str(k): round(float(v), 4) for k, v in g["mean"].items()}
            return {"|".join(map(str, k)): round(float(v), 4)
                    for k, v in g["mean"].items()}

        self.rate_airline = rate_table(["Reporting_Airline"], 100)
        self.rate_origin = rate_table(["Origin"])
        self.rate_dest = rate_table(["Dest"])
        self.rate_route = rate_table(["Origin", "Dest"], 100)
        dep_hour = hhmm_to_minutes(df["CRSDepTime"]) // 60
        self.rate_dep_hour = {
            str(int(h)): round(float(r), 4)
            for h, r in df.groupby(dep_hour)["ArrDel15"].mean().items()
        }
        # median distance / duration per route, for demo defaults
        med = df.groupby(["Origin", "Dest"]).agg(
            dist=("Distance", "median"), dur=("CRSElapsedTime", "median"),
            n=("Distance", "size"))
        med = med[med["n"] >= 20]
        self.route_defaults = {
            f"{o}|{d}": [float(r.dist), float(r.dur)]
            for (o, d), r in med.iterrows()
        }
        self.airport_names = {}
        return self

    def transform(self, df: pd.DataFrame):
        dep_min = hhmm_to_minutes(df["CRSDepTime"])
        arr_min = hhmm_to_minutes(df["CRSArrTime"])
        dep_hour = dep_min / 60.0
        feats = pd.DataFrame(index=df.index)
        feats["month"] = df["Month"].astype(float)
        feats["day_of_week"] = df["DayOfWeek"].astype(float)
        feats["is_weekend"] = (df["DayOfWeek"] >= 6).astype(float)
        feats["dep_hour_sin"] = np.sin(2 * math.pi * dep_hour / 24)
        feats["dep_hour_cos"] = np.cos(2 * math.pi * dep_hour / 24)
        feats["arr_hour"] = arr_min / 60.0
        feats["distance"] = df["Distance"].astype(float)
        feats["scheduled_duration"] = df["CRSElapsedTime"].astype(float)
        feats["rate_airline"] = df["Reporting_Airline"].map(
            self.rate_airline).fillna(self.global_rate)
        feats["rate_origin"] = df["Origin"].map(
            self.rate_origin).fillna(self.global_rate)
        feats["rate_dest"] = df["Dest"].map(
            self.rate_dest).fillna(self.global_rate)
        route = df["Origin"] + "|" + df["Dest"]
        feats["rate_route"] = route.map(self.rate_route).fillna(self.global_rate)
        feats["rate_dep_hour"] = (dep_min // 60).astype(int).astype(str).map(
            self.rate_dep_hour).fillna(self.global_rate)
        for a in self.airlines:
            feats[f"airline_{a}"] = (df["Reporting_Airline"] == a).astype(float)
        for o in self.origins:
            feats[f"origin_{o}"] = (df["Origin"] == o).astype(float)
        for d in self.dests:
            feats[f"dest_{d}"] = (df["Dest"] == d).astype(float)
        return feats


def main():
    train_raw, test_raw = load_month("2025_5"), load_month("2025_6")
    train, test = clean(train_raw), clean(test_raw)
    fb = FeatureBuilder().fit(train)
    X_train, X_test = fb.transform(train), fb.transform(test)
    y_train, y_test = train["ArrDel15"].astype(int), test["ArrDel15"].astype(int)
    d_train, d_test = train["ArrDelay"].astype(float), test["ArrDelay"].astype(float)

    # standardise numeric block for stable coefficients; keep means/stds for JS
    means, stds = X_train.mean(), X_train.std().replace(0, 1)
    Z_train, Z_test = (X_train - means) / stds, (X_test - means) / stds

    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(Z_train, y_train)
    prob = clf.predict_proba(Z_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    base_rate = float(y_train.mean())
    base_prob = np.full(len(y_test), base_rate)

    reg = Ridge(alpha=10.0)
    # clip extreme delays while fitting so rare multi-hour outliers do not
    # dominate the coefficients; evaluation below uses raw held-out delays
    reg.fit(Z_train, d_train.clip(-30, 180))
    delay_pred = reg.predict(Z_test)
    median_delay = float(d_train.median())

    metrics = {
        "dataset": {
            "source": "U.S. Bureau of Transportation Statistics (BTS), "
                      "Reporting Carrier On-Time Performance",
            "source_urls": SOURCES,
            "licence": "U.S. Government open data (public domain)",
            "train_rows_raw": int(len(train_raw)),
            "test_rows_raw": int(len(test_raw)),
            "train_rows_used": int(len(train)),
            "test_rows_used": int(len(test)),
            "train_period": [str(train["FlightDate"].min()),
                             str(train["FlightDate"].max())],
            "test_period": [str(test["FlightDate"].min()),
                            str(test["FlightDate"].max())],
            "excluded": "cancelled and diverted flights, rows missing "
                        "arrival delay or schedule fields",
        },
        "classification_delayed_over_15min": {
            "test_positive_rate": round(float(y_test.mean()), 4),
            "model": {
                "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "precision": round(float(precision_score(y_test, pred)), 4),
                "recall": round(float(recall_score(y_test, pred)), 4),
                "f1": round(float(f1_score(y_test, pred)), 4),
                "brier": round(float(brier_score_loss(y_test, prob)), 4),
            },
            "baseline_always_train_rate": {
                "roc_auc": 0.5,
                "accuracy": round(float(accuracy_score(
                    y_test, np.zeros(len(y_test), dtype=int))), 4),
                "brier": round(float(brier_score_loss(y_test, base_prob)), 4),
            },
        },
        "regression_arrival_delay_minutes": {
            "model": {
                "mae": round(float(mean_absolute_error(d_test, delay_pred)), 3),
                "rmse": round(float(math.sqrt(
                    mean_squared_error(d_test, delay_pred))), 3),
            },
            "baseline_train_median": {
                "median_minutes": median_delay,
                "mae": round(float(mean_absolute_error(
                    d_test, np.full(len(d_test), median_delay))), 3),
                "rmse": round(float(math.sqrt(mean_squared_error(
                    d_test, np.full(len(d_test), median_delay)))), 3),
            },
        },
    }

    model = {
        "feature_names": list(X_train.columns),
        "means": {k: float(means[k]) for k in X_train.columns},
        "stds": {k: float(stds[k]) for k in X_train.columns},
        "clf_intercept": float(clf.intercept_[0]),
        "clf_coef": {k: float(c) for k, c in zip(X_train.columns, clf.coef_[0])},
        "reg_intercept": float(reg.intercept_),
        "reg_coef": {k: float(c) for k, c in zip(X_train.columns, reg.coef_)},
        "airlines": fb.airlines,
        "origins": fb.origins,
        "dests": fb.dests,
        "global_rate": fb.global_rate,
        "rate_airline": fb.rate_airline,
        "rate_origin": fb.rate_origin,
        "rate_dest": fb.rate_dest,
        "rate_route": fb.rate_route,
        "rate_dep_hour": fb.rate_dep_hour,
        "route_defaults": fb.route_defaults,
        "metrics": metrics,
    }
    (ROOT / "model.json").write_text(json.dumps(model))
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
