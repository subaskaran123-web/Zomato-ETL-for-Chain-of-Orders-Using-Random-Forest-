"""Zomato-style order-chain ETL + Random Forest.

Target: will the customer place another order within 30 days?
Usage:  python src/pipeline.py [orders.csv]
Without a CSV, SYNTHETIC demo data is generated (not real Zomato data).

CSV columns: order_id, customer_id, restaurant_id, order_time,
             order_value, discount, delivery_minutes, rating (may be blank)
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.pipeline import make_pipeline

HORIZON = pd.Timedelta(days=30)
REQUIRED = ["order_id", "customer_id", "restaurant_id", "order_time",
            "order_value", "discount", "delivery_minutes", "rating"]
FEATURES = ["order_value", "discount", "delivery_minutes", "rating", "order_number",
            "days_since_prev", "avg_gap_days", "avg_value_so_far", "discount_share",
            "same_restaurant", "hour", "weekday"]


def make_demo(n_customers=1500, seed=42):
    rng = np.random.default_rng(seed)
    rows, start = [], pd.Timestamp("2025-01-01")
    for c in range(n_customers):
        t = start + pd.Timedelta(days=rng.uniform(0, 300))
        habit = rng.gamma(2, 10)  # this customer's typical gap in days
        while t < pd.Timestamp("2026-01-01"):
            mins = max(10, rng.normal(35, 10))
            value = rng.gamma(5, 80)
            rating = float(np.clip(round(5 - (mins - 25) / 15 + rng.normal(0, .7)), 1, 5))
            rows.append((len(rows), c, rng.integers(0, 80), t, value,
                         value * rng.choice([0, .1, .3]), mins,
                         rating if rng.random() > .3 else np.nan))
            if rng.random() < (.20 if mins > 45 else .06):  # churn
                break
            t += pd.Timedelta(days=rng.exponential(habit) + .1)
    return pd.DataFrame(rows, columns=REQUIRED)


def extract(path=None):
    return pd.read_csv(path) if path else make_demo()


def transform(raw):
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = raw[REQUIRED].copy()
    df["order_time"] = pd.to_datetime(df["order_time"], errors="coerce")
    for col in ["order_value", "discount", "delivery_minutes", "rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["order_id", "customer_id", "order_time"])
    df = df.drop_duplicates("order_id")
    df = df.sort_values(["customer_id", "order_time"]).reset_index(drop=True)

    g = df.groupby("customer_id")
    df["order_number"] = g.cumcount() + 1
    df["days_since_prev"] = g["order_time"].diff().dt.total_seconds() / 86400
    df["avg_gap_days"] = g["days_since_prev"].transform(lambda s: s.expanding().mean())
    df["avg_value_so_far"] = g["order_value"].transform(lambda s: s.expanding().mean())
    df["discount_share"] = df["discount"] / df["order_value"].replace(0, np.nan)
    df["same_restaurant"] = (df["restaurant_id"] == g["restaurant_id"].shift()).astype(int)
    df["hour"] = df["order_time"].dt.hour
    df["weekday"] = df["order_time"].dt.dayofweek

    # Label: looks forward, so it is never used as a feature
    next_time = g["order_time"].shift(-1)
    df["reordered_30d"] = ((next_time - df["order_time"]) <= HORIZON).astype(int)
    return df


def load(df, path="order_features.csv"):
    df.to_csv(path, index=False)


def train(df):
    # Orders in the last 30 days have an unknown outcome
    known = df[df["order_time"] <= df["order_time"].max() - HORIZON]
    cutoff = known["order_time"].quantile(.8)
    # Training labels must be fully observed before the test period starts
    tr = known[known["order_time"] <= cutoff - HORIZON]
    te = known[known["order_time"] > cutoff]

    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced",
                               n_jobs=-1, random_state=42))
    model.fit(tr[FEATURES], tr["reordered_30d"])

    baseline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(tr[FEATURES], tr["reordered_30d"])
    base_prob = baseline.predict_proba(te[FEATURES])[:, 1]
    print(f"Logistic regression baseline ROC-AUC {roc_auc_score(te['reordered_30d'], base_prob):.3f}")

    prob = model.predict_proba(te[FEATURES])[:, 1]
    y = te["reordered_30d"]
    print(f"Train {len(tr):,} | Test {len(te):,} | Reorder rate {y.mean():.3f}")
    print(f"ROC-AUC {roc_auc_score(y, prob):.3f} | PR-AUC {average_precision_score(y, prob):.3f}")
    print(classification_report(y, prob >= .5, digits=3))

    imp = permutation_importance(model, te[FEATURES], y, scoring="roc_auc",
                                 n_repeats=5, random_state=42)
    print(pd.Series(imp.importances_mean, index=FEATURES)
          .sort_values(ascending=False).round(4).to_string())
    return model


def score_latest(model, df, path="reorder_scores.csv"):
    latest = df.groupby("customer_id").tail(1).copy()
    latest["reorder_probability"] = model.predict_proba(latest[FEATURES])[:, 1]
    cols = ["customer_id", "order_time", "reorder_probability"]
    latest[cols].sort_values("reorder_probability").to_csv(path, index=False)


if __name__ == "__main__":
    data = transform(extract(sys.argv[1] if len(sys.argv) > 1 else None))
    load(data)
    rf = train(data)
    score_latest(rf, data)
    joblib.dump(rf, "reorder_rf.joblib")
