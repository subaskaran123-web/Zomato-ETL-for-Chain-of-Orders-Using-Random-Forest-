"""How far will an order chain go?

A chain is one customer's consecutive orders, each within 30 days of the last.
Usage: python src/chain_length.py [orders.csv]
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

from pipeline import HORIZON, extract, transform

FEATURES = ["chain_position", "order_value", "discount", "delivery_minutes",
            "rating", "days_since_prev", "hour", "weekday"]


def build_chains(df):
    df = df.copy()
    new = df["days_since_prev"].isna() | (df["days_since_prev"] > HORIZON.days)
    df["chain_id"] = new.cumsum()
    g = df.groupby("chain_id")
    df["chain_position"] = g.cumcount() + 1
    df["chain_start"] = g["order_time"].transform("min")
    df["chain_end"] = g["order_time"].transform("max")
    df["final_length"] = g["order_id"].transform("size")
    df["remaining"] = df["final_length"] - df["chain_position"]
    # A chain is finished only after 30 quiet days
    df["finished"] = df["chain_end"] < df["order_time"].max() - HORIZON
    return df


def step_table(df):
    """Of orders at position n with a known outcome, how many led to n+1?"""
    known = df[(df["remaining"] > 0) | df["finished"]]
    table = known.groupby("chain_position")["remaining"].agg(
        orders="size", continued=lambda s: (s > 0).mean())
    return table.round(3)


def train(df):
    done = df[df["finished"]]
    cutoff = done["chain_start"].quantile(.8)
    tr = done[done["chain_end"] < cutoff - HORIZON]
    te = done[done["chain_start"] >= cutoff]
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestRegressor(n_estimators=200, min_samples_leaf=30,
                              n_jobs=-1, random_state=42))
    model.fit(tr[FEATURES], tr["remaining"])
    mae = mean_absolute_error(te["remaining"], model.predict(te[FEATURES]))
    base = mean_absolute_error(te["remaining"], [tr["remaining"].mean()] * len(te))
    print(f"MAE (orders): Random Forest {mae:.2f} | predict-the-average {base:.2f}")
    return model


if __name__ == "__main__":
    df = build_chains(transform(extract(sys.argv[1] if len(sys.argv) > 1 else None)))
    print(step_table(df).head(10).to_string())
    print("Longest chain seen:", df["final_length"].max())
    model = train(df)

    active = df[~df["finished"]].groupby("chain_id").tail(1).copy()
    active["predicted_max_orders"] = (
        active["chain_position"] + model.predict(active[FEATURES])).round(1)
    cols = ["customer_id", "chain_position", "predicted_max_orders"]
    active[cols].to_csv("chain_predictions.csv", index=False)
    print(active[cols].head().to_string(index=False))
