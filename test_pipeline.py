import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from pipeline import FEATURES, make_demo, transform


def test_features_do_not_use_future_orders():
    raw = make_demo(n_customers=50)
    cut = pd.Timestamp("2025-07-01")
    full = transform(raw)
    past = transform(raw[raw["order_time"] <= cut])
    pd.testing.assert_frame_equal(
        full[full["order_time"] <= cut][FEATURES].reset_index(drop=True),
        past[FEATURES].reset_index(drop=True))


def test_duplicates_removed():
    raw = make_demo(n_customers=10)
    assert len(transform(pd.concat([raw, raw]))) == len(raw)


def test_missing_column_raises():
    with pytest.raises(ValueError):
        transform(make_demo(n_customers=5).drop(columns="rating"))
