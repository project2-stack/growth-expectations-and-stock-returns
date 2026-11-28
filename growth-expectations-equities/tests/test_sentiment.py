"""Offline tests for the sentiment index. Run with: python -m pytest"""
import numpy as np
import pandas as pd

from src.sentiment import build_index, lagged_regimes, regimes


def make_inputs(n=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n, freq="ME")
    return pd.DataFrame({"consumer_sentiment": rng.normal(80, 10, n),
                         "vix": rng.normal(20, 5, n)}, index=dates)


def test_index_uses_only_past_data():
    inputs = make_inputs()
    full = build_index(inputs, min_history=36)
    truncated = build_index(inputs.iloc[:80], min_history=36)
    # Values up to month 80 must not change when later data is added.
    pd.testing.assert_series_equal(full.iloc[:len(truncated)], truncated)


def test_index_direction():
    inputs = make_inputs()
    base = build_index(inputs).iloc[-1]
    optimistic = inputs.copy()
    optimistic.iloc[-1] = [120, 10]  # high confidence, low VIX
    pessimistic = inputs.copy()
    pessimistic.iloc[-1] = [40, 60]  # low confidence, high VIX
    assert build_index(optimistic).iloc[-1] > base > build_index(pessimistic).iloc[-1]


def test_index_starts_after_minimum_history():
    index = build_index(make_inputs(), min_history=36)
    assert index.index[0] == make_inputs().index[35]


def test_regimes_split_into_thirds_and_lag_by_one_month():
    index = pd.Series(range(9), index=pd.date_range("2020-01-31", periods=9, freq="ME"),
                      dtype=float)
    labels = regimes(index)
    assert labels.value_counts().to_dict() == {"low": 3, "mid": 3, "high": 3}
    lagged = lagged_regimes(index)
    assert pd.isna(lagged.iloc[0])
    assert lagged.iloc[1] == labels.iloc[0]
