"""Investor sentiment index.

The index is the average of two standardised monthly series:
    - University of Michigan Consumer Sentiment (higher = more optimistic)
    - the VIX, with its sign reversed (a lower VIX = more optimistic)

Each series is standardised with an expanding window: the mean and standard
deviation at each month use only the months up to that point. The value of
the index at any date therefore depends only on data available at that date.
FRED provides both series from 1990, so the index has several years of
history before the sample begins in 2010.

High values indicate optimism and low values indicate pessimism.

Run from the repository root, after src/data.py:
    python -m src.sentiment
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_index(inputs: pd.DataFrame, min_history: int = 36) -> pd.Series:
    """Sentiment index from month-end consumer sentiment and monthly VIX.

    min_history is the number of months required before a value is reported,
    so that early standardisations do not rest on a handful of observations.
    """
    data = inputs[["consumer_sentiment", "vix"]].dropna()
    mean = data.expanding(min_periods=min_history).mean()
    std = data.expanding(min_periods=min_history).std()
    z = (data - mean) / std
    index = (z["consumer_sentiment"] - z["vix"]) / 2
    return index.dropna().rename("sentiment")


def regimes(index: pd.Series, low: float = 1 / 3, high: float = 2 / 3) -> pd.Series:
    """Label each month as low, mid, or high sentiment.

    The cut-offs are full-sample quantiles. The labels are used only to
    compare returns across sentiment states (hypothesis H3), never to form
    a portfolio, so full-sample cut-offs introduce no look-ahead into returns.
    """
    lower, upper = index.quantile(low), index.quantile(high)
    labels = pd.Series("mid", index=index.index, name="regime")
    labels[index <= lower] = "low"
    labels[index >= upper] = "high"
    return labels


def lagged_regimes(index: pd.Series, low: float = 1 / 3, high: float = 2 / 3) -> pd.Series:
    """The regime of the previous month, aligned to each return month.

    A return in month t is compared with sentiment at the end of month t-1,
    so that the test asks if sentiment predicts later returns.
    """
    return regimes(index, low, high).shift(1).rename("prior_regime")


if __name__ == "__main__":
    from src.data import load_config

    cfg = load_config()
    processed = Path(cfg["paths"]["processed"])
    inputs = pd.read_csv(processed / "sentiment_inputs_monthly.csv",
                         index_col=0, parse_dates=True)

    s_cfg = cfg["sentiment"]
    index = build_index(inputs, s_cfg["min_history_months"])
    labels = regimes(index, s_cfg["low_tercile"], s_cfg["high_tercile"])

    out = pd.concat([index, labels], axis=1)
    out.to_csv(processed / "sentiment_index_monthly.csv")

    sample = out.loc[cfg["sample"]["start"]:]
    print(f"Sentiment index: {out.index.min():%Y-%m} to {out.index.max():%Y-%m}")
    print("Months in each regime since the sample start:")
    print(sample["regime"].value_counts().to_string())
