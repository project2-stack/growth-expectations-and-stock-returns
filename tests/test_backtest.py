"""Offline tests for the backtest and metrics. Run with: python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.backtest import basket_returns, hold_basket, holding_months, turnover
from src.metrics import annual_return, max_drawdown, sharpe_ratio

T = pd.Timestamp
MONTHS = pd.date_range("2020-01-31", "2022-12-31", freq="ME")


def test_holding_months_run_from_may_to_next_april():
    # 29 April 2022 is a Friday, so the month label 30 April is later than the
    # rebalance date; April must still belong to the earlier holding period.
    months = holding_months(MONTHS, T("2021-04-30"), T("2022-04-29"))
    assert months[0] == T("2021-05-31") and months[-1] == T("2022-04-30")
    assert len(months) == 12


def test_buy_and_hold_weights_drift_with_prices():
    returns = pd.DataFrame({"X": [1.0, 0.0], "Y": [0.0, 0.0]}, index=MONTHS[:2])
    returns.loc[MONTHS[1], "X"] = 0.10
    out, end_weights = hold_basket(returns, ["X", "Y"], MONTHS[:2])
    # Month 1: X doubles, so X holds 2/3 of the basket in month 2.
    assert out.iloc[0] == pytest.approx(0.5)
    assert out.iloc[1] == pytest.approx(2 / 3 * 0.10)
    assert end_weights["X"] > 2 / 3


def test_missing_return_reweights_remaining_members():
    returns = pd.DataFrame({"X": [np.nan], "Y": [0.04]}, index=MONTHS[:1])
    out, _ = hold_basket(returns, ["X", "Y"], MONTHS[:1])
    assert out.iloc[0] == pytest.approx(0.04)


def test_turnover_and_costs():
    assert turnover(None, ["X", "Y"]) == 1.0
    assert turnover(pd.Series({"X": 0.5, "Y": 0.5}), ["X", "Y"]) == 0.0
    assert turnover(pd.Series({"X": 1.0}), ["Y"]) == 2.0

    returns = pd.DataFrame(0.0, index=MONTHS, columns=["X", "Y"])
    baskets = pd.DataFrame({"rebalance": [T("2020-04-30")] * 2,
                            "basket": ["A", "A"], "ticker": ["X", "Y"]})
    out = basket_returns(baskets, returns, "A", cost_bps=10)
    assert out["A"].iloc[0] == pytest.approx(-0.001)  # 100% turnover x 10 bps
    assert out["A"].iloc[1] == 0.0


def test_empty_basket_year_is_missing_and_not_zero():
    returns = pd.DataFrame(0.01, index=MONTHS, columns=["X"])
    baskets = pd.DataFrame({"rebalance": [T("2020-04-30"), T("2021-04-30")],
                            "basket": ["B", "A"], "ticker": ["X", "X"]})
    out = basket_returns(baskets, returns, "A", cost_bps=0)
    assert out.loc["2020-05-31":"2021-04-30", "A"].isna().all()
    assert out.loc["2021-05-31", "A"] == pytest.approx(0.01)


def test_metrics_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20], index=MONTHS[:3])
    assert max_drawdown(r) == pytest.approx(-0.50)
    assert max_drawdown(pd.Series([-0.2, 0.1], index=MONTHS[:2])) == pytest.approx(-0.2)
    flat = pd.Series([0.01] * 12, index=MONTHS[:12])
    assert annual_return(flat) == pytest.approx(1.01 ** 12 - 1)
    noisy = pd.Series([0.02, 0.00] * 6, index=MONTHS[:12])
    rf = pd.Series(0.0, index=MONTHS[:12])
    assert sharpe_ratio(noisy, rf) == pytest.approx(0.01 / noisy.std() * np.sqrt(12))
