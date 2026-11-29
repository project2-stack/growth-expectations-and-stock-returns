"""Offline tests for the hypothesis calculations. Run with: python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.hypotheses import implied_growth, market_pe, realised_growth, run_h2, to_markdown

T = pd.Timestamp


def test_implied_growth_returns_pe_to_market_in_three_years():
    # At the market multiple, earnings need only grow at the required return.
    assert implied_growth(20, 20, 0.08, 3) == pytest.approx(0.08)
    # At twice the market multiple: 1.08 x 2^(1/3) - 1, about 36% a year.
    assert implied_growth(40, 20, 0.08, 3) == pytest.approx(1.08 * 2 ** (1 / 3) - 1)
    # Check the definition directly: after three years the P/E equals the market's.
    g = implied_growth(40, 20, 0.08, 3)
    price, eps = 40.0, 1.0
    assert (price * 1.08 ** 3) / (eps * (1 + g) ** 3) == pytest.approx(20)
    assert implied_growth(10, 20, 0.08, 3) < 0.08


def test_market_pe_is_the_median_over_profitable_firms():
    snapshot = pd.DataFrame({"ticker": ["A", "B", "C", "D"], "eps": [1.0, 2.0, 1.0, -1.0]})
    prices = pd.Series({"A": 10.0, "B": 40.0, "C": 30.0, "D": 50.0})
    assert market_pe(snapshot, prices) == pytest.approx(20.0)


def test_realised_growth_uses_first_reported_value_three_years_later():
    eps = pd.DataFrame({
        "ticker": ["X", "X", "X"],
        "fy_end": [T("2019-12-31"), T("2022-12-31"), T("2022-12-31")],
        "filed": [T("2020-02-01"), T("2023-02-01"), T("2024-02-01")],
        "eps_adj": [1.0, 1.331, 9.0],  # the 2024 restatement must be ignored
    })
    assert realised_growth(eps, "X", T("2019-12-31"), 1.0, 3) == pytest.approx(0.10)


def test_realised_growth_is_missing_for_losses():
    eps = pd.DataFrame({"ticker": ["X"], "fy_end": [T("2022-12-31")],
                        "filed": [T("2023-02-01")], "eps_adj": [-0.5]})
    assert np.isnan(realised_growth(eps, "X", T("2019-12-31"), 1.0, 3))


def test_h2_detects_a_clear_difference():
    months = pd.date_range("2015-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(0)
    market = pd.Series(rng.normal(0.008, 0.04, 120), index=months)
    returns = pd.DataFrame({"A": market + rng.normal(0, 0.01, 120),
                            "B": market + 0.005 + rng.normal(0, 0.01, 120)}, index=months)
    result = run_h2(returns, pd.Series(0.0, index=months), market)
    assert result.loc["Mean return, B minus A", "estimate_annual"] > 0
    assert result.loc["CAPM alpha, B minus A", "t"] > 2


def test_markdown_table():
    table = to_markdown(pd.DataFrame({"x": [0.12345]}, index=["row"]))
    assert "| row | 0.123 |" in table
