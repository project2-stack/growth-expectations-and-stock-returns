"""Offline tests for the hypothesis calculations. Run with: python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src.hypotheses import implied_growth, realised_growth, run_h2, to_markdown

T = pd.Timestamp


def test_implied_growth_rises_with_pe():
    # P/E of 50 with a 9% required return implies 7% long-run growth.
    assert implied_growth(50, 0.09) == pytest.approx(0.07)
    assert implied_growth(10, 0.09) < implied_growth(50, 0.09)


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
