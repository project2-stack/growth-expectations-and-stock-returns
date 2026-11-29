"""Offline tests for basket construction. Run with: python -m pytest"""
import pandas as pd
import pytest

from src.baskets import (earnings_snapshot, rebalance_dates, select_basket_a,
                         select_basket_b, split_adjust_eps)

T = pd.Timestamp


def test_rebalance_on_last_trading_day_of_april():
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    assert rebalance_dates(days, "2020-01-01", 4) == [T("2020-04-30"), T("2021-04-30")]


def test_split_adjustment_uses_only_splits_after_filing():
    splits = pd.DataFrame({"NVDA": 0.0}, index=pd.bdate_range("2019-01-01", "2024-12-31"))
    splits.loc[T("2021-07-20"), "NVDA"] = 4.0
    splits.loc[T("2024-06-10"), "NVDA"] = 10.0
    eps = pd.DataFrame({"ticker": ["NVDA", "NVDA"], "eps": [6.90, 3.00],
                        "filed": [T("2021-02-26"), T("2023-02-24")]})
    adjusted = split_adjust_eps(eps, splits)
    assert list(adjusted["split_factor"]) == [40.0, 10.0]
    assert adjusted["eps_adj"].round(4).tolist() == [0.1725, 0.3]


def test_basket_a_ranks_by_intensity_and_ignores_later_filings():
    mentions = pd.DataFrame({
        "ticker": ["LONG", "TECH", "ONE", "MID", "TECH"],
        "filed": [T("2020-02-01"), T("2020-03-01"), T("2020-03-15"), T("2020-02-10"),
                  T("2020-05-15")],  # filed after the rebalance: must be ignored
        # LONG: 50 mentions in 200,000 words = 2.5 per 10,000 words
        # TECH: 30 mentions in 40,000 words = 7.5 per 10,000 words
        # ONE: 1 mention, below the minimum of 3
        # MID: 12 mentions in 30,000 words = 4.0 per 10,000 words
        "mentions": [50, 30, 1, 12, 999],
        "words": [200_000, 40_000, 2_000, 30_000, 10_000],
    })
    basket = select_basket_a(mentions, T("2020-04-30"), size=2, min_size=1, min_mentions=3)
    assert list(basket["ticker"]) == ["TECH", "MID"]
    assert basket["intensity"].iloc[0] == pytest.approx(7.5)
    assert select_basket_a(mentions, T("2020-04-30"), size=2, min_size=4).empty


def test_basket_b_selects_high_growth_low_pe_and_excludes_basket_a():
    eps = pd.DataFrame({
        "ticker": ["G1", "G1", "G2", "G2", "V1", "V1", "AI", "AI", "NEG", "NEG"],
        "fy_end": [T("2018-12-31"), T("2019-12-31")] * 5,
        "filed": [T("2019-02-15"), T("2020-02-15")] * 5,
        "eps_adj": [1.0, 2.0, 1.0, 1.1, 1.0, 1.05, 1.0, 3.0, -1.0, 2.0],
    })
    snapshot = earnings_snapshot(eps, T("2020-04-30"))
    prices = pd.Series({"G1": 10.0, "G2": 50.0, "V1": 15.0, "AI": 30.0, "NEG": 5.0})
    basket = select_basket_b(snapshot, prices, exclude={"AI"},
                             growth_quantile=2 / 3, pe_quantile=1 / 3)
    # G1: growth 100%, P/E 5 (selected). G2: growth 10%, P/E 45. V1: growth 5%, P/E 14.
    # AI is excluded as a Basket A member, and NEG had negative prior earnings.
    assert list(basket["ticker"]) == ["G1"]


def test_basket_b_excludes_growth_from_a_near_zero_base():
    snapshot = pd.DataFrame({"ticker": ["TINY", "REAL"], "fy_end": [T("2019-12-31")] * 2,
                             "eps": [2.0, 2.0], "eps_prior": [0.05, 1.5]})
    prices = pd.Series({"TINY": 20.0, "REAL": 20.0})
    # TINY's prior earnings were 0.25% of its price, below the 1% floor.
    kept = select_basket_b(snapshot, prices, set(), growth_quantile=0.0, pe_quantile=1.0,
                           min_prior_yield=0.01)
    assert list(kept["ticker"]) == ["REAL"]
