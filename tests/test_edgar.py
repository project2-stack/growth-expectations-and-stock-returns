"""Offline tests for the EDGAR parsing functions. Run with: python -m pytest"""
import pandas as pd

from src.edgar import annual_eps, document_text, phrase_count, shares_outstanding


def test_phrase_count_handles_markup_case_and_spacing():
    raw = ("<p>Artificial <b>Intelligence</b> is central.</p>"
           "<p>artificial&#160;intelligence and ARTIFICIAL\nINTELLIGENCE.</p>"
           "<p>Artificial intelligences and artificially intelligent do not count.</p>")
    assert phrase_count(document_text(raw), "artificial intelligence") == 3


def test_annual_eps_keeps_first_reported_full_year_values():
    facts = {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": [
        # FY2021 as first reported, then restated in the next 10-K
        {"start": "2021-01-01", "end": "2021-12-31", "val": 2.00, "form": "10-K", "filed": "2022-02-15"},
        {"start": "2021-01-01", "end": "2021-12-31", "val": 1.80, "form": "10-K", "filed": "2023-02-15"},
        {"start": "2022-01-01", "end": "2022-12-31", "val": 2.50, "form": "10-K", "filed": "2023-02-15"},
        # A quarter inside a 10-K and a 10-Q value are both excluded
        {"start": "2022-10-01", "end": "2022-12-31", "val": 0.70, "form": "10-K", "filed": "2023-02-15"},
        {"start": "2022-01-01", "end": "2022-03-31", "val": 0.60, "form": "10-Q", "filed": "2022-05-01"},
    ]}}}}}
    eps = annual_eps(facts)
    assert list(eps["eps"]) == [2.00, 2.50]
    assert eps["filed"].iloc[0] == pd.Timestamp("2022-02-15")


def test_annual_eps_falls_back_to_basic_and_handles_missing():
    basic = {"facts": {"us-gaap": {"EarningsPerShareBasic": {"units": {"USD/shares": [
        {"start": "2022-01-01", "end": "2022-12-31", "val": 1.0, "form": "10-K", "filed": "2023-02-01"},
    ]}}}}}
    assert list(annual_eps(basic)["eps"]) == [1.0]
    assert annual_eps({}).empty


def test_shares_outstanding_sums_share_classes():
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2023-01-20", "val": 300, "accn": "A1", "filed": "2023-02-01"},
        {"end": "2023-01-20", "val": 200, "accn": "A1", "filed": "2023-02-01"},
    ]}}}}}
    assert list(shares_outstanding(facts)["shares"]) == [500]
