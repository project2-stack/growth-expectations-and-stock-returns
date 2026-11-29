"""Annual construction of Basket A and Basket B.

Timing
    Baskets are formed on the last trading day of April each year. Most
    firms with December year ends file their 10-K by the end of March, so
    April gives a full set of annual reports. Only filings dated on or before
    the rebalance day are used, and each basket is held for the next twelve
    months.

Basket A, artificial intelligence companies
    For each firm, the latest 10-K filed in the previous 15 months. Firms are
    ranked by mentions of "artificial intelligence" per 10,000 words, and the
    top firms with at least three mentions enter the basket. If fewer firms than
    the minimum size qualify, the basket is left empty for that year.

Basket B, high earnings growth and low valuation
    Among the remaining firms with positive earnings in the latest two
    fiscal years, and prior-year earnings of at least 1% of the share price:
    earnings-per-share growth in the top third and a price-to-earnings ratio
    in the bottom third. Firms with several share classes are counted once.

Stock splits
    Earnings per share are reported on the share count at the time of
    filing, while historical prices from Yahoo Finance are restated for all
    later splits. Each reported figure is therefore divided by the product
    of all splits after its filing date, which puts earnings and prices on
    the same basis.

Run from the repository root, after src/edgar.py:
    python -m src.baskets
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MAX_FILING_AGE = pd.DateOffset(months=15)


# --------------------------------------------------------------------------
# Building blocks (pure functions, tested offline)
# --------------------------------------------------------------------------

def rebalance_dates(trading_days: pd.DatetimeIndex, start: str, month: int) -> list[pd.Timestamp]:
    """The last trading day of the given month in each year from start."""
    days = pd.Series(trading_days[trading_days >= pd.Timestamp(start)])
    in_month = days[days.dt.month == month]
    return list(in_month.groupby(in_month.dt.year).max())


def split_adjust_eps(eps: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Add eps_adj: reported EPS divided by all splits after the filing date."""
    eps = eps.copy()
    factors = []
    for ticker, filed in zip(eps["ticker"], eps["filed"]):
        if ticker in splits:
            later = splits.loc[splits.index > filed, ticker]
            later = later[later > 0]
            factors.append(float(np.prod(later)) if len(later) else 1.0)
        else:
            factors.append(1.0)
    eps["split_factor"] = factors
    eps["eps_adj"] = eps["eps"] / eps["split_factor"]
    return eps


def latest_before(records: pd.DataFrame, date: pd.Timestamp,
                  max_age: pd.DateOffset = MAX_FILING_AGE) -> pd.DataFrame:
    """For each ticker, the most recent record filed on or before the date
    and no more than max_age earlier."""
    window = records[(records["filed"] <= date) & (records["filed"] > date - max_age)]
    return window.sort_values("filed").groupby("ticker").tail(1)


def select_basket_a(mentions: pd.DataFrame, date: pd.Timestamp, size: int,
                    min_size: int, min_mentions: int = 3) -> pd.DataFrame:
    """Firms ranked by mentions per 10,000 words of their latest 10-K.

    Intensity is used in place of the raw count, since a raw count favours
    long filings: large financial firms discuss AI at length among their
    risk factors without AI being central to their business. A minimum
    number of mentions keeps a single passing mention in a short filing from
    ranking highly.
    """
    latest = latest_before(mentions, date).copy()
    latest = latest[(latest["mentions"] >= min_mentions) & (latest["words"] > 0)]
    if len(latest) < min_size:
        return latest.iloc[0:0]
    latest["intensity"] = latest["mentions"] / latest["words"] * 10_000
    return latest.sort_values(["intensity", "ticker"], ascending=[False, True]).head(size)


def earnings_snapshot(eps: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Latest and prior-year split-adjusted EPS for each ticker, as known on the date.

    The latest fiscal year must end within MAX_FILING_AGE of the date. The
    prior year is the fiscal year ending 330 to 400 days before it.
    """
    known = eps[eps["filed"] <= date]
    latest = known[known["fy_end"] > date - MAX_FILING_AGE]
    latest = latest.sort_values("fy_end").groupby("ticker").tail(1)

    rows = []
    for rec in latest.itertuples(index=False):
        gap = (rec.fy_end - known.loc[known["ticker"] == rec.ticker, "fy_end"]).dt.days
        prior = known.loc[(known["ticker"] == rec.ticker) & gap.between(330, 400)]
        if prior.empty:
            continue
        rows.append({"ticker": rec.ticker, "fy_end": rec.fy_end,
                     "eps": rec.eps_adj, "eps_prior": prior["eps_adj"].iloc[-1]})
    return pd.DataFrame(rows, columns=["ticker", "fy_end", "eps", "eps_prior"])


def select_basket_b(snapshot: pd.DataFrame, prices: pd.Series, exclude: set[str],
                    growth_quantile: float, pe_quantile: float,
                    min_prior_yield: float = 0.01) -> pd.DataFrame:
    """Top third by EPS growth and bottom third by P/E, among eligible firms.

    Firms whose prior-year earnings were close to zero (an earnings yield
    below min_prior_yield) are excluded, since growth from a near-zero base
    reflects a recovery and says little about sustained growth.
    """
    df = snapshot[~snapshot["ticker"].isin(exclude)].copy()
    df = df[(df["eps"] > 0) & (df["eps_prior"] > 0)]
    df["price"] = df["ticker"].map(prices)
    df = df.dropna(subset=["price"])
    df = df[df["eps_prior"] / df["price"] >= min_prior_yield]
    df["eps_growth"] = df["eps"] / df["eps_prior"] - 1
    df["pe"] = df["price"] / df["eps"]
    if df.empty:
        return df
    high_growth = df["eps_growth"] >= df["eps_growth"].quantile(growth_quantile)
    low_pe = df["pe"] <= df["pe"].quantile(pe_quantile)
    return df[high_growth & low_pe].sort_values("ticker")


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def build_baskets(cfg: dict) -> pd.DataFrame:
    from src.data import fetch_prices

    processed = Path(cfg["paths"]["processed"])
    # Firms with several share classes (for example FOX and FOXA) appear once,
    # so that no company is counted twice.
    universe = pd.read_csv(processed / "universe.csv").drop_duplicates("cik")
    mentions = pd.read_csv(processed / "ai_mentions.csv", parse_dates=["filed"])
    eps = pd.read_csv(processed / "eps_annual.csv", parse_dates=["fy_end", "filed"])

    tickers = sorted(universe["ticker"])
    prices = fetch_prices(tickers, cfg["sample"]["start"], cfg["sample"]["end"],
                          cfg["paths"]["raw"])
    eps = split_adjust_eps(eps, prices["splits"])

    a_cfg, b_cfg = cfg["basket_a"], cfg["basket_b"]
    rows = []
    for date in rebalance_dates(prices["close"].index, cfg["sample"]["start"],
                                cfg["rebalance_month"]):
        basket_a = select_basket_a(mentions[mentions["ticker"].isin(tickers)], date,
                                   a_cfg["size"], a_cfg["min_size"], a_cfg["min_mentions"])
        for rec in basket_a.itertuples(index=False):
            rows.append({"rebalance": date.date(), "basket": "A", "ticker": rec.ticker,
                         "mentions": rec.mentions, "intensity": rec.intensity})

        close_on_date = prices["close"].loc[:date].iloc[-1]
        snapshot = earnings_snapshot(eps[eps["ticker"].isin(tickers)], date)
        basket_b = select_basket_b(snapshot, close_on_date, set(basket_a["ticker"]),
                                   b_cfg["eps_growth_quantile"], b_cfg["pe_quantile"],
                                   b_cfg["min_prior_earnings_yield"])
        for rec in basket_b.itertuples(index=False):
            rows.append({"rebalance": date.date(), "basket": "B", "ticker": rec.ticker,
                         "eps_growth": rec.eps_growth, "pe": rec.pe})

    return pd.DataFrame(rows, columns=["rebalance", "basket", "ticker", "mentions",
                                       "intensity", "eps_growth", "pe"])


if __name__ == "__main__":
    from src.data import load_config

    config = load_config()
    baskets = build_baskets(config)
    out = Path(config["paths"]["processed"]) / "baskets.csv"
    baskets.to_csv(out, index=False)
    print(baskets.groupby(["rebalance", "basket"]).size().unstack(fill_value=0).to_string())
