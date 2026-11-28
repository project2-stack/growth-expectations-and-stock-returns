"""Download, cache, and clean the price and macro data for the equity portfolio.

Two sources are used here:
    - Yahoo Finance for stock and benchmark prices (adjusted for dividends
      and splits, so monthly changes are total returns)
    - FRED for the three-month Treasury bill rate and the sentiment inputs

Company filings and earnings come from SEC EDGAR and are handled separately
in src/edgar.py, since they determine which stocks enter each basket.

Raw downloads are cached in data/raw/ so that every later run uses the same
data. Month-end series are written to data/processed/.

Run from the repository root:
    python -m src.data
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests
import yaml

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------
# Raw downloads
# --------------------------------------------------------------------------

def fetch_fred(series_id: str, raw_dir: str | Path, refresh: bool = False) -> pd.Series:
    """One FRED series as a float Series indexed by date. No API key needed."""
    cache = Path(raw_dir) / f"fred_{series_id}.csv"
    if cache.exists() and not refresh:
        text = cache.read_text()
    else:
        resp = requests.get(FRED_URL.format(series_id), timeout=60)
        resp.raise_for_status()
        text = resp.text
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]  # FRED uses "DATE" or "observation_date"
    values = pd.to_numeric(df[series_id], errors="coerce")  # "." marks missing
    values.index = pd.to_datetime(df[date_col])
    return values.dropna().rename(series_id)


def fetch_prices(tickers: list[str], start: str, end: str | None,
                 raw_dir: str | Path, refresh: bool = False) -> pd.DataFrame:
    """Daily adjusted closes, one column per ticker.

    The cache is extended when new tickers are requested, so that adding
    firms to a basket in a later year does not download existing ones again.
    """
    cache = Path(raw_dir) / "prices_daily.csv"
    cached = pd.DataFrame()
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)

    missing = [t for t in tickers if t not in cached.columns]
    if missing:
        import yfinance as yf

        new = yf.download(missing, start=start, end=end, auto_adjust=True,
                          progress=False)["Close"]
        if isinstance(new, pd.Series):
            new = new.to_frame(missing[0])
        cached = pd.concat([cached, new], axis=1).sort_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(cache)

    return cached[tickers]


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

def monthly_returns(daily_prices: pd.DataFrame) -> pd.DataFrame:
    """Simple monthly total returns from month-end adjusted prices.

    A stock with no price in a month (before listing or after delisting)
    has a missing return for that month, never a zero return.
    """
    month_end = daily_prices.resample("ME").last()
    return month_end.pct_change(fill_method=None)


def monthly_risk_free(daily_rate: pd.Series) -> pd.Series:
    """Monthly risk-free return from the annualised T-bill rate (percent)."""
    return (daily_rate.resample("ME").last() / 100 / 12).rename("risk_free")


def monthly_sentiment_inputs(consumer: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """Month-end consumer sentiment and the monthly average of the VIX."""
    return pd.concat({
        "consumer_sentiment": consumer.resample("ME").last(),
        "vix": vix.resample("ME").mean(),
    }, axis=1)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def build_market_data(cfg: dict, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Benchmark returns, the risk-free rate, and the sentiment inputs.

    Stock prices for each basket are downloaded later, once src/edgar.py has
    selected the members, by calling fetch_prices with their tickers.
    """
    raw_dir = cfg["paths"]["raw"]
    start = cfg["sample"]["start"]
    end = cfg["sample"]["end"]

    benchmark = monthly_returns(
        fetch_prices([cfg["benchmark"]], start, end, raw_dir, refresh))

    risk_free = monthly_risk_free(fetch_fred(cfg["risk_free"], raw_dir, refresh))

    series = cfg["sentiment"]["fred_series"]
    sentiment_inputs = monthly_sentiment_inputs(
        fetch_fred(series["consumer_sentiment"], raw_dir, refresh),
        fetch_fred(series["vix"], raw_dir, refresh),
    )
    return {"benchmark_returns": benchmark, "risk_free": risk_free.to_frame(),
            "sentiment_inputs": sentiment_inputs}


def save_dataset(data: dict[str, pd.DataFrame], processed_dir: str | Path) -> None:
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in data.items():
        frame.to_csv(out / f"{name}_monthly.csv")


if __name__ == "__main__":
    config = load_config()
    dataset = build_market_data(config)
    save_dataset(dataset, config["paths"]["processed"])
    for name, frame in dataset.items():
        valid = frame.dropna(how="all")
        print(f"{name}: {valid.index.min():%Y-%m} to {valid.index.max():%Y-%m}, "
              f"{frame.shape[1]} columns")
