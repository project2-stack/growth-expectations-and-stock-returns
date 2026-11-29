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
import time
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


PRICE_FIELDS = {"adj_close": "Adj Close", "close": "Close", "splits": "Stock Splits"}
BATCH_SIZE = 50
MAX_MISSING_SHARE = 0.10  # stop if more than 10% of tickers return nothing


def _field(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """One field from a yfinance download, as a DataFrame with ticker columns."""
    if isinstance(raw.columns, pd.MultiIndex):
        return raw[field].reindex(columns=tickers)
    return raw[[field]].set_axis(tickers, axis=1)


def fetch_prices(tickers: list[str], start: str, end: str | None,
                 raw_dir: str | Path, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Daily price data, one column per ticker, cached to CSV.

    Three tables are returned:
        adj_close  adjusted for splits and dividends, used for returns
        close      adjusted for splits only, used for price-to-earnings ratios
        splits     split ratios on split dates (0 on other days), used to put
                   reported earnings per share on the same basis as prices

    The cache is extended when new tickers are requested, so that adding
    firms later does not download existing ones again.
    """
    raw_dir = Path(raw_dir)
    caches = {name: raw_dir / f"prices_{name}.csv" for name in PRICE_FIELDS}
    tables = {name: pd.DataFrame() for name in PRICE_FIELDS}
    if not refresh and all(path.exists() for path in caches.values()):
        tables = {name: pd.read_csv(path, index_col=0, parse_dates=True)
                  for name, path in caches.items()}

    missing = [t for t in tickers if t not in tables["adj_close"].columns]
    if missing:
        import yfinance as yf

        raw_dir.mkdir(parents=True, exist_ok=True)
        # Download in small batches and retry empty batches: Yahoo Finance
        # sometimes limits requests from shared servers such as GitHub's, and
        # yfinance then returns empty data without raising an error.
        for i in range(0, len(missing), BATCH_SIZE):
            batch = missing[i:i + BATCH_SIZE]
            for attempt in range(1, 5):
                raw = yf.download(batch, start=start, end=end, auto_adjust=False,
                                  actions=True, progress=False, threads=False)
                if not raw.empty and _field(raw, "Adj Close", batch).notna().any().any():
                    break
                print(f"  batch {i // BATCH_SIZE + 1}: empty response, retrying "
                      f"(attempt {attempt})")
                time.sleep(15 * attempt)
            for name, field in PRICE_FIELDS.items():
                new = (_field(raw, field, batch) if not raw.empty
                       else pd.DataFrame(columns=batch, dtype=float))
                tables[name] = pd.concat([tables[name], new], axis=1).sort_index()
            print(f"  prices downloaded for {min(i + BATCH_SIZE, len(missing))}"
                  f"/{len(missing)} tickers")
        for name in PRICE_FIELDS:
            tables[name].to_csv(caches[name])

        empty = [t for t in missing if tables["adj_close"][t].isna().all()]
        if empty:
            print(f"  no prices for {len(empty)} tickers: {', '.join(empty)}")
        if len(empty) > MAX_MISSING_SHARE * len(missing) or len(empty) == len(missing):
            # Remove the failed tickers from the cache so a later run retries them.
            for name in PRICE_FIELDS:
                tables[name].drop(columns=empty).to_csv(caches[name])
            raise RuntimeError(
                f"No prices for {len(empty)} of {len(missing)} tickers. Yahoo Finance "
                "may be limiting requests. Wait a few minutes and run again.")

    tables["splits"] = tables["splits"].fillna(0)
    return {name: table.reindex(columns=tickers) for name, table in tables.items()}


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

    Prices for the individual stocks are downloaded by src/baskets.py, which
    calls fetch_prices with the tickers in the universe.
    """
    raw_dir = cfg["paths"]["raw"]
    start = cfg["sample"]["start"]
    end = cfg["sample"]["end"]

    benchmark = monthly_returns(
        fetch_prices([cfg["benchmark"]], start, end, raw_dir, refresh)["adj_close"])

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
