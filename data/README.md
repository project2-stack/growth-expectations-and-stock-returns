# Data

This folder is filled by the code and is not tracked by Git, apart from this file and the placeholder `.gitkeep` files. The data belongs to its providers, and anyone can recreate it by running the pipeline described in the main README.

## raw/

Downloads, cached so that every later run uses the same data.

| File | Created by | Contents |
|---|---|---|
| `fred_*.csv` | `src.data` | Treasury bill rate, consumer sentiment, and VIX from FRED |
| `prices_adj_close.csv` | `src.data`, `src.baskets` | Daily prices adjusted for splits and dividends |
| `prices_close.csv` | `src.data`, `src.baskets` | Daily prices adjusted for splits only |
| `prices_splits.csv` | `src.data`, `src.baskets` | Stock split ratios |
| `sp500_constituents.csv` | `src.edgar` | Current S&P 500 members |
| `edgar/` | `src.edgar` | SEC responses and the running count of AI mentions |

## processed/

Cleaned, monthly, or derived data.

| File | Created by | Contents |
|---|---|---|
| `benchmark_returns_monthly.csv` | `src.data` | Monthly S&P 500 (SPY) returns |
| `risk_free_monthly.csv` | `src.data` | Monthly Treasury bill return |
| `sentiment_inputs_monthly.csv` | `src.data` | Monthly consumer sentiment and VIX |
| `universe.csv` | `src.edgar` | Tickers and SEC identifiers |
| `ai_mentions.csv` | `src.edgar` | AI mentions and word counts for each 10-K |
| `eps_annual.csv` | `src.edgar` | Annual EPS as first reported |
| `shares_outstanding.csv` | `src.edgar` | Shares outstanding by filing |
| `sentiment_index_monthly.csv` | `src.sentiment` | Sentiment index and regime labels |
| `baskets.csv` | `src.baskets` | Basket members at each rebalance |
| `backtest_returns_monthly.csv` | `src.backtest` | Monthly returns of both baskets and the S&P 500 |
| `growth_gaps.csv` | `src.hypotheses` | Implied and realised growth for each basket member |
