"""Monthly returns of Basket A and Basket B.

Each basket is formed with equal weights at the April rebalance and then
held without trading for twelve months, so the weights drift with prices
during the year. Returns run from May to the following April.

If a stock has no return in a month (for example, after it stops trading),
its weight is spread across the remaining members for that month. In a year
in which a basket is empty, its return is missing; it is not set to zero.

Transaction costs are charged at each rebalance on the turnover needed to
move from the drifted weights to the new equal weights. The first formation
counts as a turnover of 100%.

Run from the repository root, after src/baskets.py:
    python -m src.backtest
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def holding_months(month_ends: pd.DatetimeIndex, rebalance: pd.Timestamp,
                   next_rebalance: pd.Timestamp | None) -> pd.DatetimeIndex:
    """Months after the rebalance month, up to and including the next one."""
    periods = month_ends.to_period("M")
    after = periods > rebalance.to_period("M")
    if next_rebalance is None:
        return month_ends[after]
    return month_ends[after & (periods <= next_rebalance.to_period("M"))]


def hold_basket(returns: pd.DataFrame, members: list[str],
                months: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Buy-and-hold returns of an equal-weighted basket over the given months.

    Returns the monthly basket returns and the drifted weights at the end.
    """
    weights = pd.Series(1.0 / len(members), index=members)
    out = pd.Series(np.nan, index=months)
    for month in months:
        r = returns.loc[month, members]
        live = r.notna()
        if not live.any():
            continue
        w = weights[live] / weights[live].sum()
        out[month] = float((w * r[live]).sum())
        grown = w * (1 + r[live])
        weights = pd.Series(0.0, index=members)
        weights[live] = grown / grown.sum()
    return out, weights


def turnover(old: pd.Series | None, new_members: list[str]) -> float:
    """Sum of absolute weight changes from drifted weights to equal weights."""
    target = pd.Series(1.0 / len(new_members), index=new_members)
    if old is None or old.sum() == 0:
        return 1.0
    names = old.index.union(target.index)
    return float((target.reindex(names, fill_value=0)
                  - old.reindex(names, fill_value=0)).abs().sum())


def basket_returns(baskets: pd.DataFrame, returns: pd.DataFrame, label: str,
                   cost_bps: float) -> pd.DataFrame:
    """Net monthly returns and turnover of one basket over the whole sample."""
    rebalances = sorted(pd.to_datetime(baskets["rebalance"]).unique())
    rows, previous = [], None
    for i, date in enumerate(rebalances):
        nxt = rebalances[i + 1] if i + 1 < len(rebalances) else None
        months = holding_months(returns.index, date, nxt)
        members = sorted(baskets.loc[(pd.to_datetime(baskets["rebalance"]) == date)
                                     & (baskets["basket"] == label), "ticker"])
        members = [m for m in members if m in returns.columns]
        if not members:
            rows.append(pd.DataFrame({label: np.nan, f"{label}_turnover": 0.0},
                                     index=months))
            previous = None
            continue
        gross, previous_end = hold_basket(returns, members, months)
        trade = turnover(previous, members)
        net = gross.copy()
        if len(net):
            net.iloc[0] -= trade * cost_bps / 10_000
        turnover_col = pd.Series(0.0, index=months)
        if len(months):
            turnover_col.iloc[0] = trade
        rows.append(pd.DataFrame({label: net, f"{label}_turnover": turnover_col}))
        previous = previous_end
    return pd.concat(rows)


def run_backtest(baskets: pd.DataFrame, returns: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    return pd.concat([basket_returns(baskets, returns, "A", cost_bps),
                      basket_returns(baskets, returns, "B", cost_bps)], axis=1)


if __name__ == "__main__":
    from src.data import fetch_prices, load_config, monthly_returns
    from src.metrics import performance_table

    cfg = load_config()
    processed = Path(cfg["paths"]["processed"])
    baskets = pd.read_csv(processed / "baskets.csv", parse_dates=["rebalance"])
    tickers = sorted(baskets["ticker"].unique())
    prices = fetch_prices(tickers, cfg["sample"]["start"], cfg["sample"]["end"],
                          cfg["paths"]["raw"])
    stock_returns = monthly_returns(prices["adj_close"])

    results = run_backtest(baskets, stock_returns, cfg["costs"]["transaction_bps"])

    benchmark = pd.read_csv(processed / "benchmark_returns_monthly.csv",
                            index_col=0, parse_dates=True).iloc[:, 0].rename("S&P 500")
    risk_free = pd.read_csv(processed / "risk_free_monthly.csv",
                            index_col=0, parse_dates=True)["risk_free"]
    results = results.join(benchmark, how="left")
    results.to_csv(processed / "backtest_returns_monthly.csv")

    table = performance_table(results[["A", "B", "S&P 500"]], risk_free, results["S&P 500"])
    print(table.round(3).to_string())
