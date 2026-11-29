"""Formal tests of the three hypotheses.

H1  The realised earnings growth of Basket A falls short of the growth
    implied by its price-to-earnings ratio.
H2  Basket B earns a higher risk-adjusted return than Basket A.
H3  The gap between implied and realised growth in Basket A is widest after
    periods of high investor sentiment.

Implied growth
    The question is how fast earnings must grow over the next h years (three)
    for a firm's price-to-earnings ratio to return to the market median,
    given that investors expect the price to rise at the required return r.
    If P grows to P(1 + r)^h and the P/E then equals the market median M:
        E_h = P (1 + r)^h / M
        1 + g = (1 + r) x (P/E / M)^(1/h)
    r is the three-month Treasury bill rate at the rebalance plus a fixed
    equity risk premium, and M is the median P/E of the universe at the same
    date. With a required return of 8%, a firm priced at twice the market
    multiple must grow its earnings by about 36% a year for three years to
    justify its price. Dividends are ignored, which slightly overstates implied growth
    for firms that pay them.

    Realised growth is the annual growth rate of first-reported,
    split-adjusted earnings per share over the same three years. Firms with
    negative earnings at either end are left out, because a growth rate
    between a loss and a profit is not defined.

    The gap is measured in log points, log(1 + realised) - log(1 + implied),
    so that a few firms growing from a very small base do not dominate the
    average.

Inference
    Firm-level tests (H1, H3) cluster standard errors by rebalance year,
    since firms in the same year share the same market conditions. With few
    years in the sample, these standard errors are imprecise, and the number
    of years is reported with every result. Return tests (H2) use
    Newey-West standard errors with 12 lags.

Run from the repository root, after src/backtest.py:
    python -m src.hypotheses
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.baskets import earnings_snapshot, split_adjust_eps
from src.metrics import sharpe_ratio

HAC_LAGS = 12


# --------------------------------------------------------------------------
# Implied and realised growth
# --------------------------------------------------------------------------

def implied_growth(pe: float, market_pe: float, required_return: float,
                   horizon: int) -> float:
    """Annual EPS growth needed for the P/E to return to the market median in `horizon` years."""
    return (1 + required_return) * (pe / market_pe) ** (1 / horizon) - 1


def market_pe(snapshot: pd.DataFrame, prices: pd.Series) -> float:
    """Median P/E across firms with positive earnings."""
    eps = snapshot.set_index("ticker")["eps"]
    eps = eps[eps > 0]
    pe = prices.reindex(eps.index) / eps
    return float(pe.dropna().median())


def realised_growth(eps: pd.DataFrame, ticker: str, base_fy_end: pd.Timestamp,
                    base_eps: float, horizon: int) -> float:
    """Annual EPS growth from the base fiscal year to the year `horizon` years later."""
    target = base_fy_end + pd.DateOffset(years=horizon)
    later = eps[(eps["ticker"] == ticker)
                & ((eps["fy_end"] - target).abs() <= pd.Timedelta(days=40))]
    if later.empty or base_eps <= 0:
        return np.nan
    end_eps = later.sort_values("filed")["eps_adj"].iloc[0]
    if end_eps <= 0:
        return np.nan
    return float((end_eps / base_eps) ** (1 / horizon) - 1)


def growth_gaps(baskets: pd.DataFrame, eps: pd.DataFrame, close: pd.DataFrame,
                risk_free_annual: pd.Series, equity_premium: float,
                horizon: int) -> pd.DataFrame:
    """Implied growth, realised growth, and their gap for every basket member.

    `eps` and `close` should cover the whole universe, since the market
    median P/E is calculated from all firms.
    """
    rows = []
    for date, members in baskets.groupby("rebalance"):
        date = pd.Timestamp(date)
        full_snapshot = earnings_snapshot(eps, date)
        price = close.loc[:date].iloc[-1]
        median_pe = market_pe(full_snapshot, price)
        snapshot = full_snapshot.set_index("ticker")
        rf = risk_free_annual[risk_free_annual.index.to_period("M")
                              == date.to_period("M")]
        if rf.empty:
            continue
        required = float(rf.iloc[0]) + equity_premium
        for rec in members.itertuples(index=False):
            if rec.ticker not in snapshot.index or pd.isna(price.get(rec.ticker)):
                continue
            base = snapshot.loc[rec.ticker]
            if base["eps"] <= 0:
                continue
            pe = price[rec.ticker] / base["eps"]
            rows.append({
                "rebalance": date, "basket": rec.basket, "ticker": rec.ticker, "pe": pe,
                "market_pe": median_pe,
                "implied": implied_growth(pe, median_pe, required, horizon),
                "realised": realised_growth(eps, rec.ticker, base["fy_end"],
                                            base["eps"], horizon),
            })
    gaps = pd.DataFrame(rows)
    if not gaps.empty:
        gaps["gap"] = np.log1p(gaps["realised"]) - np.log1p(gaps["implied"])
    return gaps


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def clustered_mean(values: pd.Series, groups: pd.Series) -> dict:
    """Mean with standard errors clustered by group."""
    data = pd.DataFrame({"y": values, "g": groups}).dropna()
    fit = sm.OLS(data["y"], np.ones(len(data))).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(data["g"])[0]})
    return {"mean": float(fit.params.iloc[0]), "median": float(data["y"].median()),
            "t": float(fit.tvalues.iloc[0]), "firms": len(data),
            "years": data["g"].nunique()}


def run_h1(gaps: pd.DataFrame) -> pd.DataFrame:
    """Mean gap in log points (realised minus implied growth) by basket.

    H1 predicts a negative mean for A.
    """
    rows = {}
    for basket in ("A", "B"):
        sub = gaps[gaps["basket"] == basket]
        if sub["gap"].notna().sum() < 2:
            continue
        res = clustered_mean(sub["gap"], sub["rebalance"].dt.year)
        res["p_one_sided"] = float(stats.norm.cdf(res["t"]))  # alternative: mean < 0
        rows[f"Basket {basket}"] = res
    return pd.DataFrame(rows).T


def run_h2(returns: pd.DataFrame, risk_free: pd.Series, market: pd.Series) -> pd.DataFrame:
    """Return of B minus A over the months in which both baskets are held.

    H2 predicts a positive mean difference and a positive CAPM alpha.
    """
    common = returns[["A", "B"]].dropna()
    diff = common["B"] - common["A"]
    rf = risk_free.reindex(common.index)
    mkt = (market.reindex(common.index) - rf).rename("market")

    mean_fit = sm.OLS(diff, np.ones(len(diff))).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    capm_fit = sm.OLS(diff, sm.add_constant(mkt)).fit(
        cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    return pd.DataFrame({
        "months": [len(diff), len(diff)],
        "estimate_annual": [float(mean_fit.params.iloc[0]) * 12,
                            float(capm_fit.params["const"]) * 12],
        "t": [float(mean_fit.tvalues.iloc[0]), float(capm_fit.tvalues["const"])],
        "sharpe_A": [sharpe_ratio(common["A"], risk_free)] * 2,
        "sharpe_B": [sharpe_ratio(common["B"], risk_free)] * 2,
    }, index=["Mean return, B minus A", "CAPM alpha, B minus A"])


def run_h3(gaps: pd.DataFrame, sentiment: pd.Series) -> pd.DataFrame:
    """Regression of the Basket A growth gap on sentiment at the rebalance.

    H3 predicts a negative coefficient: after optimistic periods, realised
    growth falls further short of implied growth.
    """
    sub = gaps[gaps["basket"] == "A"].dropna(subset=["gap"]).copy()
    month = sentiment.copy()
    month.index = month.index.to_period("M")
    sub["sentiment"] = sub["rebalance"].dt.to_period("M").map(month)
    sub = sub.dropna(subset=["sentiment"])
    if sub["rebalance"].nunique() < 2:
        return pd.DataFrame()
    fit = sm.OLS(sub["gap"], sm.add_constant(sub["sentiment"])).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(sub["rebalance"])[0]})
    return pd.DataFrame({
        "coefficient": [float(fit.params["sentiment"])],
        "t": [float(fit.tvalues["sentiment"])],
        "p_one_sided": [float(stats.norm.cdf(fit.tvalues["sentiment"]))],
        "firms": [len(sub)], "years": [sub["rebalance"].nunique()],
    }, index=["Gap on sentiment, Basket A"])


def returns_by_regime(returns: pd.DataFrame, prior_regime: pd.Series) -> pd.DataFrame:
    """Average monthly return of each series after low, mid, and high sentiment months."""
    data = returns.join(prior_regime, how="inner").dropna(subset=["prior_regime"])
    table = data.groupby("prior_regime")[list(returns.columns)].mean()
    return table.reindex(["low", "mid", "high"])


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """A small Markdown table writer, so no extra package is needed."""
    if df.empty:
        return "_Not enough data for this test._\n"
    header = "| | " + " | ".join(map(str, df.columns)) + " |"
    rule = "|---" * (len(df.columns) + 1) + "|"
    lines = [header, rule]
    counts = {"months", "firms", "years"}
    for idx, row in df.iterrows():
        cells = []
        for col, v in row.items():
            if col in counts and pd.notna(v):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    from src.data import fetch_prices
    from src.sentiment import lagged_regimes

    processed = Path(cfg["paths"]["processed"])
    baskets = pd.read_csv(processed / "baskets.csv", parse_dates=["rebalance"])
    eps = pd.read_csv(processed / "eps_annual.csv", parse_dates=["fy_end", "filed"])
    results = pd.read_csv(processed / "backtest_returns_monthly.csv",
                          index_col=0, parse_dates=True)
    risk_free = pd.read_csv(processed / "risk_free_monthly.csv",
                            index_col=0, parse_dates=True)["risk_free"]
    sentiment = pd.read_csv(processed / "sentiment_index_monthly.csv",
                            index_col=0, parse_dates=True)["sentiment"]

    universe = pd.read_csv(processed / "universe.csv").drop_duplicates("cik")
    tickers = sorted(set(universe["ticker"]) | set(baskets["ticker"]))
    prices = fetch_prices(tickers, cfg["sample"]["start"], cfg["sample"]["end"],
                          cfg["paths"]["raw"])
    eps = split_adjust_eps(eps[eps["ticker"].isin(tickers)], prices["splits"])

    s_cfg = cfg["sentiment"]
    gaps = growth_gaps(baskets, eps, prices["close"], risk_free * 12,
                       cfg["equity_risk_premium"], cfg["implied_growth_horizon_years"])
    return {
        "gaps": gaps,
        "h1": run_h1(gaps),
        "h2": run_h2(results, risk_free, results["S&P 500"]),
        "h3": run_h3(gaps, sentiment),
        "by_regime": returns_by_regime(
            results[["A", "B", "S&P 500"]],
            lagged_regimes(sentiment, s_cfg["low_tercile"], s_cfg["high_tercile"])),
    }


def write_report(out: dict[str, pd.DataFrame], performance: pd.DataFrame,
                 path: str | Path) -> None:
    text = [
        "# Results\n",
        "Generated by `python -m src.hypotheses`. Growth rates and returns are annual "
        "decimals unless stated otherwise.\n",
        "## Performance\n", to_markdown(performance),
        "## H1: realised minus implied growth\n",
        "Implied growth is the annual EPS growth needed for each firm's P/E to return to "
        "the market median within three years. The gap is in log points. A negative mean "
        "for Basket A supports H1. Basket B is shown for comparison.\n",
        to_markdown(out["h1"]),
        "## H2: Basket B minus Basket A\n",
        "Positive estimates support H2. Newey-West t-statistics with 12 lags.\n",
        to_markdown(out["h2"]),
        "## H3: growth gap and sentiment\n",
        "A negative coefficient supports H3.\n",
        to_markdown(out["h3"]),
        "## Average monthly return after low, mid, and high sentiment months\n",
        to_markdown(out["by_regime"], digits=4),
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(text))


if __name__ == "__main__":
    from src.data import load_config
    from src.figures import make_figures
    from src.metrics import performance_table

    cfg = load_config()
    out = run(cfg)
    processed = Path(cfg["paths"]["processed"])
    out["gaps"].to_csv(processed / "growth_gaps.csv", index=False)

    results = pd.read_csv(processed / "backtest_returns_monthly.csv",
                          index_col=0, parse_dates=True)
    risk_free = pd.read_csv(processed / "risk_free_monthly.csv",
                            index_col=0, parse_dates=True)["risk_free"]
    performance = performance_table(results[["A", "B", "S&P 500"]], risk_free,
                                    results["S&P 500"])
    write_report(out, performance, "reports/results.md")

    sentiment = pd.read_csv(processed / "sentiment_index_monthly.csv",
                            index_col=0, parse_dates=True)["sentiment"]
    make_figures(results, out["gaps"], sentiment, "reports/figures")
    print("Wrote reports/results.md and reports/figures/")
