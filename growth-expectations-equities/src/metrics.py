"""Performance metrics for monthly return series.

Every metric is calculated over the months in which a series has a return,
so a basket that is empty in some years is measured only over the years in
which it was held. The number of months used is reported alongside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

MONTHS_PER_YEAR = 12


def annual_return(r: pd.Series) -> float:
    """Geometric average annual return."""
    r = r.dropna()
    return float((1 + r).prod() ** (MONTHS_PER_YEAR / len(r)) - 1)


def annual_volatility(r: pd.Series) -> float:
    return float(r.dropna().std() * np.sqrt(MONTHS_PER_YEAR))


def sharpe_ratio(r: pd.Series, risk_free: pd.Series) -> float:
    """Annualised mean excess return divided by annualised volatility of excess returns."""
    excess = (r - risk_free.reindex(r.index)).dropna()
    return float(excess.mean() / excess.std() * np.sqrt(MONTHS_PER_YEAR))


def max_drawdown(r: pd.Series) -> float:
    """Largest fall from a previous peak in cumulative value, as a negative number."""
    wealth = (1 + r.dropna()).cumprod()
    peak = wealth.cummax().clip(lower=1.0)  # the starting value of 1 counts as a peak
    return float((wealth / peak - 1).min())


def beta_alpha(r: pd.Series, benchmark: pd.Series, risk_free: pd.Series) -> tuple[float, float]:
    """CAPM beta and annualised alpha from a regression of excess returns."""
    rf = risk_free.reindex(r.index)
    data = pd.concat({"y": r - rf, "x": benchmark.reindex(r.index) - rf}, axis=1).dropna()
    fit = sm.OLS(data["y"], sm.add_constant(data["x"])).fit()
    return float(fit.params["x"]), float(fit.params["const"] * MONTHS_PER_YEAR)


def performance_table(returns: pd.DataFrame, risk_free: pd.Series,
                      benchmark: pd.Series) -> pd.DataFrame:
    rows = {}
    for name in returns.columns:
        r = returns[name].dropna()
        beta, alpha = beta_alpha(r, benchmark, risk_free)
        rows[name] = {
            "months": len(r),
            "first": r.index.min().strftime("%Y-%m"),
            "annual_return": annual_return(r),
            "volatility": annual_volatility(r),
            "sharpe": sharpe_ratio(r, risk_free),
            "max_drawdown": max_drawdown(r),
            "beta": beta,
            "alpha": alpha,
        }
    return pd.DataFrame(rows).T
