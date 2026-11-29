"""Figures for the README, saved as PNG files in reports/figures/.

Colours: Basket A and Basket B take the first two slots of a colour-blind
safe categorical palette; the S&P 500 is a neutral grey reference line.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter  # noqa: E402

COLOURS = {"A": "#257de0", "B": "#f47230", "S&P 500": "#8c8c8c"}
LABELS = {"A": "Basket A (AI)", "B": "Basket B (high EPS growth, low P/E)",
          "S&P 500": "S&P 500"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def cumulative_returns(returns: pd.DataFrame, path: Path) -> None:
    """Growth of $1 from the first month in which Basket A is held."""
    start = returns["A"].first_valid_index()
    data = returns.loc[start:, ["A", "B", "S&P 500"]].fillna(0)
    wealth = (1 + data).cumprod()
    # Start every line at $1 at the end of the month before the first return.
    origin = pd.DataFrame(1.0, index=[start - pd.offsets.MonthEnd(1)], columns=wealth.columns)
    wealth = pd.concat([origin, wealth])

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for name in wealth.columns:
        ax.plot(wealth.index, wealth[name], color=COLOURS[name], linewidth=2,
                label=LABELS[name])
        ax.annotate(f"{wealth[name].iloc[-1]:.2f}", (wealth.index[-1], wealth[name].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(0.5, 1.0, 2.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.2f}".rstrip("0").rstrip(".")))
    ax.yaxis.set_minor_formatter(NullFormatter())
    _style(ax, f"Growth of $1 invested at the end of {wealth.index[0]:%B %Y}", "Value (log scale)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def implied_vs_realised(gaps: pd.DataFrame, path: Path) -> None:
    """Each point is one firm in one rebalance year. Points below the line grew
    more slowly than their valuation implied."""
    data = gaps.dropna(subset=["implied", "realised"])
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=150)
    for basket in ("A", "B"):
        sub = data[data["basket"] == basket]
        ax.scatter(sub["implied"], sub["realised"], s=28, alpha=0.75,
                   color=COLOURS[basket], edgecolor="white", linewidth=0.8,
                   label=LABELS[basket])
    if not data.empty:
        lo = min(data["implied"].min(), data["realised"].min())
        hi = max(data["implied"].max(), data["realised"].max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle="--",
                label="Realised = implied")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _style(ax, "Implied versus realised earnings growth", "Realised annual EPS growth")
    ax.set_xlabel("Implied long-run growth from P/E", color=MUTED)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sentiment_index(sentiment: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.5), dpi=150)
    ax.plot(sentiment.index, sentiment, color=COLOURS["A"], linewidth=1.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    _style(ax, "Investor sentiment index (above zero = optimism)", "Standardised units")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(returns: pd.DataFrame, gaps: pd.DataFrame, sentiment: pd.Series,
                 out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cumulative_returns(returns, out / "cumulative_returns.png")
    implied_vs_realised(gaps, out / "implied_vs_realised_growth.png")
    sentiment_index(sentiment, out / "sentiment_index.png")
