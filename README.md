# Do Investors Overpay for Growth? AI Stocks versus Value Stocks

This repository contains a mock equity portfolio that tests a single theory: investors extrapolate past growth too far into the future. The model is deliberately simple, with one selection rule per basket, one benchmark, and a small set of hypotheses, so that every result can be traced to the theory it is designed to test.

## Theory

A price-to-earnings ratio reflects the growth that the market expects from a firm. A high ratio implies high expected growth, and a low ratio implies low expected growth. Lakonishok, Shleifer, and Vishny (1994) argue that investors extrapolate past growth too far, so that stocks with high expected growth are overpriced and stocks with low expected growth are underpriced. Baker and Wurgler (2007) add that sentiment has the largest effect on firms that are difficult to value, because their prices depend mainly on expectations about the distant future.

Artificial intelligence companies are a clear case of high expected growth and difficult valuation. Mature firms with strong current earnings and low valuations are the opposite case. Slow earnings growth in the second group does not by itself imply low returns, because the price already reflects the slower growth that the market expects.

## Construction

- **Basket A, artificial intelligence companies:** each year, the firms whose annual reports (Form 10-K) mention "artificial intelligence" most intensively, measured as mentions per 10,000 words, among firms with at least three mentions. Intensity is used in place of a raw count, since a raw count favours long filings, such as those of large financial firms that discuss artificial intelligence among their risk factors. The selection uses only filings available at the time of each rebalance, which avoids selecting firms with hindsight.
- **Basket B, high earnings growth and low valuation:** firms in the top third by earnings-per-share growth and the bottom third by price-to-earnings ratio, excluding members of Basket A and firms with negative earnings. Firms whose prior-year earnings were below 1% of the share price are excluded, since growth from a near-zero base reflects a recovery more than sustained growth. Firms with several share classes are counted once.
- **Weighting:** equal weights at each rebalance. The baskets are then held without trading for twelve months, so weights drift with prices during the year. Transaction costs are charged on the turnover at each rebalance.
- **Rebalancing:** annual, on the last trading day of April. Most firms with December year ends file their 10-K by the end of March, so a full set of annual reports is public by the rebalance date. Only filings dated on or before the rebalance date are used.
- **Minimum size:** Basket A holds up to 20 firms and is left empty in any year in which fewer than five firms mention artificial intelligence. This condition is likely to bind in the early years of the sample, which is itself informative about when the theme entered annual reports.
- **Stock splits:** reported earnings per share are divided by all later stock splits, so that earnings and historical prices are on the same share basis when price-to-earnings ratios are calculated.
- **Benchmark:** S&P 500.

## Hypotheses

- **H1:** the realised earnings growth of Basket A falls short of the growth implied by its price-to-earnings ratio. Implied growth is the annual growth in earnings per share needed for the firm's price-to-earnings ratio to return to the market median within three years, given that the price is expected to rise at the required return r: 1 + g = (1 + r)(P/E ÷ market P/E)^(1/3). The required return r is the three-month Treasury bill rate plus an equity risk premium of 5%. Realised growth is the annual growth rate of first-reported earnings per share over the same three years, and the gap between the two is measured in log points, so that a few firms growing from a very small base do not dominate the average.
- **H2:** Basket B earns a higher risk-adjusted return than Basket A over the full sample.
- **H3:** the gap between implied and realised growth in Basket A is widest after periods of high investor sentiment.

## Sentiment index

The index is the average of the standardised University of Michigan Consumer Sentiment Index and the standardised, inverted VIX, both from FRED. A high value indicates optimism, and a low value indicates pessimism.

Each series is standardised with an expanding window, so the value of the index in any month uses only data available in that month. Both series begin in 1990, which provides a long history before the sample period. For hypothesis H3, each month is labelled as low, middle, or high sentiment by full-sample terciles, and returns in each month are compared with the sentiment label of the month before.

## Common design

- **Sample period:** January 2010 to the most recent available year.
- **Transaction costs:** 10 basis points per unit of turnover.
- **Metrics:** annual return, volatility, Sharpe ratio, maximum drawdown, and the beta and alpha of each basket against the S&P 500. Each basket is measured over the months in which it was held, and the number of months is reported with the results.

## Repository structure

```
growth-expectations-and-stock-returns/
├── config.yaml          all parameters in one place
├── requirements.txt
├── data/
│   ├── raw/             downloaded data (not tracked)
│   └── processed/       cleaned data (not tracked)
├── src/
│   ├── data.py          price downloads
│   ├── edgar.py         filings, keyword counts, and earnings from SEC EDGAR
│   ├── sentiment.py     sentiment index
│   ├── baskets.py       construction of Baskets A and B
│   ├── backtest.py      portfolio returns
│   ├── metrics.py       performance metrics
│   ├── hypotheses.py    tests of H1 to H3 and the results report
│   └── figures.py       charts
├── tests/               offline tests of the parsing functions
├── notebooks/           analysis and figures
├── reports/results.md   results tables, generated by the code
└── reports/figures/     charts, generated by the code
```

## Data sources

- **Equity prices:** Yahoo Finance, through the `yfinance` package.
- **Filings and earnings per share:** SEC EDGAR filing archives and XBRL company facts. Earnings per share are taken as first reported, before any later restatement.
- **Universe:** current members of the S&P 500, from the Wikipedia list of constituents.
- **Sentiment inputs:** Federal Reserve Economic Data (FRED).

## Known limitations

- Keyword counts measure how often firms discuss artificial intelligence, which is an imperfect proxy for how much of their business depends on it. The abbreviation "AI" is excluded from the count, since it has other meanings in financial filings.
- Implied growth assumes that each firm's price-to-earnings ratio returns to the market median within three years. A firm whose higher valuation is justified for longer than three years will appear to fall short of its implied growth. Dividends are ignored, which slightly overstates implied growth for firms that pay them.
- Firms with negative earnings at the start or end of the three-year window are excluded from H1 and H3, since a growth rate between a loss and a profit is not defined.
- Basket A exists only in the later part of the sample, so the firm-level tests rest on a small number of years, and their clustered standard errors are imprecise. The number of years is reported with each test.
- The universe consists of current S&P 500 members, so firms that left the index during the sample are missing. This survivorship bias is likely to raise the returns of both baskets.
- The universe is limited to firms with machine-readable filings on EDGAR.

## Reproducing the results

### On GitHub, without a local installation

The workflow in `.github/workflows/run-pipeline.yml` runs the full pipeline on GitHub's servers and commits the results to this repository.

1. Add a repository secret named `SEC_USER_AGENT` (Settings, then Secrets and variables, then Actions) with a name and email address, which the SEC requires. The secret keeps the email address out of the public code.
2. Open the Actions tab, select **Run pipeline**, and choose **Run workflow**.

The first run takes several hours, mainly to read the 10-K filings. Downloads are cached, so if the SEC step reaches its time limit, running the workflow again continues from the point at which it stopped.

### On a local machine

Set the `SEC_USER_AGENT` environment variable, or `sec.user_agent` in `config.yaml`, to a name and email address, and run the steps in order from the repository root:

```
pip install -r requirements.txt
python -m src.data          # benchmark, Treasury bill, and sentiment inputs
python -m src.edgar         # 10-K mentions, EPS, and shares (two to three hours on the first run)
python -m src.sentiment     # sentiment index
python -m src.baskets       # annual basket membership
python -m src.backtest      # monthly returns and performance table
python -m src.hypotheses    # tests of H1 to H3, reports/results.md, and figures
python -m pytest            # offline tests
```

Downloads are cached in `data/raw/`, so later runs use the same data.

## Results

The full tables are in [reports/results.md](reports/results.md).

![Growth of $1](reports/figures/cumulative_returns.png)

![Implied versus realised growth](reports/figures/implied_vs_realised_growth.png)

![Sentiment index](reports/figures/sentiment_index.png)

### Interpretation

_To be written once the results are final._

## References

- Baker, M., and Wurgler, J. (2007). Investor sentiment in the stock market. *Journal of Economic Perspectives*, 21(2), 129–151.
- Gordon, M. J. (1959). Dividends, earnings, and stock prices. *Review of Economics and Statistics*, 41(2), 99–105.
- Lakonishok, J., Shleifer, A., and Vishny, R. W. (1994). Contrarian investment, extrapolation, and risk. *Journal of Finance*, 49(5), 1541–1578.
