"""Point-in-time company data from SEC EDGAR (free, no API key).

This module provides the three inputs that decide basket membership:
    1. how often each firm's annual report (Form 10-K) mentions
       "artificial intelligence", with the filing date
    2. annual diluted earnings per share, as first reported
    3. shares outstanding, from the cover page of each filing

Every value carries the date on which it was filed, so the basket rules can
use only information that was public at each rebalance.

The SEC requires a User-Agent with a name and contact email, and allows at
most 10 requests per second. JSON responses are cached under data/raw/edgar/.
10-K documents are downloaded, counted, and discarded, and only the counts
are stored, so that the cache stays small. Counting can be stopped and
restarted at any point.

Run from the repository root:
    python -m src.edgar
"""
from __future__ import annotations

import html
import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

PLACEHOLDER_AGENT = "Your Name your.email@example.com"


def normalise_ticker(ticker: str) -> str:
    """Use the Yahoo Finance convention for share classes, e.g. BRK-B."""
    return ticker.strip().upper().replace(".", "-")


# --------------------------------------------------------------------------
# Text measures
# --------------------------------------------------------------------------

def document_text(raw: str) -> str:
    """Plain text from a filing: tags removed, entities decoded, spaces collapsed."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text)


def phrase_count(text: str, phrase: str) -> int:
    """Case-insensitive count of a phrase, allowing any spacing between words."""
    words = [re.escape(w) for w in phrase.split()]
    pattern = r"\b" + r"\s+".join(words) + r"\b"
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+", text))


# --------------------------------------------------------------------------
# EDGAR client
# --------------------------------------------------------------------------

class Edgar:
    def __init__(self, user_agent: str, raw_dir: str | Path,
                 requests_per_second: float = 8):
        if not user_agent or user_agent == PLACEHOLDER_AGENT or "example.com" in user_agent:
            raise ValueError(
                "Set the SEC_USER_AGENT environment variable, or sec.user_agent in "
                "config.yaml, to your name and email, for example "
                "'Jane Doe jane.doe@gmail.com'. The SEC requires it.")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent,
                                     "Accept-Encoding": "gzip, deflate"})
        self.pause = 1.0 / requests_per_second
        self.cache = Path(raw_dir) / "edgar"
        self.cache.mkdir(parents=True, exist_ok=True)

    def _download(self, url: str) -> str:
        for attempt in range(3):
            time.sleep(self.pause)
            resp = self.session.get(url, timeout=120)
            if resp.status_code == 429:  # rate limited: wait and retry
                time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.text
        resp.raise_for_status()
        return resp.text

    def _get_json(self, url: str, cache_name: str) -> dict:
        path = self.cache / cache_name
        if path.exists():
            return json.loads(path.read_text())
        text = self._download(url)
        path.write_text(text)
        return json.loads(text)

    # ----- identifiers ----------------------------------------------------

    def ticker_to_cik(self) -> dict[str, int]:
        data = self._get_json(TICKERS_URL, "company_tickers.json")
        return {normalise_ticker(v["ticker"]): int(v["cik_str"]) for v in data.values()}

    # ----- filings --------------------------------------------------------

    def ten_k_filings(self, cik: int, since: str) -> pd.DataFrame:
        """Original 10-K filings since a date, including older submission pages.

        The 'recent' block of the submissions file holds only the latest
        filings, so large firms with many filings need the extra pages listed
        under 'files' for earlier years.
        """
        sub = self._get_json(SUBMISSIONS_URL.format(cik=cik), f"sub_{cik}.json")
        pages = [pd.DataFrame(sub["filings"]["recent"])]
        for extra in sub["filings"].get("files", []):
            if extra.get("filingTo", "9999") < since:
                continue
            page = self._get_json(SUBMISSIONS_PAGE_URL.format(name=extra["name"]),
                                  extra["name"])
            pages.append(pd.DataFrame(page))
        filings = pd.concat(pages, ignore_index=True)

        filings = filings[filings["form"] == "10-K"].copy()
        filings["filed"] = pd.to_datetime(filings["filingDate"])
        filings = filings[filings["filed"] >= pd.Timestamp(since)]
        filings["period"] = pd.to_datetime(filings["reportDate"], errors="coerce")
        filings["url"] = [
            ARCHIVE_URL.format(cik=cik, acc=acc.replace("-", ""), doc=doc)
            for acc, doc in zip(filings["accessionNumber"], filings["primaryDocument"])
        ]
        filings["cik"] = cik
        return (filings.rename(columns={"accessionNumber": "accession"})
                [["cik", "accession", "filed", "period", "url"]]
                .drop_duplicates("accession").sort_values("filed")
                .reset_index(drop=True))

    def count_phrase_in_filing(self, url: str, phrase: str) -> tuple[int, int]:
        """Mentions of the phrase and total words in one 10-K document."""
        text = document_text(self._download(url))
        return phrase_count(text, phrase), word_count(text)

    # ----- financial data -------------------------------------------------

    def company_facts(self, cik: int) -> dict:
        return self._get_json(FACTS_URL.format(cik=cik), f"facts_{cik}.json")


# --------------------------------------------------------------------------
# Parsing company facts (pure functions, so they can be tested offline)
# --------------------------------------------------------------------------

def annual_eps(facts: dict) -> pd.DataFrame:
    """Annual diluted EPS (basic if diluted is missing), as first reported.

    A 10-K reports three years of EPS, and later filings may restate earlier
    years. Keeping the earliest filing for each fiscal year end gives the
    figure investors saw at the time.
    """
    columns = ["fy_end", "filed", "eps"]
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in ("EarningsPerShareDiluted", "EarningsPerShareBasic"):
        units = gaap.get(tag, {}).get("units", {})
        if "USD/shares" in units:
            df = pd.DataFrame(units["USD/shares"])
            break
    else:
        return pd.DataFrame(columns=columns)

    df = df[df["form"] == "10-K"].copy()
    if df.empty or "start" not in df:
        return pd.DataFrame(columns=columns)
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df = df[(df["end"] - df["start"]).dt.days.between(350, 380)]  # full years only
    df = df.sort_values("filed").drop_duplicates("end", keep="first")
    return (df.rename(columns={"end": "fy_end", "val": "eps"})[columns]
              .sort_values("fy_end").reset_index(drop=True))


def shares_outstanding(facts: dict) -> pd.DataFrame:
    """Shares outstanding from filing cover pages, summed across share classes."""
    columns = ["as_of", "filed", "shares"]
    dei = facts.get("facts", {}).get("dei", {})
    units = dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {})
    if "shares" not in units:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(units["shares"])
    df["as_of"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    df = (df.groupby(["accn", "as_of", "filed"], as_index=False)["val"].sum()
            .rename(columns={"val": "shares"}))
    return df[columns].sort_values("filed").reset_index(drop=True)


# --------------------------------------------------------------------------
# Universe
# --------------------------------------------------------------------------

def sp500_tickers(raw_dir: str | Path, user_agent: str, refresh: bool = False) -> list[str]:
    """Current S&P 500 members from Wikipedia, cached to CSV.

    Using today's members introduces survivorship bias, which the README
    lists as a limitation.
    """
    cache = Path(raw_dir) / "sp500_constituents.csv"
    if cache.exists() and not refresh:
        table = pd.read_csv(cache)
    else:
        resp = requests.get(SP500_URL, headers={"User-Agent": user_agent}, timeout=60)
        resp.raise_for_status()
        table = pd.read_html(io.StringIO(resp.text))[0]
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(cache, index=False)
    return sorted(normalise_ticker(t) for t in table["Symbol"])


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

def collect(cfg: dict) -> dict[str, pd.DataFrame]:
    raw_dir = cfg["paths"]["raw"]
    sec = cfg["sec"]
    phrase = cfg["basket_a"]["keyword"]
    # Ten-K filings from the year before the sample, so the first rebalance
    # has a filing to look back on.
    since = str(pd.Timestamp(cfg["sample"]["start"]).year - 1) + "-01-01"

    # An environment variable overrides config.yaml, so that the contact email
    # can be kept out of the public repository (see .github/workflows/).
    user_agent = os.environ.get("SEC_USER_AGENT") or sec["user_agent"]
    client = Edgar(user_agent, raw_dir, sec["requests_per_second"])
    ciks = client.ticker_to_cik()
    tickers = sp500_tickers(raw_dir, user_agent)
    universe = pd.DataFrame({"ticker": [t for t in tickers if t in ciks]})
    universe["cik"] = universe["ticker"].map(ciks)
    skipped = sorted(set(tickers) - set(universe["ticker"]))
    if skipped:
        print(f"No CIK found for {len(skipped)} tickers: {', '.join(skipped)}")

    # Resumable store of phrase counts, keyed by accession number.
    counts_path = Path(raw_dir) / "edgar" / "ai_mentions.csv"
    done = set()
    if counts_path.exists():
        done = set(pd.read_csv(counts_path, usecols=["accession"])["accession"])

    eps_frames, share_frames = [], []
    for i, row in enumerate(universe.itertuples(index=False), start=1):
        print(f"[{i}/{len(universe)}] {row.ticker}", flush=True)
        try:
            facts = client.company_facts(row.cik)
            eps_frames.append(annual_eps(facts).assign(ticker=row.ticker, cik=row.cik))
            share_frames.append(shares_outstanding(facts).assign(ticker=row.ticker, cik=row.cik))
        except requests.HTTPError as err:
            print(f"  company facts unavailable: {err}")

        try:
            filings = client.ten_k_filings(row.cik, since)
        except requests.HTTPError as err:
            print(f"  filing list unavailable: {err}")
            continue
        for filing in filings.itertuples(index=False):
            if filing.accession in done:
                continue
            try:
                mentions, words = client.count_phrase_in_filing(filing.url, phrase)
            except requests.HTTPError as err:
                print(f"  {filing.accession} skipped, will retry next run: {err}")
                continue
            record = pd.DataFrame([{
                "ticker": row.ticker, "cik": row.cik, "accession": filing.accession,
                "filed": filing.filed.date(), "period": filing.period,
                "mentions": mentions, "words": words,
            }])
            record.to_csv(counts_path, mode="a", header=not counts_path.exists(),
                          index=False)
            done.add(filing.accession)

    return {
        "universe": universe,
        "ai_mentions": pd.read_csv(counts_path) if counts_path.exists() else pd.DataFrame(),
        "eps_annual": pd.concat(eps_frames, ignore_index=True) if eps_frames else pd.DataFrame(),
        "shares_outstanding": (pd.concat(share_frames, ignore_index=True)
                               if share_frames else pd.DataFrame()),
    }


def save(data: dict[str, pd.DataFrame], processed_dir: str | Path) -> None:
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in data.items():
        frame.to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    from src.data import load_config

    config = load_config()
    results = collect(config)
    save(results, config["paths"]["processed"])
    for name, frame in results.items():
        print(f"{name}: {len(frame)} rows")
