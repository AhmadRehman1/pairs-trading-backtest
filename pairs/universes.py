"""
Alternative universes for Study 2.

1. Point-in-time S&P 500 (V6). Historical membership from the fja05680/sp500 dataset
   (https://github.com/fja05680/sp500), which reconstructs index membership daily since
   1996. Former members are added to the current constituents when Yahoo Finance still
   has a price history for them; fully delisted names (bankruptcies, most acquisitions)
   are not on Yahoo, so the correction is partial and its coverage is reported.

2. ETFs (V7). A fixed list chosen before running, grouped so that pairs share an
   economic driver: US sectors, single countries, bonds, commodities, US size/style.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import requests

from .data import DATA_DIR, HEADERS, load_constituents, load_prices

PIT_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")

# Yahoo's sector names mapped to GICS sectors (used only for former members).
YAHOO_TO_GICS = {
    "Technology": "Information Technology",
    "Financial Services": "Financials",
    "Healthcare": "Health Care",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Energy": "Energy",
    "Industrials": "Industrials",
    "Basic Materials": "Materials",
    "Real Estate": "Real Estate",
    "Utilities": "Utilities",
    "Communication Services": "Communication Services",
}


# ---------------------------------------------------------------------------
# Point-in-time S&P 500
# ---------------------------------------------------------------------------
def load_pit_history(start: str = "2009-01-01", refresh: bool = False) -> pd.DataFrame:
    """Rows of (date, set of tickers) whenever membership changed."""
    path = DATA_DIR / "pit" / "hist.csv"
    path.parent.mkdir(exist_ok=True)
    if refresh or not path.exists():
        path.write_bytes(requests.get(PIT_URL, headers=HEADERS, timeout=60).content)
    h = pd.read_csv(path, parse_dates=["date"])
    h = h[h["date"] >= start].reset_index(drop=True)
    h["members"] = h["tickers"].map(lambda s: frozenset(t.strip() for t in s.split(",")))
    return h[["date", "members"]]


def _former_member_info(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Sector and company name from Yahoo for former members (cached)."""
    path = DATA_DIR / "pit" / "former_info.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    import yfinance as yf
    rows = []
    for i, t in enumerate(tickers):
        y = t.replace(".", "-")
        try:
            info = yf.Ticker(y).info or {}
        except Exception:
            info = {}
        rows.append({"ticker": t, "yahoo": y, "yahoo_sector": info.get("sector"),
                     "yahoo_industry": info.get("industry"), "name": info.get("longName")})
        if i % 50 == 0:
            print(f"  info {i}/{len(tickers)}")
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def build_pit_universe(start: str = "2009-01-01", refresh: bool = False):
    """
    Returns (constituents frame, membership history, prices, coverage report).

    The constituents frame has one row per usable ticker with yahoo, sector, sub_industry,
    cik (issuer id; company name for former members) and source. `pit_members_at` then
    selects the rows that were in the index on a given date.
    """
    cur = load_constituents()
    hist = load_pit_history(start, refresh)
    ever = set().union(*hist["members"])
    former = sorted(ever - set(cur["ticker"]))

    info = _former_member_info(former, refresh)
    px = load_prices([t.replace(".", "-") for t in former], start="2009-01-01",
                     name="prices_former", refresh=refresh)

    # Ticker-reuse guard: if Yahoo's history for a symbol starts well after the symbol
    # last joined the index, the symbol now belongs to a different company. Drop it.
    first_in_index = {}
    for d, mem in zip(hist["date"], hist["members"]):
        for t in mem:
            first_in_index.setdefault(t, d)
    rows, report = [], []
    for r in info.itertuples(index=False):
        y = r.yahoo
        s = px[y].dropna() if y in px.columns else pd.Series(dtype=float)
        status = "ok"
        if len(s) < 252:
            status = "no Yahoo data"
        elif s.index[0] > max(first_in_index[r.ticker], pd.Timestamp("2009-01-02")) + pd.Timedelta(days=30):
            status = "ticker reused / history too short"
        elif r.yahoo_sector not in YAHOO_TO_GICS:
            status = "no sector"
        report.append({"ticker": r.ticker, "status": status})
        if status == "ok":
            name = str(r.name or r.ticker)
            # crude issuer key: drop share-class wording so dual classes collide
            key = name.replace("Class A", "").replace("Class B", "").replace("Class C", "").strip(" ,.")
            rows.append({"ticker": r.ticker, "yahoo": y, "name": name,
                         "sector": YAHOO_TO_GICS[r.yahoo_sector],
                         "sub_industry": f"Y:{r.yahoo_industry}", "cik": key,
                         "source": "former"})
    cons = cur.assign(source="current")[["ticker", "yahoo", "name", "sector", "sub_industry",
                                         "cik", "source"]]
    cons["cik"] = cons["cik"].astype(str)
    cons = pd.concat([cons, pd.DataFrame(rows)], ignore_index=True)
    report = pd.DataFrame(report)
    return cons, hist, report


def pit_members_at(cons: pd.DataFrame, hist: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Constituents rows that were index members on `date` (last change on or before it)."""
    i = hist["date"].searchsorted(date, side="right") - 1
    members = hist["members"].iloc[max(i, 0)]
    return cons[cons["ticker"].isin(members)]


def pit_coverage(cons: pd.DataFrame, hist: pd.DataFrame, dates) -> pd.DataFrame:
    """Share of actual index members on each date that are in the usable universe."""
    usable = set(cons["ticker"])
    out = []
    for d in dates:
        i = hist["date"].searchsorted(d, side="right") - 1
        mem = hist["members"].iloc[max(i, 0)]
        out.append({"date": d, "members": len(mem), "usable": len(mem & usable),
                    "coverage": len(mem & usable) / len(mem)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# ETFs
# ---------------------------------------------------------------------------
ETF_GROUPS = {
    "US sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
                   "XLRE", "XLC"],
    "Countries": ["EWA", "EWC", "EWD", "EWG", "EWH", "EWI", "EWJ", "EWK", "EWL", "EWN",
                  "EWO", "EWP", "EWQ", "EWS", "EWU", "EWW", "EWT", "EWY", "EWZ", "EZA",
                  "EWM"],
    "Bonds": ["TLT", "IEF", "SHY", "LQD", "HYG", "AGG", "TIP", "EMB", "MBB"],
    "Commodities": ["GLD", "SLV", "GDX", "USO", "DBC", "DBA", "UNG"],
    "US size/style": ["SPY", "QQQ", "DIA", "IWM", "MDY", "IWD", "IWF", "IVE", "IVW",
                      "IJR", "VTV", "VUG"],
}


def build_etf_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [{"ticker": t, "yahoo": t, "name": t, "sector": g, "sub_industry": g, "cik": t,
             "date_added": pd.NaT}
            for g, ts in ETF_GROUPS.items() for t in ts]
    cons = pd.DataFrame(rows)
    px = load_prices(cons["yahoo"].tolist(), start="2001-01-01", name="prices_etf")
    return cons, px
