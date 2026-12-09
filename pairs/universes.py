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


# ---------------------------------------------------------------------------
# Study 3: S&P 1500 + wide ETF list (frozen in docs/preregistration_study3.md)
# ---------------------------------------------------------------------------
ETF_GROUPS_WIDE = {
    "Technology": "XLK VGT IYW SMH SOXX IGV FDN",
    "Financials": "XLF VFH IYF KBE KRE IAI KIE",
    "Health care": "XLV VHT IYH IBB XBI IHI",
    "Energy": "XLE VDE IYE XOP OIH AMLP",
    "Industrials": "XLI VIS IYJ ITA IYT",
    "Consumer discretionary": "XLY VCR IYC XRT XHB ITB",
    "Consumer staples": "XLP VDC IYK",
    "Utilities": "XLU VPU IDU",
    "Materials": "XLB VAW IYM XME",
    "Real estate": "XLRE VNQ IYR REM",
    "Communication": "XLC VOX IYZ",
    "Developed countries": "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWN EWO EWP EWQ EWS EWU EIS EWY EWT",
    "Emerging countries": "EWZ EWW EZA EWM EIDO EPHE THD TUR ECH EPOL INDA MCHI EPU",
    "International broad": "EFA VEA EEM VWO VGK EZU AAXJ ACWX",
    "Treasuries": "SHY IEI IEF TLH TLT GOVT SCHO SCHR",
    "Credit": "LQD VCIT VCSH IGIB HYG JNK SHYG EMB",
    "Other bonds": "AGG MBB TIP SCHP MUB BNDX",
    "Commodities": "GLD SLV GDX GDXJ USO BNO DBC DBA UNG PPLT",
    "US size and style": "SPY QQQ DIA IWM MDY IJR IWD IWF IVE IVW VTV VUG VB VO MTUM USMV QUAL VLUE",
}

# Pre-registered cost schedule: (per-side bps, borrow bps per year)
COST_BUCKETS = {"ETF": (2.0, 50.0), "SP500": (3.0, 50.0), "SP400": (6.0, 50.0),
                "SP600": (11.0, 100.0)}

WIKI_LISTS = {"SP400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
              "SP600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"}


def _fetch_index_list(url: str) -> pd.DataFrame:
    html = requests.get(url, headers=HEADERS, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    raw = next(t for t in tables if "Symbol" in t.columns and "GICS Sector" in t.columns)
    df = pd.DataFrame({
        # strip Wikipedia footnote markers such as "TXCP[35]"
        "ticker": raw["Symbol"].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.strip(),
        "name": raw["Security"],
        "sector": raw["GICS Sector"],
        "sub_industry": raw["GICS Sub-Industry"],
        "cik": raw["CIK"].astype(str) if "CIK" in raw.columns else raw["Security"].astype(str),
    })
    df["yahoo"] = df["ticker"].str.replace(".", "-", regex=False)
    return df


def load_wide_constituents(snapshot: str = "wide_constituents.csv", refresh: bool = False):
    """
    S&P 1500 stocks plus the wide ETF list, one row per instrument, with the columns the
    engine needs (yahoo, sector = pairing group, cik = issuer key, bucket = cost bucket).
    Saved as a snapshot so that a forward decision can record exactly what it used.
    """
    path = DATA_DIR / snapshot
    if path.exists() and not refresh:
        return pd.read_csv(path, dtype={"cik": str})
    sp500 = load_constituents(refresh=refresh).assign(bucket="SP500")
    sp500["cik"] = sp500["cik"].astype(str)
    parts = [sp500[["ticker", "yahoo", "name", "sector", "sub_industry", "cik", "bucket"]]]
    for bucket, url in WIKI_LISTS.items():
        parts.append(_fetch_index_list(url).assign(bucket=bucket))
    stocks = pd.concat(parts, ignore_index=True)
    # A stock listed in two indices (rare, around rebalances) keeps its larger-cap bucket.
    stocks = stocks.drop_duplicates("yahoo", keep="first")
    etfs = pd.DataFrame([{"ticker": t, "yahoo": t, "name": t, "sector": f"ETF: {g}",
                          "sub_industry": f"ETF: {g}", "cik": f"ETF:{t}", "bucket": "ETF"}
                         for g, ts in ETF_GROUPS_WIDE.items() for t in ts.split()])
    cons = pd.concat([stocks, etfs], ignore_index=True)
    cons.to_csv(path, index=False)
    return cons


def cost_map(cons: pd.DataFrame) -> dict:
    """yahoo ticker -> (per-side bps, borrow bps per year), from the frozen schedule."""
    return {y: COST_BUCKETS[b] for y, b in zip(cons["yahoo"], cons["bucket"])}
