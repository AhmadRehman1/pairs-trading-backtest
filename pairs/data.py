"""
Data loading: S&P 500 constituents, daily prices, SPY, VIX and Fama-French factors.

Everything downloaded is cached under data/ so a full research run only hits the
network once. Delete the data/ folder to force a refresh.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
FF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF5_FILE = "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_FILE = "F-F_Momentum_Factor_daily_CSV.zip"
HEADERS = {"User-Agent": "pairs-research-script/1.0"}


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
def load_constituents(refresh: bool = False) -> pd.DataFrame:
    """
    Current S&P 500 constituents with GICS sector and the date each was added.

    Columns: ticker, yahoo (Yahoo-style ticker, BRK.B -> BRK-B), name, sector,
    sub_industry, date_added, cik.
    """
    path = DATA_DIR / "constituents.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date_added"])

    html = requests.get(WIKI_URL, headers=HEADERS, timeout=30).text
    raw = pd.read_html(io.StringIO(html))[0]
    df = pd.DataFrame({
        "ticker": raw["Symbol"].str.strip(),
        "name": raw["Security"],
        "sector": raw["GICS Sector"],
        "sub_industry": raw["GICS Sub-Industry"],
        # A handful of rows have footnotes or odd formats; coerce rather than fail.
        "date_added": pd.to_datetime(raw["Date added"].astype(str).str[:10], errors="coerce"),
        # CIK identifies the issuer: used to drop dual-class pairs (GOOG/GOOGL,
        # FOX/FOXA, NWS/NWSA), which are the same company and trivially cointegrated.
        "cik": raw["CIK"],
    })
    df["yahoo"] = df["ticker"].str.replace(".", "-", regex=False)
    df.to_csv(path, index=False)
    return df


def members_at(constituents: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """
    Current constituents that had already joined the index by `date`.

    This removes the most damaging form of look-ahead in a current-constituents
    universe (screening, in 2012, a stock that only qualified for the index because
    it went on to rally). It does NOT restore companies that have since left the
    index; that survivorship bias is discussed in the research note.
    Rows with an unknown add date are kept (they are almost all long-standing members).
    """
    added = constituents["date_added"]
    return constituents[added.isna() | (added <= date)]


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def _download_closes(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    import yfinance as yf

    frames = []
    batch = 100
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        print(f"  downloading {i + 1}-{i + len(chunk)} of {len(tickers)}")
        px = yf.download(chunk, start=start, end=end, auto_adjust=True,
                         progress=False, threads=True)["Close"]
        if isinstance(px, pd.Series):
            px = px.to_frame(chunk[0])
        frames.append(px)
    out = pd.concat(frames, axis=1)
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.sort_index()


def load_prices(tickers: list[str], start: str = "2010-01-01", end: str | None = None,
                name: str = "prices", refresh: bool = False) -> pd.DataFrame:
    """Dividend- and split-adjusted daily closes, cached as a pickle."""
    path = DATA_DIR / f"{name}.pkl"
    if path.exists() and not refresh:
        px = pd.read_pickle(path)
        missing = [t for t in tickers if t not in px.columns]
        if not missing:
            return px[tickers]
        print(f"Cache is missing {len(missing)} tickers; re-downloading.")
    print(f"Downloading {len(tickers)} tickers from {start}...")
    px = _download_closes(tickers, start, end)
    px.to_pickle(path)
    return px


def load_market(start: str = "2010-01-01", end: str | None = None,
                refresh: bool = False) -> pd.DataFrame:
    """SPY (adjusted close) and VIX (level)."""
    return load_prices(["SPY", "^VIX"], start, end, name="market", refresh=refresh)


# ---------------------------------------------------------------------------
# Fama-French
# ---------------------------------------------------------------------------
def _read_ff_zip(filename: str) -> pd.DataFrame:
    content = requests.get(FF_BASE + filename, headers=HEADERS, timeout=60).content
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    # The daily files have a text preamble, then a header row beginning with ',',
    # then rows of YYYYMMDD,values..., and sometimes a copyright footer.
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(","))
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    header = ["date"] + [h.strip() for h in lines[start].split(",")[1:]]
    df = pd.DataFrame(rows, columns=header[:len(rows[0])])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float) / 100.0   # percent -> decimal
    return df


def load_ff_factors(refresh: bool = False) -> pd.DataFrame:
    """Daily Fama-French 5 factors plus momentum (decimal returns) and RF."""
    path = DATA_DIR / "ff_factors.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    ff5 = _read_ff_zip(FF5_FILE)
    mom = _read_ff_zip(MOM_FILE)
    mom.columns = ["MOM"]
    ff = ff5.join(mom, how="inner")
    ff.to_pickle(path)
    return ff


def clean_prices(px: pd.DataFrame, min_price: float = 1.0) -> pd.DataFrame:
    """Drop non-positive / tiny prices (bad ticks) so log prices are defined."""
    px = px.where(px > min_price)
    return px.replace([np.inf, -np.inf], np.nan)
