"""
Exploratory check (post hoc, not pre-registered): does a tighter cointegration cut-off
find pairs that are more likely to stay cointegrated?

    python cutoff_persistence.py

Suggested by a reader of Study 1. Uses Study 1's universe, windows and Engle-Granger test,
but follows EVERY screened pair out of sample, not only the 20 selected per window.
For each cut-off c, take the pairs with formation p < c and report the share with p < 0.05
when the test is re-run on later data:
  * next 126 days (the trading window; same definition as Study 1's 7.5%), and
  * next 252 days (same length as formation, so the later test has more power).

The comparison is the pass rate of ALL screened pairs in the same windows, weighted to the
same mix of windows, because tight cut-offs concentrate in a few periods. Pairs share
stocks and market shocks, so confidence intervals resample whole windows, not pairs.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pairs import data, stats

F, H = 252, 126
CUTS = [1.0, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0001]
OUT = Path(__file__).resolve().parent / "results" / "cutoff_persistence"


def screen_window(args):
    period, form, later, groups, cik = args
    frames = []
    for cols in groups:
        eg = stats.engle_granger_matrix(form[cols])
        eg = eg[[cik[a] != cik[b] for a, b in zip(eg["y"], eg["x"])]]
        for days in (H, 2 * H):
            w = later.iloc[:days][cols]
            w = w.loc[:, w.notna().all()]
            name = f"p_next{days}"
            if len(w) < days or w.shape[1] < 2:
                eg[name] = np.nan
                continue
            nxt = stats.engle_granger_matrix(w)[["y", "x", "pvalue"]]
            eg = eg.merge(nxt.rename(columns={"pvalue": name}), on=["y", "x"], how="left")
        frames.append(eg)
    return pd.concat(frames).assign(period=period)


def windows(prices, cons):
    logp = np.log(prices.sort_index())
    cik = dict(zip(cons["yahoo"], cons["cik"]))
    for period, start in enumerate(range(0, len(logp) - F - H + 1, H)):
        form = logp.iloc[start:start + F]
        uni = data.members_at(cons, form.index[-1])
        form = form[uni["yahoo"].tolist()].dropna(axis=1)
        uni = uni[uni["yahoo"].isin(form.columns)]
        groups = [g["yahoo"].tolist() for _, g in uni.groupby("sector") if len(g) > 1]
        yield period, form, logp.iloc[start + F:start + F + 2 * H][form.columns], groups, cik


def summarise(d, col, rng, draws=4000):
    d = d[d[col].notna()]
    periods = np.sort(d["period"].unique())
    hit = d[col] < 0.05
    base = hit.groupby(d["period"]).mean().reindex(periods).values
    boot = rng.integers(0, len(periods), (draws, len(periods)))
    rows = []
    for c in CUTS:
        m = d["pvalue"] < c if c < 1 else d["pvalue"].notna()
        n = m.groupby(d["period"]).sum().reindex(periods).values.astype(float)
        k = (hit & m).groupby(d["period"]).sum().reindex(periods).values.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            share_b = k[boot].sum(1) / n[boot].sum(1)
            lift_b = share_b - (n * base)[boot].sum(1) / n[boot].sum(1)
        same = (n * base).sum() / n.sum()
        lo, hi = np.nanpercentile(share_b, [2.5, 97.5])
        llo, lhi = np.nanpercentile(lift_b, [2.5, 97.5])
        rows.append({"cutoff": c, "pairs": int(n.sum()), "windows": int((n > 0).sum()),
                     "top_window_share": n.max() / n.sum(), "share": k.sum() / n.sum(),
                     "lo": lo, "hi": hi, "all_pairs_same_windows": same,
                     "lift": k.sum() / n.sum() - same, "lift_lo": llo, "lift_hi": lhi})
    return pd.DataFrame(rows)


def main():
    cons = data.load_constituents()
    prices = data.clean_prices(data.load_prices(cons["yahoo"].tolist()))
    with ProcessPoolExecutor() as ex:
        d = pd.concat(ex.map(screen_window, windows(prices, cons)), ignore_index=True)

    one = d[d["y"] < d["x"]]                       # one test per pair: the 513-vs-393 count
    t = d[d["beta"].between(0.25, 4.0)].copy()     # tradeable: best orientation, beta bounds
    t["key"] = np.where(t["y"] < t["x"], t["y"] + "|" + t["x"], t["x"] + "|" + t["y"])
    t = t.sort_values("pvalue").drop_duplicates(["period", "key"])

    per = one.groupby("period")["pvalue"]
    print(f"windows {per.ngroups}, tests/window {per.size().mean():.0f}, "
          f"p<0.05/window {per.apply(lambda p: (p < 0.05).sum()).mean():.0f}")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = pd.concat([summarise(x, f"p_next{h}", rng).assign(sample=s, next_days=h)
                     for s, x in (("all_pairs", one), ("tradeable", t)) for h in (H, 2 * H)])
    res = res[["sample", "next_days", *res.columns[:-2]]]
    res.to_csv(OUT / "cutoffs.csv", index=False)
    (OUT / "cutoffs.md").write_text(res.to_markdown(index=False, floatfmt=".4g"))
    print(res.round(4).to_string(index=False))
    return d


if __name__ == "__main__":
    main()
