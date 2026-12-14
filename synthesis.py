"""
Cross-study synthesis for the combined paper (docs/paper.md).

    python synthesis.py            # needs research.py, research2.py and research3.py outputs
    python synthesis.py --spec original   # see pairs/spec.py

Reads only saved results (plus Study 3's cached walk-forward for its daily returns) and writes
results/synthesis/: the table of all 24 specifications tried, the deflated Sharpe ratio of the
Study 3 strategy against all 24 trials, and two figures.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from pairs import analytics as an
from pairs import spec as specmod
from pairs.plots import BLUE, ORANGE, AQUA  # noqa: F401  (also applies the shared rcParams)

ROOT = Path(__file__).resolve().parent
SPEC = specmod.from_argv()
OUT = specmod.results_dir(SPEC, "synthesis")
S1 = specmod.results_dir(SPEC, "study1")
S2 = specmod.results_dir(SPEC, "study2")
S3 = specmod.results_dir(SPEC, "study3")
OUT.mkdir(parents=True, exist_ok=True)
END = pd.Timestamp("2026-12-08")
YELLOW = "#f2a600"


def years_since(start: str) -> float:
    return (END - pd.Timestamp(start)).days / 365.25


def all_trials() -> pd.DataFrame:
    rows = []
    rob = pd.read_csv(S1 / "tables/robustness.csv", index_col=0)
    for name, r in rob.iterrows():
        start = "2012-01-03" if name == "Formation 2 years" else "2011-01-03"
        rows.append(("Study 1", name, r.net_sharpe, r.t_nw_net, r.trades / years_since(start)))
    hold = pd.read_csv(S1 / "tables/holding_rules.csv", index_col=0)
    for name, r in hold.iterrows():
        if "primary" in name:
            continue
        rows.append(("Study 1", f"Hold: {name}", r.net_sharpe, r.t_nw, r.trades / years_since("2011-01-03")))
    v = pd.read_csv(S2 / "tables/variants.csv", index_col=0)
    for name, r in v.iterrows():
        rows.append(("Study 2", name, r.net_sharpe, r.t_nw_net, r.trades / years_since(r.start)))
    s3 = json.loads((S3 / "partA/summary.json").read_text())
    rows.append(("Study 3", "S&P 1500 + ETFs, FDR + persistence", s3["portfolio_net_sharpe"],
                 s3["portfolio_t_nw"], s3["trades_per_year"]))
    return pd.DataFrame(rows, columns=["study", "spec", "net_sharpe", "t_nw", "trades_per_year"])


def study3_daily_net() -> pd.Series:
    res = pickle.loads((ROOT / f"data/study3_partA_result{specmod.cache_suffix(SPEC)}.pkl").read_bytes())
    return res.daily["gross"] - res.daily["cost"]


def fig_frequency(t: pd.DataFrame, sr0: float, path: Path):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = {"Study 1": BLUE, "Study 2": ORANGE, "Study 3": AQUA}
    for s, g in t.groupby("study"):
        ax.scatter(g.trades_per_year, g.net_sharpe, s=34 if s != "Study 3" else 60,
                   color=colors[s], edgecolor="white", linewidth=0.6, label=s, zorder=3)
    ax.axhline(sr0, color="#555", lw=1.2, ls="--", zorder=2)
    ax.text(t.trades_per_year.max() * 1.05, sr0 + 0.02,
            f"Expected best of {len(t)} zero-edge strategies ({sr0:.2f})",
            ha="right", va="bottom", fontsize=8, color="#555")
    ax.axhline(0, color="#999", lw=0.8)
    lab = {"V3 FDR": "V3 FDR", "V5 Kalman hedge": "V5 Kalman", "V7b ETFs + persistence": "V7b ETF persist.",
           "Primary": "Study 1 primary", "Top 50 pairs": "Top 50",
           "S&P 1500 + ETFs, FDR + persistence": "Study 3"}
    for _, r in t.iterrows():
        if r.spec in lab:
            ax.annotate(lab[r.spec], (r.trades_per_year, r.net_sharpe), xytext=(6, -3),
                        textcoords="offset points", fontsize=7.5, color="#333")
    ax.set_xscale("log")
    ax.set_xlabel("Trades per year (log scale)")
    ax.set_ylabel("Net Sharpe ratio (annualised)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_episodes(path: Path):
    s1 = pd.read_csv(S1 / "tables/yearly.csv", index_col=0)["net"]
    s2 = pd.read_csv(S2 / "tables/yearly_net.csv", index_col=0)
    s3 = pd.read_csv(S3 / "partA/yearly.csv", index_col=0)["portfolio_net"]
    rows = {"Study 1 primary": s1, "V3 FDR": s2["V3 FDR"], "V5 Kalman": s2["V5 Kalman hedge"],
            "V7 ETFs": s2["V7 ETFs"], "V7b ETFs + persistence": s2["V7b ETFs + persistence"],
            "Study 3": s3}
    m = pd.DataFrame(rows).T
    m.columns = m.columns.astype(int)
    z = m.div(m.std(axis=1), axis=0)          # each row in units of its own yearly s.d.
    cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#ffffff", BLUE])
    cmap.set_bad("#ededed")                   # grey = specification not running that year
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    im = ax.imshow(z.values.astype(float), cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    ax.set_yticks(range(len(z)), z.index, fontsize=8)
    ax.set_xticks(range(len(z.columns)), [f"'{c % 100:02d}" for c in z.columns], fontsize=7.5)
    ax.set_xticks(np.arange(-.5, len(z.columns)), minor=True)
    ax.set_yticks(np.arange(-.5, len(z)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label("Yearly net return\n(÷ row's yearly s.d.)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return m


def main():
    t = all_trials()
    daily_trials = (t.net_sharpe / np.sqrt(an.TRADING_DAYS)).tolist()
    dsr3 = an.deflated_sharpe(study3_daily_net(), daily_trials)
    t.to_csv(OUT / "all_trials.csv", index=False)
    t.round(3).to_markdown(OUT / "all_trials.md", index=False)
    fig_frequency(t, dsr3["sr0_annual"], OUT / "sharpe_vs_frequency.png")
    yearly = fig_episodes(OUT / "episodes.png")
    yearly.to_csv(OUT / "episodes_yearly_net.csv")
    summary = {"n_trials": len(t), "sr0_annual": dsr3["sr0_annual"], "study3_dsr": dsr3,
               "trials_above_sr0": t.loc[t.net_sharpe > dsr3["sr0_annual"], "spec"].tolist(),
               "max_abs_t": float(t.t_nw.abs().max())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
