"""Figures for the research note. One shared style so every chart reads as a set."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "lines.linewidth": 1.6, "text.color": INK,
})


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def equity_and_drawdown(gross: pd.Series, net: pd.Series, path, cost_label: str = ""):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    for r, c, lab in ((gross, BLUE, "Before costs"), (net, ORANGE, f"After costs {cost_label}".strip())):
        w = (1 + r).cumprod() - 1
        a1.plot(w.index, w * 100, color=c, label=lab)
        dd = (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1
        a2.plot(dd.index, dd * 100, color=c)
    a1.axhline(0, color=INK2, lw=0.8)
    a1.set_ylabel("Cumulative return (%)")
    a1.set_title("Walk-forward portfolio, top 20 cointegrated pairs, 2011-2026")
    a1.legend(loc="lower left")
    a2.set_ylabel("Drawdown (%)")
    _save(fig, path)


def placebo_hist(pl: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, mode in zip(axes, ("contrarian", "coin flip")):
        d = pl[mode]["dist"] * 1e4
        ax.hist(d, bins=60, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.axvline(pl["real_stat"] * 1e4, color=ORANGE, lw=2)
        ax.set_title(f"Random timing, {mode} direction")
        ax.set_xlabel("Mean net return per trade (bp)")
        ax.text(0.03, 0.95, f"Actual: {pl['real_stat'] * 1e4:.1f}bp\n"
                            f"percentile {pl[mode]['percentile']:.0f}\n"
                            f"p = {pl[mode]['p_value']:.3f}",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.85))
    axes[0].set_ylabel("Placebo draws")
    _save(fig, path)


def half_life_shrinkage(sel: pd.DataFrame, path):
    s = sel.dropna(subset=["oos_half_life"]).copy()
    s["oos"] = s["oos_half_life"].replace(np.inf, 200).clip(upper=200)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.scatter(s["half_life"], s["oos"], s=10, color=BLUE, alpha=0.45, edgecolor="none",
               label="Selected pair")
    xs = np.linspace(1, 7, 50)
    ax.plot(xs, xs, color=INK2, lw=1, ls="--", label="No change (y = x)")
    ax.axhline(s["oos"].median(), color=ORANGE, lw=1.5,
               label=f"Median out-of-sample: {s['oos'].median():.0f} days")
    ax.set_yscale("log")
    ax.set_xlim(1, 7); ax.set_ylim(1, 230)
    ax.set_xlabel("Formation half-life (days)")
    ax.set_ylabel("Trading-period half-life (days, log; capped at 200)")
    ax.set_title("Mean reversion slows sharply out of sample")
    ax.legend(fontsize=7.5, loc="lower right", frameon=True, facecolor="white", edgecolor="none")
    _save(fig, path)


def cost_curve(table: pd.DataFrame, breakeven: float, path):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(table.index, table["sharpe"], color=BLUE, marker="o", ms=4)
    ax.axhline(0, color=INK2, lw=0.8)
    if np.isfinite(breakeven) and breakeven > 0:
        ax.axvline(breakeven, color=ORANGE, lw=1.5, ls="--")
        ax.text(breakeven, ax.get_ylim()[1] * 0.9, f" breakeven {breakeven:.1f}bp",
                color=INK, fontsize=8)
    ax.set_xlabel("Execution cost per side (bp: commission + half-spread)")
    ax.set_ylabel("Sharpe ratio (committed capital)")
    ax.set_title("Sensitivity to transaction costs")
    _save(fig, path)


def screening_chart(scr: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(7, 2.7))
    x = pd.to_datetime(scr["decision_date"])
    ax.plot(x, scr["n_p05"], color=BLUE, marker="o", ms=3, label="Pairs with p < 0.05")
    ax.plot(x, scr["expected_false_p05"], color=ORANGE, marker="o", ms=3,
            label="Expected false positives (5% of tests)")
    ax.plot(x, scr["n_bh05"], color=AQUA, marker="o", ms=3,
            label="Survive Benjamini-Hochberg (FDR 5%)")
    ax.set_ylabel("Number of pairs")
    ax.set_title("Cointegration 'discoveries' versus chance, each formation window")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, path)


def regime_bars(tab: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    y = tab["ann_return"] * 100
    ax.bar(range(len(tab)), y, color=BLUE, width=0.55)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(tab)), [f"{i}\n{d} days" for i, d in zip(tab.index, tab["days"])])
    for i, (v, t) in enumerate(zip(y, tab["t_stat"])):
        ax.text(i, v + (0.05 if v >= 0 else -0.05), f"{v:.2f}% (t={t:.1f})",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_ylabel("Annualised net return (%)")
    ax.set_title("Performance by VIX regime (prior-day close)")
    ax.margins(y=0.25)
    _save(fig, path)


def holding_vs_half_life(trades: pd.DataFrame, path):
    t = trades.copy()
    t["ratio"] = t["days"] / t["half_life"]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    bins = np.linspace(0, 6, 25)
    conv = t[t["reason"] == "converged"]["ratio"]
    other = t[t["reason"] != "converged"]["ratio"].clip(upper=6)
    ax.hist([conv, other], bins=bins, stacked=True, color=[BLUE, ORANGE],
            edgecolor="white", linewidth=0.5,
            label=["Converged", "Time stop / period end"])
    ax.set_xlabel("Holding period / formation half-life")
    ax.set_ylabel("Trades")
    ax.set_title("Holding period in half-life units")
    ax.legend(fontsize=8)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Study 2
# ---------------------------------------------------------------------------
def variant_sharpes(tab: pd.DataFrame, primary_row: pd.Series, sr0_annual: float, path):
    """Net Sharpe with a 95% interval implied by the Newey-West t-statistic
    (SE = SR / t), so the interval agrees with the autocorrelation-robust tests."""
    names = ["Study 1 primary"] + list(tab.index)
    sr = np.array([primary_row["net_sharpe"]] + list(tab["net_sharpe"].astype(float)))
    t = np.array([primary_row["t_nw_net"]] + list(tab["t_nw_net"].astype(float)))
    half = 1.96 * np.abs(sr / t)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    y = np.arange(len(names))[::-1]
    ax.errorbar(sr, y, xerr=half, fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.4,
                capsize=3, ms=5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(sr0_annual, color=ORANGE, lw=1.2, ls="--")
    ax.text(sr0_annual, y[0] + 0.55, f" expected best of N null trials: {sr0_annual:.2f}",
            fontsize=7.5, color=INK, va="bottom")
    ax.set_yticks(y, [n.replace(" (exploratory)", "*") for n in names])
    ax.set_xlabel("Net Sharpe ratio (annualised), 95% interval from Newey-West t")
    ax.set_title("No pre-registered variant passes the deflated-Sharpe test")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(names) - 0.2)
    _save(fig, path)


def persistence_bars(tab: pd.DataFrame, path):
    t = tab.dropna(subset=["oos_coint_rate"])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    x = np.arange(len(t))
    ax.bar(x, t["oos_coint_rate"].astype(float) * 100, color=BLUE, width=0.55)
    ax.axhline(5, color=ORANGE, lw=1.5, ls="--")
    ax.text(len(t) - 0.5, 5.4, "5% = chance", color=INK, fontsize=7.5, ha="right", va="bottom")
    ax.set_xticks(x, [n.split(" ", 1)[0] for n in t.index])
    for i, v in enumerate(t["oos_coint_rate"].astype(float) * 100):
        ax.text(i, v + 0.4, f"{v:.0f}%", ha="center", fontsize=7.5)
    ax.set_ylabel("Still cointegrated\nin trading period (%)")
    ax.set_title("Out-of-sample persistence of selected pairs")
    ax.margins(y=0.2)
    _save(fig, path)


def variant_equity(series: dict, path):
    colors = [BLUE, ORANGE, AQUA, "#f2a600"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for (name, r), c in zip(series.items(), colors):
        w = ((1 + r).cumprod() - 1) * 100
        ax.plot(w.index, w, color=c, label=name, lw=1.4)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Cumulative net return (%)")
    ax.set_title("Selected Study 2 variants, net of costs")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    _save(fig, path)


def pit_coverage_chart(cov: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.plot(cov.index, cov["current_only"] * 100, color=ORANGE, marker="o", ms=3,
            label="Current constituents only (Study 1)")
    ax.plot(cov.index, cov["point_in_time"] * 100, color=BLUE, marker="o", ms=3,
            label="+ former members on Yahoo (V6)")
    ax.set_ylabel("% of actual index members")
    ax.set_title("Universe coverage of the true S&P 500")
    ax.set_ylim(40, 102)
    ax.legend(fontsize=7.5, loc="lower right")
    _save(fig, path)


# ---------------------------------------------------------------------------
# Study 3
# ---------------------------------------------------------------------------
def fdr_squeeze(scr: pd.DataFrame, path):
    """Two panels on separate axes (no dual axis): BH threshold, and pairs selected."""
    x = pd.to_datetime(scr["decision_date"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 3.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1]})
    thr = scr["fdr_threshold"].where(scr["fdr_threshold"] > 0)
    a1.plot(x, thr, color=BLUE, marker="o", ms=3)
    a1.set_yscale("log")
    a1.set_ylabel("BH p-value\nthreshold")
    a1.set_title(f"Strict selection on ~{scr['n_tests'].median() / 1e3:.0f}k tests per window "
                 "leaves almost nothing to trade")
    a2.bar(x, scr["n_selected"], width=100, color=ORANGE)
    a2.set_ylabel("Pairs selected\n(of 50 slots)")
    _save(fig, path)
