"""
S&P 500 within-sector pairs trading: walk-forward research run.

    python research.py              # full run (first run downloads ~500 tickers)
    python research.py --quick      # skip the robustness grid, 1,000 placebo draws
    python research.py --spec original   # the original (uncorrected) selection; see pairs/spec.py

Writes tables to results/tables/, figures to results/figures/ and headline numbers to
results/summary.json. The research note in docs/ is written from these outputs.

Design decisions are fixed in advance in `PRIMARY` below; everything in the robustness
section is reported as sensitivity analysis, not used to choose the headline spec.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pairs import analytics as an
from pairs import backtest as bt
from pairs import data, placebo, plots
from pairs import spec as specmod

ROOT = Path(__file__).resolve().parent
SPEC = specmod.from_argv()
RES = specmod.results_dir(SPEC, "study1")
TAB = RES / "tables"
FIG = RES / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# Pre-specified primary design.
PRIMARY = bt.Config(
    formation_days=252, trading_days=126, n_pairs=20, selection="coint",
    pmax=0.05, entry_z=2.0, exit_z=0.0, stop_z=None, hold_rule="ou", hold_mult=3.0,
    pair_pvalue=specmod.pair_pvalue(SPEC),
)
BASE_COSTS = an.Costs(commission_bps=1.0, half_spread_bps=2.0, borrow_bps_pa=50.0)


def save(df: pd.DataFrame, name: str, floatfmt=".3f"):
    df.to_csv(TAB / f"{name}.csv")
    (TAB / f"{name}.md").write_text(df.to_markdown(floatfmt=floatfmt))


def perf_row(res: bt.Result, costs: an.Costs) -> dict:
    net = an.apply_costs(res.daily, costs)
    tnet = res.trades["gross"] - an.trade_costs(res.trades, costs)
    return an.performance(net, res.daily, res.trades, tnet)


def main(quick: bool = False):
    summary = {"spec": SPEC}
    print("Loading data...")
    cons = data.load_constituents()
    prices = data.clean_prices(data.load_prices(cons["yahoo"].tolist()))
    market = data.load_market()
    ff = data.load_ff_factors()

    # ------------------------------------------------------------------ primary
    print("\nPrimary walk-forward run:", PRIMARY.label())
    res = bt.walk_forward(prices, cons, PRIMARY, persistence=True)
    gross = res.daily["gross"]
    net = an.apply_costs(res.daily, BASE_COSTS)
    tcost = an.trade_costs(res.trades, BASE_COSTS)

    perf = pd.DataFrame({
        "Gross": an.performance(gross, res.daily, res.trades),
        "Net of costs": an.performance(net, res.daily, res.trades, res.trades["gross"] - tcost),
    })
    save(perf, "performance", ".4f")
    summary["performance"] = perf.to_dict()
    summary["sample"] = {"start": str(gross.index[0].date()), "end": str(gross.index[-1].date()),
                         "periods": int(res.daily["period"].nunique())}
    res.trades.to_csv(TAB / "trades.csv", index=False)
    res.selections.to_csv(TAB / "selections.csv", index=False)

    # Calendar-year returns
    yearly = pd.DataFrame({
        "gross": gross.groupby(gross.index.year).apply(lambda r: (1 + r).prod() - 1),
        "net": net.groupby(net.index.year).apply(lambda r: (1 + r).prod() - 1),
        "trades": res.trades.groupby(res.trades["entry_date"].dt.year).size(),
    })
    save(yearly, "yearly", ".4f")

    # Exit reasons
    ex = res.trades.groupby("reason").agg(trades=("gross", "size"), mean_gross=("gross", "mean"),
                                          hit_rate=("gross", lambda g: (g > 0).mean()),
                                          avg_days=("days", "mean"))
    save(ex, "exit_reasons", ".4f")

    # ------------------------------------------------------------------ screening / multiple testing
    scr = res.screening.copy()
    save(scr.set_index("period"), "screening", ".3f")
    sel = res.selections
    summary["screening"] = {
        "avg_tests": float(scr["n_tests"].mean()),
        "avg_p05": float(scr["n_p05"].mean()),
        "avg_p05_fixed": float(scr["n_p05_fixed"].mean()),
        "avg_p05_best_raw": float(scr["n_p05_best_raw"].mean()),
        "avg_p05_sidak": float(scr["n_p05_sidak"].mean()),
        "avg_expected_false": float(scr["expected_false_p05"].mean()),
        "avg_bh": float(scr["n_bh05"].mean()),
        "periods_with_zero_bh": int((scr["n_bh05"] == 0).sum()),
        "avg_bonferroni": float(scr["n_bonferroni"].mean()),
        "persist_p05": float((sel["oos_pvalue"] < 0.05).mean()),
        "median_oos_p": float(sel["oos_pvalue"].median()),
        "median_formation_hl": float(sel["half_life"].median()),
        "median_oos_hl": float(sel["oos_half_life"].replace(np.inf, np.nan).median()),
        "share_oos_not_reverting": float((~np.isfinite(sel["oos_half_life"])).mean()),
        "selected_sectors": sel["sector"].value_counts().to_dict(),
    }
    plots.screening_chart(scr, FIG / "screening.png")
    plots.half_life_shrinkage(sel, FIG / "half_life_shrinkage.png")
    plots.holding_vs_half_life(res.trades, FIG / "holding_vs_half_life.png")
    plots.equity_and_drawdown(gross, net, FIG / "equity_drawdown.png",
                              f"({BASE_COSTS.per_side_bps:g}bp/side + {BASE_COSTS.borrow_bps_pa:g}bp/yr borrow)")

    ko_pep = sel[((sel["y"] == "KO") & (sel["x"] == "PEP")) | ((sel["y"] == "PEP") & (sel["x"] == "KO"))]
    summary["ko_pep_selected_periods"] = int(len(ko_pep))

    # ------------------------------------------------------------------ costs
    grid = [0, 1, 2, 3, 4, 5, 7.5, 10, 15, 20]
    rows = {}
    for c in grid:
        cc = an.Costs(commission_bps=0.0, half_spread_bps=c, borrow_bps_pa=BASE_COSTS.borrow_bps_pa)
        r = an.apply_costs(res.daily, cc)
        p = an.performance(r)
        rows[c] = {"total_return": p["total_return"], "cagr": p["cagr"],
                   "sharpe": p["sharpe_committed"], "t_stat_nw": p["t_stat_nw"]}
    cost_tab = pd.DataFrame(rows).T
    cost_tab.index.name = "cost_per_side_bp"
    save(cost_tab, "cost_sensitivity", ".4f")
    be = an.breakeven_cost(res.daily, BASE_COSTS.borrow_bps_pa)
    be0 = an.breakeven_cost(res.daily, 0.0)
    summary["costs"] = {
        "base_per_side_bps": BASE_COSTS.per_side_bps,
        "base_borrow_bps_pa": BASE_COSTS.borrow_bps_pa,
        "breakeven_per_side_bps": be, "breakeven_per_side_bps_no_borrow": be0,
        "gross_total": float(gross.sum()),
        "execution_drag_total": float((res.daily["traded"] * BASE_COSTS.per_side_bps / 1e4).sum()),
        "borrow_drag_total": float((res.daily["short"] * BASE_COSTS.borrow_bps_pa / 1e4 / 252).sum()),
    }
    plots.cost_curve(cost_tab, be, FIG / "cost_sensitivity.png")

    # ------------------------------------------------------------------ placebo
    n_iter = 1000 if quick else 5000
    print(f"\nPlacebo test, {n_iter} draws...")
    pl = placebo.run_placebo(res.trades, res.pair_paths, tcost, n_iter=n_iter)
    summary["placebo"] = {k: ({kk: vv for kk, vv in v.items() if not kk.endswith("dist")}
                              if isinstance(v, dict) else v) for k, v in pl.items()}
    plots.placebo_hist(pl, FIG / "placebo.png")

    # ------------------------------------------------------------------ factor exposure
    spy = market["SPY"].pct_change()
    factors = ff.copy()
    factors["SPY-RF"] = spy.reindex(factors.index) - factors["RF"]
    reg_rows = {}
    for label, r in (("gross", gross), ("net", net)):
        t1 = an.factor_regression(r, factors, ["SPY-RF"])
        t2 = an.factor_regression(r, factors, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])
        save(t1, f"regression_spy_{label}", ".4f")
        save(t2, f"regression_ff6_{label}", ".4f")
        reg_rows[label] = {"spy": t1.to_dict(), "spy_r2": t1.attrs["r2"],
                           "ff6": t2.to_dict(), "ff6_r2": t2.attrs["r2"], "n": t2.attrs["n"]}
    summary["regressions"] = reg_rows

    # Crisis check: correlation with the market on its worst days
    joined = pd.concat([net.rename("s"), spy.rename("m")], axis=1, sort=True).dropna()
    worst = joined[joined["m"] <= joined["m"].quantile(0.05)]
    summary["tail"] = {"mean_on_worst_5pct_spy_days_bp": float(worst["s"].mean() * 1e4),
                       "mean_other_days_bp": float(joined.drop(worst.index)["s"].mean() * 1e4)}

    regimes = an.regime_table(net, market["^VIX"])
    save(regimes, "vix_regimes", ".4f")
    summary["vix_regimes"] = regimes.to_dict()
    plots.regime_bars(regimes, FIG / "vix_regimes.png")

    # ------------------------------------------------------------------ holding rule (item 7)
    print("\nHolding-rule comparison...")
    hold_variants = {
        "OU: 3 x half-life (primary)": PRIMARY,
        "OU: 2 x half-life": bt.variant(PRIMARY, hold_mult=2.0),
        "OU: 5 x half-life": bt.variant(PRIMARY, hold_mult=5.0),
        "Fixed 30 days": bt.variant(PRIMARY, hold_rule="fixed", fixed_hold=30),
        "No cap (GGR)": bt.variant(PRIMARY, hold_rule="none"),
    }
    hold_rows = {}
    for name, cfg in hold_variants.items():
        rr = res if cfg == PRIMARY else bt.walk_forward(prices, cons, cfg, verbose=False)
        p = perf_row(rr, BASE_COSTS)
        pg = an.performance(rr.daily["gross"])
        hold_rows[name] = {"gross_cagr": pg["cagr"], "net_cagr": p["cagr"],
                           "net_sharpe": p["sharpe_committed"], "t_nw": p["t_stat_nw"],
                           "trades": p["n_trades"], "hit_rate": p["hit_rate"],
                           "avg_days": p["avg_days_held"],
                           "breakeven_bp": an.breakeven_cost(rr.daily, BASE_COSTS.borrow_bps_pa)}
    hold_tab = pd.DataFrame(hold_rows).T
    save(hold_tab, "holding_rules", ".4f")
    summary["holding_rules"] = hold_tab.to_dict(orient="index")

    # ------------------------------------------------------------------ robustness
    if not quick:
        print("\nRobustness grid (one change at a time from the primary design)...")
        grid_cfgs = {
            "Primary": PRIMARY,
            "Top 5 pairs": bt.variant(PRIMARY, n_pairs=5),
            "Top 10 pairs": bt.variant(PRIMARY, n_pairs=10),
            "Top 50 pairs": bt.variant(PRIMARY, n_pairs=50),
            "Entry 1.5 sigma": bt.variant(PRIMARY, entry_z=1.5),
            "Entry 2.5 sigma": bt.variant(PRIMARY, entry_z=2.5),
            "Stop-loss at 3 sigma": bt.variant(PRIMARY, stop_z=3.0),
            "Formation 2 years": bt.variant(PRIMARY, formation_days=504),
            "Distance method (GGR), no cap": bt.variant(PRIMARY, selection="distance", hold_rule="none"),
            "Distance method (GGR), OU cap": bt.variant(PRIMARY, selection="distance"),
        }
        rob = {}
        for name, cfg in grid_cfgs.items():
            print("  ", name)
            rr = res if cfg == PRIMARY else bt.walk_forward(prices, cons, cfg, verbose=False)
            # Align every variant on the primary's sample so the comparison is fair.
            d = rr.daily.loc[rr.daily.index >= res.daily.index[0]]
            tr = rr.trades[rr.trades["entry_date"] >= res.daily.index[0]]
            g = an.performance(d["gross"])
            n = an.performance(an.apply_costs(d, BASE_COSTS), d, tr,
                               tr["gross"] - an.trade_costs(tr, BASE_COSTS))
            rob[name] = {"gross_cagr": g["cagr"], "gross_sharpe": g["sharpe_committed"],
                         "net_cagr": n["cagr"], "net_sharpe": n["sharpe_committed"],
                         "t_nw_net": n["t_stat_nw"], "max_dd_net": n["max_drawdown"],
                         "trades": n["n_trades"], "hit_rate_net": n["hit_rate"],
                         "breakeven_bp": an.breakeven_cost(d, BASE_COSTS.borrow_bps_pa)}
        rob_tab = pd.DataFrame(rob).T
        save(rob_tab, "robustness", ".4f")
        summary["robustness"] = rob_tab.to_dict(orient="index")

    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nHeadline (net of costs):")
    print(perf["Net of costs"].round(4).to_string())
    print(f"\nBreakeven execution cost: {be:.2f} bp per side")
    print(f"Placebo p-values: contrarian {pl['contrarian']['p_value']:.3f}, "
          f"coin flip {pl['coin flip']['p_value']:.3f}")
    print("Done. See results/.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--spec", choices=specmod.SPECS, default="corrected")
    main(quick=ap.parse_args().quick)
