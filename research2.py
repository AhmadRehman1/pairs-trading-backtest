"""
Study 2: pre-registered tests of fixes to the selection step, a Kalman hedge, a
point-in-time universe and an ETF universe. See docs/preregistration_study2.md.

    python research2.py            # needs research.py to have been run first (Study 1 trials)
    python research2.py --spec original   # see pairs/spec.py

Writes results/study2/ (tables, figures, summary.json).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pairs import analytics as an
from pairs import backtest as bt
from pairs import data, placebo, universes
from pairs import plots
from pairs import spec as specmod

ROOT = Path(__file__).resolve().parent
SPEC = specmod.from_argv()
OUT = specmod.results_dir(SPEC, "study2")
S1 = specmod.results_dir(SPEC, "study1")
TAB, FIG = OUT / "tables", OUT / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PRIMARY = bt.Config(pair_pvalue=specmod.pair_pvalue(SPEC))   # Study 1 primary specification
COSTS = an.Costs(1.0, 2.0, 50.0)
N_PLACEBO = 5000

VARIANTS = {
    "V1 Sub-industry": dict(cfg=bt.variant(PRIMARY, group_by="sub_industry")),
    "V2 Persistence": dict(cfg=bt.variant(PRIMARY, persist_lags=(126, 252))),
    "V3 FDR": dict(cfg=bt.variant(PRIMARY, fdr_q=0.05)),
    "V4 Sub-industry + persistence": dict(cfg=bt.variant(PRIMARY, group_by="sub_industry",
                                                         persist_lags=(126, 252))),
    "V5 Kalman hedge": dict(cfg=bt.variant(PRIMARY, hedge="kalman")),
    "V6 Point-in-time universe": dict(cfg=PRIMARY, universe="pit"),
    "V7 ETFs": dict(cfg=PRIMARY, universe="etf"),
    "V7b ETFs + persistence": dict(cfg=bt.variant(PRIMARY, persist_lags=(126, 252)),
                                   universe="etf"),
}
# Added after results were seen (see note): the pre-registered Kalman spec set the
# observation variance to the spread's level variance, so standardised forecast errors
# almost never reached 2. Reported separately, never counted as a pre-registered pass,
# but included in the trial count for every deflated Sharpe ratio.
EXPLORATORY = {
    "X1 Kalman, MLE-tuned (exploratory)": dict(cfg=bt.variant(PRIMARY, hedge="kalman_mle")),
}


def save(df, name, fmt=".4f"):
    df.to_csv(TAB / f"{name}.csv")
    (TAB / f"{name}.md").write_text(df.to_markdown(floatfmt=fmt))


def study1_trial_sharpes() -> dict:
    """Daily net Sharpe ratios of the 14 Study 1 specifications (trials for the DSR)."""
    t1 = S1 / "tables"
    hold = pd.read_csv(t1 / "holding_rules.csv", index_col=0)["net_sharpe"]
    rob = pd.read_csv(t1 / "robustness.csv", index_col=0)["net_sharpe"]
    s = {f"S1 {k}": v for k, v in rob.items()}
    s.update({f"S1 hold: {k}": v for k, v in hold.items() if "primary" not in k})
    return {k: v / np.sqrt(252) for k, v in s.items()}


def main():
    print("Loading data...")
    cons = data.load_constituents()
    px_eq = data.clean_prices(data.load_prices(cons["yahoo"].tolist()))
    pit_cons, pit_hist, pit_report = universes.build_pit_universe()
    px_former = data.clean_prices(data.load_prices(
        [t for t in pit_cons.loc[pit_cons["source"] == "former", "yahoo"]],
        name="prices_former"))
    px_pit = px_eq.join(px_former, how="left")
    etf_cons, px_etf = universes.build_etf_universe()
    px_etf = data.clean_prices(px_etf)

    # PIT coverage: share of true index members in each universe, at each decision date
    dates = pd.date_range("2010-12-31", "2026-12-01", freq="YE")
    cov_pit = universes.pit_coverage(pit_cons, pit_hist, dates)
    cov_cur = universes.pit_coverage(pit_cons[pit_cons["source"] == "current"], pit_hist, dates)
    coverage = pd.DataFrame({"members": cov_pit["members"].values,
                             "current_only": cov_cur["coverage"].values,
                             "point_in_time": cov_pit["coverage"].values},
                            index=cov_pit["date"].dt.year)
    save(coverage, "pit_coverage", ".3f")
    save(pit_report["status"].value_counts().to_frame("tickers"), "pit_former_members", ".0f")

    results, rows, oos = {}, {}, {}
    for name, spec in {**VARIANTS, **EXPLORATORY}.items():
        print(f"\n{name}")
        cfg, uni = spec["cfg"], spec.get("universe")
        if uni == "pit":
            res = bt.walk_forward(px_pit, pit_cons, cfg, persistence=True, verbose=False,
                                  universe_fn=lambda d: universes.pit_members_at(pit_cons, pit_hist, d))
        elif uni == "etf":
            res = bt.walk_forward(px_etf, etf_cons, cfg, persistence=True, verbose=False,
                                  universe_fn=lambda d: etf_cons)
        else:
            res = bt.walk_forward(px_eq, cons, cfg, persistence=True, verbose=False)
        results[name] = res
        d = res.daily
        net = an.apply_costs(d, COSTS)
        tr = res.trades
        if len(tr):
            tcost = an.trade_costs(tr, COSTS)
            pn = an.performance(net, d, tr, tr["gross"] - tcost)
        else:
            tcost = pd.Series(dtype=float)
            pn = an.performance(net, d)
        pg = an.performance(d["gross"])
        sel = res.selections
        row = {
            "start": str(d.index[0].date()),
            "gross_sharpe": pg["sharpe_committed"], "net_sharpe": pn["sharpe_committed"],
            "net_cagr": pn["cagr"], "t_nw_net": pn["t_stat_nw"],
            "max_dd_net": pn["max_drawdown"], "trades": pn.get("n_trades", 0),
            "hit_rate_net": pn.get("hit_rate", np.nan),
            "avg_pairs_open": pn.get("avg_pairs_open", np.nan),
            "breakeven_bp": an.breakeven_cost(d, COSTS.borrow_bps_pa) if d["traded"].sum() else np.nan,
            "pairs_selected": len(sel),
            "empty_periods": int((res.screening.get("n_candidates", pd.Series(0)).fillna(0) == 0).sum()
                                 if "n_candidates" in res.screening else len(res.screening)),
            "oos_coint_rate": float((sel["oos_pvalue"] < 0.05).mean()) if "oos_pvalue" in sel and len(sel) else np.nan,
            "formation_hl": float(sel["half_life"].median()) if len(sel) else np.nan,
            "oos_hl": float(sel["oos_half_life"].replace(np.inf, np.nan).median()) if len(sel) else np.nan,
        }
        if len(tr) >= 30:
            pl = placebo.run_placebo(tr, res.pair_paths, tcost, n_iter=N_PLACEBO)
            row["placebo_pct_contrarian"] = pl["contrarian"]["percentile"]
            row["placebo_pct_coinflip"] = pl["coin flip"]["percentile"]
            row["placebo_check"] = pl["engine_check_max_abs_diff"]
        rows[name] = row
        oos[name] = net
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    tab = pd.DataFrame(rows).T

    # Deflated Sharpe: all Study 1 and Study 2 specifications are trials.
    s1 = study1_trial_sharpes()
    s2 = {k: oos[k].mean() / oos[k].std() for k in oos}
    trials = list(s1.values()) + list(s2.values())
    dsr = {k: an.deflated_sharpe(oos[k], trials) for k in oos}
    tab["psr"] = [dsr[k]["psr"] for k in tab.index]
    tab["dsr"] = [dsr[k]["dsr"] for k in tab.index]
    tab["pre_registered"] = [k in VARIANTS for k in tab.index]
    tab["passes"] = ((tab["t_nw_net"].astype(float) >= 2) & (tab["dsr"] >= 0.95)
                     & tab["pre_registered"])
    save(tab, "variants")
    sr0 = next(iter(dsr.values()))["sr0_annual"]

    # Reference row: Study 1 primary, same accounting
    p1 = pd.read_csv(S1 / "tables" / "robustness.csv", index_col=0).loc["Primary"]

    # Factor and regime checks on the ETF variant (different asset class, worth checking)
    market = data.load_market()
    ff = data.load_ff_factors()
    etf_net = oos["V7 ETFs"]
    reg = an.factor_regression(etf_net, ff, ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"])
    save(reg, "regression_ff6_etf")
    reg_regime = an.regime_table(etf_net, market["^VIX"])
    save(reg_regime, "vix_regimes_etf")

    # Yearly net returns per variant
    yearly = pd.DataFrame({k: v.groupby(v.index.year).apply(lambda r: (1 + r).prod() - 1)
                           for k, v in oos.items()})
    save(yearly, "yearly_net")

    # Figures
    plots.variant_sharpes(tab, p1, sr0, FIG / "variant_sharpes.png")
    plots.persistence_bars(tab, FIG / "persistence.png")
    plots.variant_equity({k: oos[k] for k in ["V3 FDR", "X1 Kalman, MLE-tuned (exploratory)",
                                              "V7 ETFs", "V7b ETFs + persistence"]},
                         FIG / "variant_equity.png")

    # Exploratory: sub-periods, to see whether any edge is stable or decaying
    sub = {}
    for k, r in oos.items():
        for lab, (a_, b_) in {"2002-2010": ("2002", "2010"), "2011-2018": ("2011", "2018"),
                              "2019-2026": ("2019", "2026")}.items():
            x = r.loc[a_:b_]
            if len(x) > 250:
                sub.setdefault(k, {})[f"{lab} Sharpe"] = x.mean() / x.std() * np.sqrt(252)
                sub[k][f"{lab} t"] = an.newey_west_t(x)
    save(pd.DataFrame(sub).T, "subperiods")
    plots.pit_coverage_chart(coverage, FIG / "pit_coverage.png")

    summary = {"spec": SPEC, "variants": tab.to_dict(orient="index"), "sr0_annual": sr0,
               "n_trials": len(trials), "study1_trials": s1,
               "pit_coverage": coverage.to_dict(orient="index"),
               "pit_former": pit_report["status"].value_counts().to_dict(),
               "etf_regression": reg.to_dict(), "etf_regression_r2": reg.attrs["r2"],
               "etf_regimes": reg_regime.to_dict()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n", tab[["net_sharpe", "t_nw_net", "dsr", "passes", "oos_coint_rate"]].round(3))
    print(f"\nSR0 (expected best of {len(trials)} null trials, annualised): {sr0:.3f}")


if __name__ == "__main__":
    main()
