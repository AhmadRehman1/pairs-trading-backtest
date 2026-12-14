"""
Study 3, Part A: historical replication of the frozen Study 3 strategy (NOT confirmatory).

    python research3.py            # add --reuse to skip the walk-forward if cached
    python research3.py --spec original   # see pairs/spec.py

Per docs/preregistration_study3.md, the results are used only to
  1. apply the stop rule (mean net per-trade return <= 0 -> no forward test),
  2. set N*, the number of forward trades needed for 80% power if the true edge is half
     the historical one,
  3. check engineering (trade frequency, cost share, capacity).
Nothing here changes the strategy. Writes results/study3/partA/.
"""

from __future__ import annotations

import json
import pickle
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pairs import analytics as an
from pairs import backtest as bt
from pairs import data, placebo, plots, universes
from pairs import spec as specmod

ROOT = Path(__file__).resolve().parent
SPEC = specmod.from_argv()
OUT = specmod.results_dir(SPEC, "study3") / "partA"
OUT.mkdir(parents=True, exist_ok=True)

# Frozen Study 3 strategy (docs/preregistration_study3.md)
STUDY3 = bt.Config(n_pairs=50, fdr_q=0.05, persist_lags=(126, 252), group_by="sector",
                   pair_pvalue=specmod.pair_pvalue(SPEC))


def clustered_t(x: pd.Series, groups: pd.Series) -> float:
    """t-statistic on the mean of x with standard errors clustered by `groups`."""
    res = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="cluster",
                                                 cov_kwds={"groups": groups.values})
    return float(res.tvalues[0])


def required_trades(mu: float, sd: float) -> int:
    """N* = max(100, ceil(((1.645 + 0.842) sd / (0.5 mu))^2))  (pre-registered)."""
    return max(100, ceil(((1.645 + 0.842) * sd / (0.5 * mu)) ** 2))


def main():
    cons = universes.load_wide_constituents()
    costs = universes.cost_map(cons)
    prices = data.clean_prices(data.load_prices(cons["yahoo"].tolist(), name="prices_wide"))
    print(f"Universe: {len(cons)} instruments; prices for "
          f"{int(prices.notna().any().sum())}")

    cache = ROOT / "data" / f"study3_partA_result{specmod.cache_suffix(SPEC)}.pkl"     # data/ is git-ignored
    if cache.exists() and "--reuse" in sys.argv:
        res = pickle.loads(cache.read_bytes())
    else:
        res = bt.walk_forward(prices, cons, STUDY3, persistence=True,
                              universe_fn=lambda d: cons, costs=costs)
        cache.write_bytes(pickle.dumps(res))
    tr, d = res.trades.copy(), res.daily
    tr["net"] = tr["gross"] - tr["cost"]
    tr["bucket_y"] = tr["y"].map(dict(zip(cons["yahoo"], cons["bucket"])))
    tr["bucket_x"] = tr["x"].map(dict(zip(cons["yahoo"], cons["bucket"])))
    tr.to_csv(OUT / "trades.csv", index=False)
    res.selections.to_csv(OUT / "selections.csv", index=False)
    res.screening.to_csv(OUT / "screening.csv", index=False)

    net_daily = d["gross"] - d["cost"]
    n = len(tr)
    mu_h = float(tr["net"].mean()) if n else float("nan")
    sd_h = float(tr["net"].std()) if n > 1 else float("nan")
    stop = not (n > 1 and mu_h > 0)
    n_star = None if stop else required_trades(mu_h, sd_h)

    years = len(d) / 252
    perf = an.performance(net_daily, d, tr, tr["net"]) if n else an.performance(net_daily, d)
    pl = placebo.run_placebo(tr, res.pair_paths, tr["cost"], n_iter=5000) if n >= 30 else None

    summary = {
        "spec": SPEC,
        "decision": "STOP: no forward test (mu_h <= 0)" if stop else "PROCEED to forward test",
        "trades": n,
        "trades_per_year": n / years,
        "mu_h_net_per_trade": mu_h,
        "sd_h_net_per_trade": sd_h,
        "N_star": n_star,
        "years_to_N_star_at_historical_rate": (n_star / (n / years)) if n_star else None,
        "t_clustered_per_trade": clustered_t(tr["net"], tr["period"]) if n > 2 else None,
        "hit_rate_net": float((tr["net"] > 0).mean()) if n else None,
        "gross_total": float(d["gross"].sum()),
        "cost_total": float(d["cost"].sum()),
        "breakeven_cost_multiple": float(d["gross"].sum() / d["cost"].sum()) if d["cost"].sum() else None,
        "portfolio_net_sharpe": perf["sharpe_committed"],
        "portfolio_t_nw": perf["t_stat_nw"],
        "avg_pairs_open": perf.get("avg_pairs_open"),
        "pairs_selected": len(res.selections),
        "periods": int(res.screening.shape[0]),
        "empty_periods": int((res.screening.get("n_persistent", pd.Series(0)).fillna(0) == 0).sum()),
        "median_tests_per_window": float(res.screening["n_tests"].median()),
        "median_fdr_threshold": float(res.screening["fdr_threshold"].median()) if "fdr_threshold" in res.screening else None,
        "oos_coint_rate": float((res.selections["oos_pvalue"] < 0.05).mean()) if len(res.selections) else None,
        "trades_by_bucket": {f"{a}/{b}": int(v) for (a, b), v in
                             tr.groupby(["bucket_y", "bucket_x"]).size().items()} if n else {},
        "trades_by_group": tr["sector"].value_counts().to_dict() if n else {},
        "placebo_pct_contrarian": pl["contrarian"]["percentile"] if pl else None,
        "placebo_pct_coinflip": pl["coin flip"]["percentile"] if pl else None,
        "placebo_engine_check": pl["engine_check_max_abs_diff"] if pl else None,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    yearly = pd.DataFrame({
        "trades": tr.groupby(tr["entry_date"].dt.year).size() if n else pd.Series(dtype=int),
        "mean_net_bp": tr.groupby(tr["entry_date"].dt.year)["net"].mean() * 1e4 if n else pd.Series(dtype=float),
        "portfolio_net": net_daily.groupby(net_daily.index.year).apply(lambda r: (1 + r).prod() - 1),
    })
    yearly.to_csv(OUT / "yearly.csv")
    (OUT / "yearly.md").write_text(yearly.to_markdown(floatfmt=".4f"))
    scr = res.screening.copy()
    scr["n_selected"] = scr["period"].map(res.selections.groupby("period").size()).fillna(0)
    plots.fdr_squeeze(scr, OUT / "fdr_squeeze.png")
    # Power of the forward test at the deadline, at the historical trade rate
    from scipy.stats import norm as _norm
    n_deadline = (n / years) * 5.0          # Jan 2027 - Dec 2031
    for lab, mu in (("half_edge", 0.5 * mu_h), ("full_edge", mu_h)):
        summary[f"power_at_deadline_{lab}"] = float(
            1 - _norm.cdf(1.645 - mu / sd_h * np.sqrt(n_deadline))) if not stop else None
    summary["expected_trades_by_deadline"] = n_deadline
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if n:
        plots.equity_and_drawdown(d["gross"], net_daily, OUT / "equity.png",
                                  "(bucketed costs)")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("trades_by_bucket", "trades_by_group")}, indent=2, default=str))


if __name__ == "__main__":
    main()
