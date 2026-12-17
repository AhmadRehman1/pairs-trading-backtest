"""
Study 3, Part B: the confirmatory forward test (docs/preregistration_study3.md).

    python forward.py update      # freeze any due decisions, rebuild the ledger
    python forward.py status      # print progress toward the evaluation trigger
    python forward.py evaluate    # run the pre-registered tests, only once triggered

Decision dates: the close of 2026-12-31, then every 126 trading days. At each decision the
constituent lists are snapshotted and the selected pairs are frozen with all their
parameters, under results/study3/forward/decisions/<date>/. Commit these files as soon as
they are written: the git history is the proof that selection preceded trading.

Trading prices are rebuilt from each decision day's frozen price level times later
total-return ratios, so Yahoo's retroactive dividend re-adjustment cannot move the
frozen spreads.

--test-root DIR and --first-decision DATE let the machinery be exercised on past dates in a
scratch directory. Such runs are engineering checks, never part of the study.
"""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from pairs import analytics as an
from pairs import backtest as bt
from pairs import data, placebo, universes

ROOT = Path(__file__).resolve().parent
FIRST_DECISION = "2026-12-31"
DEADLINE = "2031-12-31"
# Amended 14 Dec 2026, before the first decision date and before any forward data
# existed: pairs are selected on the Sidak-adjusted pair-level p-value. See
# docs/preregistration_study3.md (Amendment 1) and docs/correction_orientation.md.
STUDY3 = bt.Config(n_pairs=50, fdr_q=0.05, persist_lags=(126, 252), group_by="sector",
                   pair_pvalue="sidak")
HISTORY_START = "2023-06-01"         # enough for 252-day formation + 252-day persistence lag


def paths(root: Path) -> dict:
    base = root / "results" / "study3" / "forward"
    return {"base": base, "decisions": base / "decisions", "ledger": base / "ledger"}


def load_n_star(root: Path) -> int | None:
    # N* comes from the Part A rerun under the amended (corrected) selection rule.
    f = ROOT / "results" / "corrected" / "study3" / "partA" / "summary.json"
    if not f.exists():
        return None
    return json.loads(f.read_text()).get("N_star")


def fresh_prices(tickers: list[str], tag: str) -> pd.DataFrame:
    return data.clean_prices(data.load_prices(tickers, start=HISTORY_START,
                                              name=f"prices_forward_{tag}", refresh=True))


def decision_dates(calendar: pd.DatetimeIndex, first: str) -> list[pd.Timestamp]:
    """First decision = first trading day on or after `first`; then every 126 days."""
    i0 = calendar.searchsorted(pd.Timestamp(first))
    return [calendar[i] for i in range(i0, len(calendar), STUDY3.trading_days)]


# ---------------------------------------------------------------------------
# Freezing a decision
# ---------------------------------------------------------------------------
def freeze_decision(date: pd.Timestamp, prices: pd.DataFrame, cons: pd.DataFrame,
                    out: Path, late_days: int):
    logp = np.log(prices.loc[:date])
    F = STUDY3.formation_days
    form = logp.iloc[-F:][[c for c in cons["yahoo"] if c in logp.columns]]
    form = form.loc[:, form.notna().all()]
    uni = cons[cons["yahoo"].isin(form.columns)]
    history = logp[form.columns]
    top, scr = bt.select_pairs(form, uni, STUDY3, history)
    out.mkdir(parents=True, exist_ok=True)
    cons.to_csv(out / "constituents.csv", index=False)
    if len(top):
        top = top.assign(px_y0=[prices.at[date, y] for y in top["y"]],
                         px_x0=[prices.at[date, x] for x in top["x"]])
    top.to_csv(out / "selections.csv", index=False)
    meta = {"decision_date": str(date.date()), "frozen_at": pd.Timestamp.now("UTC").isoformat(),
            "snapshot_late_trading_days": late_days, "universe_size": int(form.shape[1]),
            **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
               for k, v in scr.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  froze {date.date()}: {len(top)} pairs (universe {form.shape[1]}, "
          f"snapshot {late_days} trading days after decision)")


# ---------------------------------------------------------------------------
# Rebuilding the ledger from frozen decisions
# ---------------------------------------------------------------------------
def rebuild_ledger(P: dict, prices: pd.DataFrame, cons_now: pd.DataFrame):
    costs = universes.cost_map(cons_now)
    trade_rows, daily_frames, path_store = [], [], {}
    dirs = sorted(p for p in P["decisions"].glob("*") if (p / "selections.csv").exists())
    cal = prices.index
    for k, ddir in enumerate(dirs):
        date = pd.Timestamp(ddir.name)
        sel = pd.read_csv(ddir / "selections.csv")
        snap = pd.read_csv(ddir / "constituents.csv", dtype={"cik": str})
        costs.update(universes.cost_map(snap))          # decision-time cost buckets win
        i0 = cal.searchsorted(date)
        t_dates = cal[i0 + 1: i0 + 1 + STUDY3.trading_days]
        if len(t_dates) == 0:
            continue
        window = cal[i0: i0 + 1 + STUDY3.trading_days]  # decision day + trading days
        T = len(window)
        g = np.zeros(T); c = np.zeros(T); n_open = np.zeros(T)
        complete = len(t_dates) == STUDY3.trading_days
        for s, r in sel.iterrows():
            ratio_y = prices.loc[window, r["y"]] / prices.at[date, r["y"]]
            ratio_x = prices.loc[window, r["x"]] / prices.at[date, r["x"]]
            pa = (r["px_y0"] * ratio_y).values
            pb = (r["px_x0"] * ratio_x).values
            mh = bt.max_hold_for(r["half_life"], STUDY3)
            lc = (costs[r["y"]][0], costs[r["x"]][0], costs[r["y"]][1], costs[r["x"]][1])
            # Index 0 of pa/pb is the decision day (the price base). Trading starts on the
            # next day, exactly as in the backtest, so only pa[1:] is simulated.
            gg, tt, ss, oo, trades, cc = bt.trade_pair(pa[1:], pb[1:], r["beta"], r["alpha"],
                                                       r["mu"], r["sigma"], mh, STUDY3,
                                                       leg_costs=lc)
            g[1:] += gg; c[1:] += cc; n_open[1:] += oo
            path_store[(k, s)] = {"pa": pa[1:], "pb": pb[1:], "beta": r["beta"],
                                  "alpha": r["alpha"], "mu": r["mu"], "sigma": r["sigma"],
                                  "z": None, "beta_path": None}
            for t in trades:
                closed = "exit_idx" in t and (complete or t["exit_idx"] < len(t_dates) - 1
                                              or t.get("reason") != "period end")
                trade_rows.append({
                    "decision": str(date.date()), "period": k, "slot": s, "y": r["y"],
                    "x": r["x"], "sector": r["sector"], "beta": t["beta"],
                    "half_life": r["half_life"], "entry_date": t_dates[t["entry_idx"]],
                    "exit_date": t_dates[t["exit_idx"]] if "exit_idx" in t else pd.NaT,
                    "days": t.get("days"), "dir": t["dir"], "reason": t.get("reason"),
                    "gross": t.get("gross"), "cost": t.get("cost"),
                    "net": (t.get("gross") or 0) - (t.get("cost") or 0),
                    "entry_idx": t["entry_idx"], "exit_idx": t.get("exit_idx"),
                    "closed": bool(closed)})
        daily_frames.append(pd.DataFrame({"gross": g[1:] / STUDY3.n_pairs,
                                          "cost": c[1:] / STUDY3.n_pairs,
                                          "n_open": n_open[1:], "period": k}, index=t_dates))
    trades = pd.DataFrame(trade_rows)
    daily = pd.concat(daily_frames) if daily_frames else pd.DataFrame()
    return trades, daily, path_store


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_update(root: Path, first: str):
    P = paths(root)
    P["decisions"].mkdir(parents=True, exist_ok=True)
    P["ledger"].mkdir(parents=True, exist_ok=True)
    cons_now = universes.load_wide_constituents(
        snapshot=f"wide_constituents_{pd.Timestamp.today().date()}.csv", refresh=True)
    prices = fresh_prices(cons_now["yahoo"].tolist(), pd.Timestamp.today().strftime("%Y%m%d"))
    cal = prices.index
    for date in decision_dates(cal, first):
        ddir = P["decisions"] / str(date.date())
        if (ddir / "selections.csv").exists():
            continue
        late = len(cal[cal > date])
        if late > 5:
            print(f"  WARNING: snapshot for {date.date()} taken {late} trading days late; "
                  "recorded in meta.json (deviation from the pre-registration)")
        freeze_decision(date, prices, cons_now, ddir, late)
    trades, daily, _ = rebuild_ledger(P, prices, cons_now)
    trades.to_csv(P["ledger"] / "trades.csv", index=False)
    if len(daily):
        daily.to_csv(P["ledger"] / "daily.csv")
    cmd_status(root, first)


def cmd_status(root: Path, first: str):
    P = paths(root)
    f = P["ledger"] / "trades.csv"
    n_star = load_n_star(root)
    trades = pd.read_csv(f) if f.exists() and f.stat().st_size > 1 else pd.DataFrame()
    closed = int(trades["closed"].sum()) if len(trades) else 0
    decisions = sorted(p.name for p in P["decisions"].glob("*")) if P["decisions"].exists() else []
    status = {"first_decision": first, "decisions_frozen": decisions,
              "closed_trades": closed, "N_star": n_star, "deadline": DEADLINE,
              "evaluation_triggered": bool((n_star and closed >= n_star)
                                           or pd.Timestamp.today() >= pd.Timestamp(DEADLINE)),
              "note": "Interim numbers are descriptive only; no significance decisions before "
                      "the trigger."}
    if len(trades):
        c = trades[trades["closed"]]
        status["descriptive_mean_net_bp"] = float(c["net"].mean() * 1e4) if len(c) else None
    P["base"].mkdir(parents=True, exist_ok=True)
    (P["base"] / "status.json").write_text(json.dumps(status, indent=2, default=str))
    print(json.dumps(status, indent=2, default=str))


def cmd_evaluate(root: Path, first: str, force_test: bool = False):
    P = paths(root)
    if not (P["ledger"] / "trades.csv").exists():
        print(f"No forward ledger yet. The first decision is the close of {first}; "
              "run `python forward.py update` after that date.")
        return
    trades = pd.read_csv(P["ledger"] / "trades.csv", parse_dates=["entry_date", "exit_date"])
    daily = pd.read_csv(P["ledger"] / "daily.csv", index_col=0, parse_dates=True)
    n_star = load_n_star(root)
    closed = trades[trades["closed"]].copy()
    triggered = (n_star and len(closed) >= n_star) or pd.Timestamp.today() >= pd.Timestamp(DEADLINE)
    if not triggered and not force_test:
        print(f"Not triggered: {len(closed)} of {n_star} trades closed, deadline {DEADLINE}. "
              "Refusing to test (pre-registered: no interim significance decisions).")
        return
    n_clusters = closed["period"].nunique()
    if n_clusters >= 2:
        res = sm.OLS(closed["net"].values, np.ones(len(closed))).fit(
            cov_type="cluster", cov_kwds={"groups": closed["period"].values})
        se_type = "clustered by trading window"
    else:   # clustering needs >= 2 clusters; fall back and say so
        res = sm.OLS(closed["net"].values, np.ones(len(closed))).fit()
        se_type = "iid (only one trading window; clustering impossible)"
    t = float(res.tvalues[0])
    out = {"closed_trades": len(closed), "mean_net_bp": float(closed["net"].mean() * 1e4),
           "t": t, "se_type": se_type, "p_one_sided": float(1 - norm.cdf(t)),
           "H3_supported": bool(1 - norm.cdf(t) < 0.05)}
    cons_now = universes.load_wide_constituents()
    prices = fresh_prices(cons_now["yahoo"].tolist(), "eval")
    _, _, path_store = rebuild_ledger(P, prices, cons_now)
    pl = placebo.run_placebo(closed, path_store, closed["cost"], n_iter=5000)
    out["H3b_placebo_percentile"] = pl["contrarian"]["percentile"]
    out["H3b_supported"] = pl["contrarian"]["percentile"] >= 95
    net = daily["gross"] - daily["cost"]
    out["H3c_t_nw"] = an.newey_west_t(net)
    out["H3c_supported"] = out["H3c_t_nw"] >= 2
    (P["base"] / "evaluation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["update", "status", "evaluate"])
    ap.add_argument("--test-root", type=Path, default=None,
                    help="scratch directory for engineering dry runs on past dates")
    ap.add_argument("--first-decision", default=None)
    a = ap.parse_args()
    root = a.test_root or ROOT
    first = a.first_decision or FIRST_DECISION
    if a.test_root is None and first != FIRST_DECISION:
        raise SystemExit("A different first decision date is only allowed with --test-root.")
    {"update": lambda: cmd_update(root, first), "status": lambda: cmd_status(root, first),
     "evaluate": lambda: cmd_evaluate(root, first, force_test=a.test_root is not None)}[a.command]()
