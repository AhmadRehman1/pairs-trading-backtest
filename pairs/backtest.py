"""
Walk-forward pairs trading, after Gatev, Goetzmann and Rouwenhorst (2006).

Timeline (defaults): a 12-month formation window is used to screen and rank pairs and to
estimate every parameter of the trading rule (hedge ratio, spread mean and std, OU
half-life). The selected pairs are then traded over the next 6 months using only those
frozen parameters. The whole window then rolls forward 6 months. So every trading day
belongs to exactly one portfolio, and every trade happens strictly after the data used to
design it.

Accounting conventions
----------------------
* Each portfolio has N slots, one per pair, with 1/N of capital committed to each slot
  whether or not the pair ever trades (GGR's "committed capital" return, the conservative
  choice). Empty slots and idle slots earn zero.
* A trade in pair (A, B) with hedge ratio beta goes long 1/(1+beta) of A and short
  beta/(1+beta) of B (or the reverse), i.e. gross exposure equals slot capital (1x).
  GGR use $1 long and $1 short per $1 of capital, which doubles returns and costs but
  leaves Sharpe ratios, t-statistics and breakeven costs unchanged.
* Positions are bought and held within a trade (no daily rebalancing of leg weights).
* A signal observed at day t's close is acted on at that close and earns from t+1 on:
  P&L on day t comes from the position held at the close of t-1. No lookahead.
* Costs are not applied here. The engine records traded notional and short notional per
  day so that `costs.apply_costs` can price any cost assumption without re-running.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil

import numpy as np
import pandas as pd

from . import stats
from .data import members_at


@dataclass(frozen=True)
class Config:
    formation_days: int = 252
    trading_days: int = 126
    n_pairs: int = 20
    selection: str = "coint"          # "coint" (EG p-value + half-life) or "distance" (GGR SSD)
    pmax: float = 0.05                # EG p-value cut-off for candidate pairs
    hl_min: float = 1.0               # half-life bounds (days) for a usable pair
    hl_max: float = 63.0              # ~ a quarter of formation; must revert within trading
    beta_min: float = 0.25            # hedge-ratio bounds: a near-zero beta means one stock
    beta_max: float = 4.0             # is stationary on its own, which is not a pair trade
    entry_z: float = 2.0
    exit_z: float = 0.0
    stop_z: float | None = None       # adverse |z| stop-loss; None = no stop
    hold_rule: str = "ou"             # "ou": cap at hold_mult x half-life; "fixed"; "none"
    hold_mult: float = 3.0
    fixed_hold: int = 30
    adf_lags: int = 1
    # --- Study 2 options (defaults reproduce Study 1 exactly) ---
    group_by: str = "sector"          # "sector" or "sub_industry": which pairs are tested
    fdr_q: float | None = None        # Benjamini-Hochberg q; candidates must clear it
    persist_lags: tuple = ()          # e.g. (126, 252): also require p<pmax in windows
                                      # ending this many days before the decision date
    hedge: str = "static"             # "static" (formation OLS), "kalman", "kalman_mle"
    kalman_delta: float = 1e-4
    # --- Correction (Dec 2026) ---
    # How a pair's Engle-Granger p-value is formed. EG is run in both orientations
    # (y on x and x on y) and the better one is traded, so the pair has two chances
    # to pass. "sidak" adjusts for that: p_pair = 1 - (1 - min(p_yx, p_xy))^2, and the
    # same adjusted p-values feed the p < pmax cut, the BH/FDR step and the screening
    # counts. "original" reproduces Studies 1-3 as first run: the raw better-orientation
    # p-value is traded at p < pmax, while counts and BH use one fixed (alphabetical)
    # orientation. See docs/correction_orientation.md.
    pair_pvalue: str = "sidak"

    def label(self) -> str:
        return (f"{self.selection} N={self.n_pairs} F={self.formation_days} "
                f"entry={self.entry_z} hold={self.hold_rule}")


@dataclass
class Result:
    config: Config
    daily: pd.DataFrame               # per day: gross, traded, short, n_open, n_slots, period
    trades: pd.DataFrame
    selections: pd.DataFrame
    screening: pd.DataFrame
    pair_paths: dict = field(default_factory=dict)   # used by the placebo test


# ---------------------------------------------------------------------------
# Formation: pick pairs
# ---------------------------------------------------------------------------
def select_pairs(logp: pd.DataFrame, universe: pd.DataFrame, cfg: Config,
                 history: pd.DataFrame | None = None):
    """
    Screen every within-group pair over the formation window and return the top N,
    plus a one-row dict of screening statistics (for the multiple-testing discussion).

    `history` (log prices up to the decision date) is needed only for the persistence
    filter, which re-tests candidates on earlier windows.
    """
    cik = dict(zip(universe["yahoo"], universe["cik"]))
    sector = dict(zip(universe["yahoo"], universe["sector"]))
    cands, n_tests, pvals_fixed, pvals_min = [], 0, [], []

    for sec, grp in universe.groupby(cfg.group_by):
        cols = [t for t in grp["yahoo"] if t in logp.columns]
        if len(cols) < 2:
            continue
        sub = logp[cols]
        if cfg.selection == "coint":
            eg = stats.engle_granger_matrix(sub, lags=cfg.adf_lags)
            eg = eg[[cik[a] != cik[b] for a, b in zip(eg["y"], eg["x"])]].copy()
            eg["key"] = [tuple(sorted(k)) for k in zip(eg["y"], eg["x"])]
            # One p-value per unordered pair, for counts and BH:
            #   fixed: the orientation with y alphabetically first (original spec);
            #   sidak: the better orientation, adjusted for the two looks.
            fixed = eg[eg["y"] < eg["x"]]
            pmin = eg.groupby("key")["pvalue"].min()
            n_tests += len(fixed)
            pvals_fixed.append(fixed["pvalue"].values)
            pvals_min.append(pmin.values)
            # For trading, keep the better-fitting orientation of each pair (among those
            # with a usable hedge ratio).
            eg = eg[(eg["beta"] >= cfg.beta_min) & (eg["beta"] <= cfg.beta_max)]
            eg = eg.sort_values("pvalue").drop_duplicates("key")
            eg["pvalue_raw"] = eg["pvalue"]
            if cfg.pair_pvalue == "sidak":
                eg["pvalue"] = sidak2(eg["pvalue_raw"].values)
            elif cfg.pair_pvalue != "original":
                raise ValueError(f"unknown pair_pvalue {cfg.pair_pvalue!r}")
            eg = eg[eg["pvalue"] < cfg.pmax]
            cands.append(eg.assign(sector=eg["y"].map(sector), group=sec))
        else:
            px = np.exp(sub)
            d = stats.ssd_matrix(px)
            d = d[[cik[a] != cik[b] for a, b in zip(d["y"], d["x"])]]
            n_tests += len(d)
            d["beta"] = 1.0
            # Spread in log *normalised* prices so that a 1:1 hedge is meaningful.
            d["alpha"] = [sub[y].iloc[0] - sub[x].iloc[0] for y, x in zip(d["y"], d["x"])]
            cands.append(d.assign(sector=sec))

    cand = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
    screening = {"n_tests": n_tests}
    if cfg.selection == "coint":
        pfix = np.concatenate(pvals_fixed) if pvals_fixed else np.array([])
        pmin = np.concatenate(pvals_min) if pvals_min else np.array([])
        psid = sidak2(pmin)
        # allp: the per-pair p-values this specification counts and runs BH on.
        allp = psid if cfg.pair_pvalue == "sidak" else pfix
        screening.update({
            "n_p05": int((allp < 0.05).sum()),
            "expected_false_p05": 0.05 * len(allp),
            "n_bh05": stats.benjamini_hochberg(allp, 0.05),
            "n_bonferroni": int((allp < 0.05 / max(len(allp), 1)).sum()),
            # All three per-pair counts, whatever the specification, for comparison.
            "n_p05_fixed": int((pfix < 0.05).sum()),
            "n_p05_best_raw": int((pmin < 0.05).sum()),
            "n_p05_sidak": int((psid < 0.05).sum()),
        })
    if cfg.selection == "coint" and cfg.fdr_q is not None and not cand.empty:
        p_sorted = np.sort(allp[np.isfinite(allp)])
        k = stats.benjamini_hochberg(allp, cfg.fdr_q)
        threshold = p_sorted[k - 1] if k > 0 else -1.0
        cand = cand[cand["pvalue"] <= threshold]
        screening["fdr_threshold"] = threshold
    if cfg.persist_lags and not cand.empty:
        cand = _persistence_filter(cand, history, cfg)
        screening["n_persistent"] = len(cand)
    if cand.empty:
        return cand, screening

    # OU fit on each candidate's formation spread; keep pairs that revert usefully fast.
    rows = []
    for r in cand.itertuples(index=False):
        s = logp[r.y].values - r.beta * logp[r.x].values - r.alpha
        ou = stats.fit_ou(s)
        rows.append({**r._asdict(), "mu": s.mean(), "sigma": s.std(ddof=1),
                     "half_life": ou["half_life"], "ou_b": ou["b"]})
    cand = pd.DataFrame(rows)
    cand = cand[(cand["half_life"] >= cfg.hl_min) & (cand["half_life"] <= cfg.hl_max)]
    if cand.empty:
        return cand, screening

    if cfg.selection == "coint":
        # Rank on both statistical strength and speed of reversion, equally weighted.
        cand["score"] = cand["pvalue"].rank() + cand["half_life"].rank()
    else:
        cand["score"] = cand["ssd"].rank()
    top = cand.sort_values(["score", "half_life"]).head(cfg.n_pairs).reset_index(drop=True)
    screening["n_candidates"] = len(cand)
    return top, screening


def sidak2(p: np.ndarray) -> np.ndarray:
    """Sidak adjustment for the better of two looks: 1 - (1 - p)^2 (= 2p - p^2).
    Exact under independence; its calibration for the two dependent EG orientations is
    checked by simulation in calibration.py (results/corrected/calibration/)."""
    p = np.asarray(p, dtype=float)
    return 1.0 - (1.0 - p) ** 2


def _persistence_filter(cand: pd.DataFrame, history: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Keep candidates that were also cointegrated (same orientation, beta in bounds) in
    each earlier window of `formation_days` ending `lag` days before the decision date."""
    keep = []
    n = len(history)
    for r in cand.itertuples(index=False):
        ok = True
        for lag in cfg.persist_lags:
            end = n - lag
            start = end - cfg.formation_days
            if start < 0:
                ok = False
                break
            w = history.iloc[start:end][[r.y, r.x]]
            if w.isna().any().any():
                ok = False
                break
            eg = stats.engle_granger_matrix(w, lags=cfg.adf_lags)
            e = eg[eg["y"] == r.y].iloc[0]
            if not (e["pvalue"] < cfg.pmax and cfg.beta_min <= e["beta"] <= cfg.beta_max):
                ok = False
                break
        keep.append(ok)
    return cand[np.array(keep, dtype=bool)]


# ---------------------------------------------------------------------------
# Kalman-filtered hedge ratio
# ---------------------------------------------------------------------------
def kalman_hedge(y: np.ndarray, x: np.ndarray, alpha0: float, beta0: float, ve: float,
                 delta: float = 1e-4):
    """
    Random-walk state [beta, alpha] observed through  y_t = beta_t x_t + alpha_t + e_t.
    Returns z_t = forecast error / sqrt(forecast variance) and the updated beta_t,
    both using information up to and including day t (known at day t's close).
    NaN observations skip the update.
    """
    T = len(y)
    theta = np.array([beta0, alpha0], dtype=float)
    P = np.zeros((2, 2))
    Vw = delta / (1 - delta) * np.eye(2)
    z = np.full(T, np.nan)
    betas = np.full(T, np.nan)
    for t in range(T):
        R = P + Vw
        if np.isnan(y[t]) or np.isnan(x[t]):
            P = R
            betas[t] = theta[0]
            continue
        h = np.array([x[t], 1.0])
        yhat = h @ theta
        Q = h @ R @ h + ve
        e = y[t] - yhat
        K = R @ h / Q
        theta = theta + K * e
        P = R - np.outer(K, h) @ R
        z[t] = e / np.sqrt(Q)
        betas[t] = theta[0]
    return z, betas


def kalman_mle(y: np.ndarray, x: np.ndarray, alpha0: float, beta0: float, resid_var: float,
               burn: int = 20):
    """
    Choose (delta, Ve) by Gaussian maximum likelihood of the one-step forecast errors on
    the formation window, over a small grid. Added after Study 2's pre-registered Kalman
    spec (Ve = residual variance) was found to mis-scale the signal; exploratory.
    """
    best, best_ll = None, -np.inf
    for delta in (1e-6, 1e-5, 1e-4, 1e-3):
        for frac in (0.01, 0.03, 0.1, 0.3, 1.0):
            ve = frac * resid_var
            ll = _kalman_loglik(y, x, alpha0, beta0, ve, delta, burn)
            if ll > best_ll:
                best, best_ll = (delta, ve), ll
    return best


def _kalman_loglik(y, x, alpha0, beta0, ve, delta, burn):
    theta = np.array([beta0, alpha0], dtype=float)
    P = np.zeros((2, 2))
    Vw = delta / (1 - delta) * np.eye(2)
    ll = 0.0
    for t in range(len(y)):
        R = P + Vw
        if np.isnan(y[t]) or np.isnan(x[t]):
            P = R
            continue
        h = np.array([x[t], 1.0])
        Q = h @ R @ h + ve
        e = y[t] - h @ theta
        K = R @ h / Q
        theta = theta + K * e
        P = R - np.outer(K, h) @ R
        if t >= burn:
            ll += -0.5 * (np.log(Q) + e * e / Q)
    return ll


# ---------------------------------------------------------------------------
# Trading: one pair through one trading window
# ---------------------------------------------------------------------------
def trade_pair(pa: np.ndarray, pb: np.ndarray, beta: float, alpha: float,
               mu: float, sigma: float, max_hold: int | None, cfg: Config,
               z: np.ndarray | None = None, beta_path: np.ndarray | None = None,
               leg_costs: tuple | None = None):
    """
    Simulate one pair over a trading window.

    pa, pb : adjusted prices over the trading window (may contain NaN after a delisting)
    Returns per-day arrays (gross P&L, traded notional, short notional, open flag) as
    fractions of slot capital, and a list of trade dicts.
    """
    T = len(pa)
    gross = np.zeros(T)
    traded = np.zeros(T)
    short = np.zeros(T)
    is_open = np.zeros(T, dtype=bool)
    cost = np.zeros(T)              # only filled when leg_costs is given (Study 3)
    ca = cb = ba = bb = 0.0
    if leg_costs is not None:        # (side bps A, side bps B, borrow bps/yr A, borrow B)
        ca, cb, ba, bb = (c / 1e4 for c in leg_costs)
    trades = []

    if z is None:
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (np.log(pa) - beta * np.log(pb) - alpha - mu) / sigma
    if beta_path is None:
        beta_path = np.full(T, beta)

    pos, held, blocked = 0, 0, False
    wa = wb = 0.0                 # leg weights at entry (fractions of slot capital)
    ea = eb = np.nan              # entry prices
    e_idx = None

    def leg_values(i):
        return wa * pa[i] / ea, wb * pb[i] / eb

    for i in range(T):
        # 1) P&L for today from yesterday's position
        if pos != 0:
            if np.isnan(pa[i]) or np.isnan(pb[i]):
                # Data gap (e.g. delisting): close at the last valid prices, already
                # marked yesterday. Conservative but unbiased.
                va, vb = leg_values(i - 1)
                traded[i - 1] += abs(va) + abs(vb)
                cost[i - 1] += abs(va) * ca + abs(vb) * cb
                trades[-1].update(exit_idx=i - 1, reason="data gap")
                pos = 0
                continue
            va0, vb0 = leg_values(i - 1)
            va1, vb1 = leg_values(i)
            gross[i] = (va1 - va0) + (vb1 - vb0)
            short[i] = -min(va0, 0) - min(vb0, 0)      # short notional held overnight
            cost[i] += (-min(va0, 0) * ba - min(vb0, 0) * bb) / 252
            held += 1

        if np.isnan(z[i]):
            continue

        # 2) Decide at today's close
        last_day = i == T - 1
        if pos == 0:
            if blocked and abs(z[i]) < 1.0:
                blocked = False
            if not blocked and not last_day and abs(z[i]) > cfg.entry_z:
                pos = -1 if z[i] > 0 else 1         # short the spread when it's rich
                held, e_idx = 0, i
                b = float(np.clip(beta_path[i], cfg.beta_min, cfg.beta_max))
                wa, wb = pos / (1 + b), -pos * b / (1 + b)
                ea, eb = pa[i], pb[i]
                traded[i] += 1.0
                cost[i] += abs(wa) * ca + abs(wb) * cb
                trades.append({"entry_idx": i, "dir": pos, "entry_z": z[i], "beta": b})
        else:
            is_open[i] = True
            reason = None
            if (pos == 1 and z[i] >= -cfg.exit_z) or (pos == -1 and z[i] <= cfg.exit_z):
                reason = "converged"
            elif cfg.stop_z is not None and pos * z[i] < -cfg.stop_z:
                reason = "stop-loss"
            elif max_hold is not None and held >= max_hold:
                reason = "time stop"
            elif last_day:
                reason = "period end"
            if reason:
                va, vb = leg_values(i)
                traded[i] += abs(va) + abs(vb)
                cost[i] += abs(va) * ca + abs(vb) * cb
                trades[-1].update(exit_idx=i, reason=reason)
                pos = 0
                is_open[i] = False
                if reason in ("stop-loss", "time stop"):
                    blocked = True       # wait for the spread to calm before re-entering

    # mark the entry day itself as invested too (capital is committed from that close)
    for t in trades:
        is_open[t["entry_idx"]] = True
        t["gross"] = gross[t["entry_idx"] + 1: t["exit_idx"] + 1].sum()
        t["days"] = t["exit_idx"] - t["entry_idx"]
        t["traded"] = traded[t["entry_idx"]] + (traded[t["exit_idx"]]
                                                 if t["exit_idx"] != t["entry_idx"] else 0)
        t["short_days"] = short[t["entry_idx"] + 1: t["exit_idx"] + 1].sum()
        t["cost"] = cost[t["entry_idx"]: t["exit_idx"] + 1].sum()
    if leg_costs is not None:
        return gross, traded, short, is_open, trades, cost
    return gross, traded, short, is_open, trades


def max_hold_for(half_life: float, cfg: Config) -> int | None:
    if cfg.hold_rule == "ou":
        return max(1, ceil(cfg.hold_mult * half_life))
    if cfg.hold_rule == "fixed":
        return cfg.fixed_hold
    return None


# ---------------------------------------------------------------------------
# Walk-forward driver
# ---------------------------------------------------------------------------
def walk_forward(prices: pd.DataFrame, constituents: pd.DataFrame, cfg: Config,
                 verbose: bool = True, persistence: bool = False,
                 universe_fn=None, start_date: str | None = None,
                 costs: dict | None = None) -> Result:
    """
    costs: optional {ticker: (side bps, borrow bps/yr)}; adds a per-leg "cost" column.
    universe_fn(date) -> constituents rows eligible on that date. Defaults to current
    constituents filtered by date added (Study 1). start_date drops earlier price history.
    """
    if universe_fn is None:
        universe_fn = lambda d: members_at(constituents, d)
    if start_date is not None:
        prices = prices.loc[start_date:]
    prices = prices.sort_index()
    logp_all = np.log(prices)
    dates = prices.index
    F, H = cfg.formation_days, cfg.trading_days

    daily_frames, trade_rows, sel_rows, scr_rows, paths = [], [], [], [], {}
    period = 0
    for start in range(0, len(dates) - F - 1, H):
        f_idx = slice(start, start + F)
        t_idx = slice(start + F, min(start + F + H, len(dates)))
        f_dates, t_dates = dates[f_idx], dates[t_idx]
        if len(t_dates) < 2:
            break
        decision_date = f_dates[-1]

        # Universe: index members as of the decision date with a full formation history.
        uni = universe_fn(decision_date)
        form = logp_all.loc[f_dates, [c for c in uni["yahoo"] if c in logp_all.columns]]
        form = form.loc[:, form.notna().all()]
        uni = uni[uni["yahoo"].isin(form.columns)]

        history = None
        if cfg.persist_lags:
            history = logp_all.iloc[:start + F][form.columns]
        top, scr = select_pairs(form, uni, cfg, history)
        scr.update(period=period, decision_date=decision_date, universe=form.shape[1])

        T = len(t_dates)
        g = np.zeros(T); tr = np.zeros(T); sh = np.zeros(T); n_open = np.zeros(T)
        cc = np.zeros(T)
        pers_p = []
        for k, r in top.iterrows():
            pa = prices.loc[t_dates, r["y"]].values
            pb = prices.loc[t_dates, r["x"]].values
            mh = max_hold_for(r["half_life"], cfg)
            zk = bk = None
            if cfg.hedge in ("kalman", "kalman_mle"):
                ly = logp_all[r["y"]].values[start:start + F + T]
                lx = logp_all[r["x"]].values[start:start + F + T]
                ve = np.var(ly[:F] - r["beta"] * lx[:F] - r["alpha"], ddof=2)
                delta = cfg.kalman_delta
                if cfg.hedge == "kalman_mle":
                    delta, ve = kalman_mle(ly[:F], lx[:F], r["alpha"], r["beta"], ve)
                zz, bb = kalman_hedge(ly, lx, r["alpha"], r["beta"], ve, delta)
                zk, bk = zz[F:], bb[F:]
            lc = None
            if costs is not None:
                lc = (*costs[r["y"]][:1], *costs[r["x"]][:1], costs[r["y"]][1], costs[r["x"]][1])
            out = trade_pair(pa, pb, r["beta"], r["alpha"], r["mu"], r["sigma"], mh, cfg,
                             zk, bk, lc)
            gg, tt, ss, oo, trades = out[:5]
            if costs is not None:
                cc += out[5]
            g += gg; tr += tt; sh += ss; n_open += oo
            paths[(period, k)] = {"pa": pa, "pb": pb, "beta": r["beta"], "alpha": r["alpha"],
                                  "mu": r["mu"], "sigma": r["sigma"], "z": zk,
                                  "beta_path": bk}
            for t in trades:
                trade_rows.append({
                    "period": period, "slot": k, "y": r["y"], "x": r["x"],
                    "sector": r["sector"], "beta": t["beta"], "half_life": r["half_life"],
                    "max_hold": mh, "entry_date": t_dates[t["entry_idx"]],
                    "exit_date": t_dates[t["exit_idx"]], "days": t["days"],
                    "dir": t["dir"], "entry_z": t["entry_z"], "reason": t["reason"],
                    "gross": t["gross"], "traded": t["traded"],
                    "short_days": t["short_days"], "cost": t.get("cost", np.nan),
                    "entry_idx": t["entry_idx"], "exit_idx": t["exit_idx"],
                })
            extra = {}
            if persistence:
                # Out-of-sample diagnostics: does the relationship found in formation
                # still hold during trading? (Not used for trading decisions.)
                lp = logp_all.loc[t_dates, [r["y"], r["x"]]].dropna()
                if len(lp) > 30:
                    oos_spread = lp[r["y"]].values - r["beta"] * lp[r["x"]].values
                    extra["oos_half_life"] = stats.fit_ou(oos_spread)["half_life"]
                    if cfg.selection == "coint":
                        eg = stats.engle_granger_matrix(lp, lags=cfg.adf_lags)
                        extra["oos_pvalue"] = eg.loc[eg["y"] == r["y"], "pvalue"].iloc[0]
                        pers_p.append(extra["oos_pvalue"])
            sel_rows.append({"period": period, "decision_date": decision_date,
                             **r.to_dict(), **extra})

        n_slots = cfg.n_pairs
        daily_frames.append(pd.DataFrame({
            "gross": g / n_slots, "traded": tr / n_slots, "short": sh / n_slots,
            "cost": cc / n_slots,
            "n_open": n_open, "n_selected": len(top), "period": period,
        }, index=t_dates))
        if pers_p:
            scr["persist_p05"] = float(np.mean(np.array(pers_p) < 0.05))
            scr["persist_median_p"] = float(np.median(pers_p))
        scr_rows.append(scr)
        if verbose:
            print(f"  period {period:>2}  {t_dates[0].date()} -> {t_dates[-1].date()}  "
                  f"universe={form.shape[1]:>3}  tests={scr['n_tests']:>5}  "
                  f"selected={len(top):>2}  trades={sum(1 for t in trade_rows if t['period'] == period):>3}")
        period += 1

    return Result(
        config=cfg,
        daily=pd.concat(daily_frames),
        trades=pd.DataFrame(trade_rows),
        selections=pd.DataFrame(sel_rows),
        screening=pd.DataFrame(scr_rows),
        pair_paths=paths,
    )


def variant(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)
