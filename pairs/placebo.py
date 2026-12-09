"""
Placebo (randomised-entry) test.

Question: does the entry signal add anything, or would trades of the same length in the
same pairs, opened at random times, have done as well?

For every real trade we keep the pair, the trading window and the holding length, and
draw a random entry day inside that window (so that the trade still fits). Two versions:

  * "contrarian": direction is set by the sign of the z-score on the random entry day
                  (short the spread if it is above its formation mean, long if below).
                  This isolates the value of the +/-2 sigma *timing* rule, holding the
                  generic "bet on reversion" idea fixed.
  * "coin flip" : direction is random. This tests whether there is any edge at all.

Each placebo trade is charged the same cost as the real trade it replaces. The statistic
is the mean net return per trade; the real strategy's value is located in the placebo
distribution as a one-sided p-value (share of placebo draws >= the real value).

Buy-and-hold P&L for a trade entered at close e and exited at close x, direction d:
    d * [ (A_x/A_e - 1) - beta (B_x/B_e - 1) ] / (1 + beta)
which is exactly what the backtest engine accumulates day by day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _stack_paths(pair_paths: dict):
    keys = list(pair_paths)
    Tmax = max(len(p["pa"]) for p in pair_paths.values())
    n = len(keys)
    PA = np.full((n, Tmax), np.nan)
    PB = np.full((n, Tmax), np.nan)
    Z = np.full((n, Tmax), np.nan)
    BETA = np.ones((n, Tmax))
    length = np.zeros(n, dtype=int)
    for i, k in enumerate(keys):
        p = pair_paths[k]
        T = len(p["pa"])
        PA[i, :T], PB[i, :T] = p["pa"], p["pb"]
        if p.get("z") is not None:              # Kalman variant: stored signal and hedge
            Z[i, :T] = p["z"]
            BETA[i, :T] = np.clip(np.nan_to_num(p["beta_path"], nan=p["beta"]), 0.25, 4.0)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                Z[i, :T] = (np.log(p["pa"]) - p["beta"] * np.log(p["pb"]) - p["alpha"]
                            - p["mu"]) / p["sigma"]
            BETA[i, :T] = p["beta"]
        length[i] = T
    return {k: i for i, k in enumerate(keys)}, PA, PB, Z, BETA, length


def trade_pnl(PA, PB, BETA, path, e, x, d):
    """Buy-and-hold P&L; the hedge ratio is the one in force on the entry day."""
    with np.errstate(invalid="ignore"):
        ra = PA[path, x] / PA[path, e] - 1
        rb = PB[path, x] / PB[path, e] - 1
    b = BETA[path, e]
    pnl = d * (ra - b * rb) / (1 + b)
    return np.nan_to_num(pnl)


def run_placebo(trades: pd.DataFrame, pair_paths: dict, trade_cost: pd.Series,
                n_iter: int = 5000, seed: int = 42, chunk: int = 500) -> dict:
    rng = np.random.default_rng(seed)
    index, PA, PB, Z, BETA, length = _stack_paths(pair_paths)

    path = np.array([index[(p, s)] for p, s in zip(trades["period"], trades["slot"])])
    L = trades["days"].to_numpy().astype(int)
    cost = trade_cost.to_numpy()

    # Real trades, recomputed with the closed form as a consistency check on the engine.
    real_gross = trade_pnl(PA, PB, BETA, path, trades["entry_idx"].to_numpy(),
                           trades["exit_idx"].to_numpy(), trades["dir"].to_numpy())
    real_net = real_gross - cost
    real_stat = real_net.mean()

    max_start = length[path] - 1 - L               # latest entry such that exit fits
    out = {}
    for mode in ("contrarian", "coin flip"):
        stats, hits = [], []
        for c0 in range(0, n_iter, chunk):
            m = min(chunk, n_iter - c0)
            e = (rng.random((m, len(L))) * (max_start + 1)).astype(int)
            x = e + L
            if mode == "contrarian":
                z = Z[path[None, :], e]
                d = np.where(np.nan_to_num(z) > 0, -1, 1)
            else:
                d = rng.choice([-1, 1], size=(m, len(L)))
            net = trade_pnl(PA, PB, BETA, path[None, :], e, x, d) - cost[None, :]
            stats.append(net.mean(axis=1))
            hits.append((net > 0).mean(axis=1))
        stats = np.concatenate(stats)
        out[mode] = {
            "dist": stats,
            "hit_dist": np.concatenate(hits),
            "p_value": float((stats >= real_stat).mean()),
            "percentile": float((stats < real_stat).mean() * 100),
            "mean": float(stats.mean()),
            "std": float(stats.std()),
        }
    out["real_stat"] = float(real_stat)
    out["real_hit"] = float((real_net > 0).mean())
    out["engine_check_max_abs_diff"] = float(np.max(np.abs(real_gross - trades["gross"].to_numpy())))
    return out
