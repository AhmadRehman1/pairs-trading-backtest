"""
Calibration of the pair-level Engle-Granger p-value (correction, December 2026).

The selection step runs Engle-Granger in both orientations of a pair (y on x and x on y)
and trades the better one. Under the null of no cointegration, the better-orientation
p-value is not uniform: it passes p < 0.05 more often than 5% of the time. The
correction uses the Sidak adjustment for two looks,

    p_pair = 1 - (1 - min(p_yx, p_xy))^2,

which is exact if the two p-values are independent. They are not (both come from the
same two series), so this script checks by simulation how the adjusted p-value behaves
under several null data-generating processes, and how much power it costs under
cointegrated alternatives.

    python calibration.py            # 50,000 pairs per DGP (about 3 minutes)
    python calibration.py --n 2000   # quick check

Writes results/corrected/calibration/ (calibration.csv/.md, null_cdf.csv, summary.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pairs import stats
from pairs.backtest import sidak2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "corrected" / "calibration"
ALPHAS = (0.01, 0.05, 0.10)


# ---------------------------------------------------------------------------
# Engle-Granger on many independent pairs at once, both orientations
# ---------------------------------------------------------------------------
def eg_columns(Y: np.ndarray, X: np.ndarray, lags: int = 1) -> np.ndarray:
    """EG p-value of y_i on x_i for every column i (same test as stats.engle_granger_matrix)."""
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    beta = (Xc * Yc).sum(0) / (Xc ** 2).sum(0)
    E = Yc - beta * Xc
    return stats.fast_mackinnonp(stats._adf_tstat_columns(E, lags=lags))


def both_orientations(A: np.ndarray, B: np.ndarray, lags: int = 1):
    """Return (p_fixed, p_other): A on B, and B on A."""
    return eg_columns(A, B, lags), eg_columns(B, A, lags)


# ---------------------------------------------------------------------------
# Data-generating processes: each returns two (T, n) arrays of log prices
# ---------------------------------------------------------------------------
def _rw(eps, drift=0.0):
    return np.cumsum(eps + drift, axis=0)


def _garch(rng, T, n, omega=0.05, a=0.08, b=0.9):
    """Unit-variance GARCH(1,1) innovations (vol clustering)."""
    h = np.full(n, omega / (1 - a - b))
    out = np.empty((T, n))
    for t in range(T):
        z = rng.standard_normal(n)
        out[t] = np.sqrt(h) * z
        h = omega + a * out[t] ** 2 + b * h
    return out


def _ar_diff(rng, T, n, phi):
    """Random walk whose daily changes follow an AR(1) with coefficient phi."""
    e = rng.standard_normal((T + 50, n))
    d = np.zeros_like(e)
    for t in range(1, len(e)):
        d[t] = phi * d[t - 1] + e[t]
    return d[50:]


def _correlated(rng, T, n, rho):
    """Pairs of random walks whose increments have correlation rho (a common factor),
    as for two stocks in the same sector. Still no cointegration."""
    f = rng.standard_normal((T, n))
    a = np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal((T, n))
    b = np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.standard_normal((T, n))
    return a, b


def _coint(rng, T, n, half_life, rho=0.5, beta=0.8, spread_sd=0.6):
    """Alternative: log A = beta log B + OU spread. Increment sd 1 for B; the spread's
    shock sd is spread_sd. Used to measure the power the adjustment costs."""
    phi = 0.5 ** (1 / half_life)
    b = _rw(rng.standard_normal((T, n)))
    s = np.zeros((T, n))
    u = rng.standard_normal((T, n)) * spread_sd
    for t in range(1, T):
        s[t] = phi * s[t - 1] + u[t]
    return beta * b + s, b


def dgps(T: int):
    sd = 0.015
    return {
        # --- null: no cointegration ---
        "N1 independent random walks": lambda r, n: (_rw(r.standard_normal((T, n))),
                                                     _rw(r.standard_normal((T, n)))),
        "N2 correlated increments, rho=0.5": lambda r, n: tuple(map(_rw, _correlated(r, T, n, 0.5))),
        "N3 correlated increments, rho=0.9": lambda r, n: tuple(map(_rw, _correlated(r, T, n, 0.9))),
        "N4 unequal volatility (3:1)": lambda r, n: (_rw(3 * r.standard_normal((T, n))),
                                                     _rw(r.standard_normal((T, n)))),
        "N5 drifts (+0.10, -0.05 %/day)": lambda r, n: (_rw(sd * r.standard_normal((T, n)), 0.001),
                                                        _rw(sd * r.standard_normal((T, n)), -0.0005)),
        "N6 fat tails, t(3) increments": lambda r, n: (_rw(r.standard_t(3, (T, n))),
                                                       _rw(r.standard_t(3, (T, n)))),
        "N7 GARCH(1,1) increments": lambda r, n: (_rw(_garch(r, T, n)), _rw(_garch(r, T, n))),
        "N8 AR(1) increments, phi=+0.3": lambda r, n: (_rw(_ar_diff(r, T, n, 0.3)),
                                                       _rw(_ar_diff(r, T, n, 0.3))),
        "N9 AR(1) increments, phi=-0.3": lambda r, n: (_rw(_ar_diff(r, T, n, -0.3)),
                                                       _rw(_ar_diff(r, T, n, -0.3))),
        "N10 rho=0.9 + GARCH + unequal vol": lambda r, n: _n10(r, T, n),
        # --- alternatives: cointegrated, to measure power ---
        "A1 cointegrated, half-life 10d": lambda r, n: _coint(r, T, n, 10),
        "A2 cointegrated, half-life 30d": lambda r, n: _coint(r, T, n, 30),
    }


def _n10(r, T, n):
    g1, g2, g3 = _garch(r, T, n), _garch(r, T, n), _garch(r, T, n)
    a = np.sqrt(0.9) * g1 + np.sqrt(0.1) * g2
    b = np.sqrt(0.9) * g1 + np.sqrt(0.1) * g3
    return _rw(2 * a), _rw(b)


# ---------------------------------------------------------------------------
def run(n: int, T: int, seed: int, batch: int = 5000):
    rows, cdf = {}, {}
    grid = np.linspace(0, 0.2, 201)
    for k, (name, gen) in enumerate(dgps(T).items()):
        rng = np.random.default_rng([seed, T, k])
        pf, po = [], []
        done = 0
        while done < n:
            m = min(batch, n - done)
            A, B = gen(rng, m)
            a, b = both_orientations(A, B)
            pf.append(a); po.append(b)
            done += m
        pf, po = np.concatenate(pf), np.concatenate(po)
        ok = np.isfinite(pf) & np.isfinite(po)
        pf, po = pf[ok], po[ok]
        pmin = np.minimum(pf, po)
        psid = sidak2(pmin)
        row = {"n_pairs": int(ok.sum()), "T": T,
               "corr_orientations": float(np.corrcoef(pf, po)[0, 1])}
        for a in ALPHAS:
            tag = f"{a:.2f}"
            row[f"fixed@{tag}"] = float((pf < a).mean())
            row[f"best_raw@{tag}"] = float((pmin < a).mean())
            row[f"sidak@{tag}"] = float((psid < a).mean())
            row[f"bonferroni@{tag}"] = float((np.minimum(2 * pmin, 1) < a).mean())
        # The raw better-orientation cut-off that would give exactly 5% under this DGP,
        # versus the Sidak cut-off 1 - sqrt(0.95) = 0.02532.
        row["exact_5pct_cutoff_best_raw"] = float(np.quantile(pmin, 0.05))
        rows[name] = row
        if name.startswith("N"):
            cdf[name] = [(psid <= g).mean() for g in grid]
        print(f"{name:<38} corr={row['corr_orientations']:.2f}  "
              f"fixed={row['fixed@0.05']:.4f}  best={row['best_raw@0.05']:.4f}  "
              f"sidak={row['sidak@0.05']:.4f}  bonf={row['bonferroni@0.05']:.4f}")
    return pd.DataFrame(rows).T, pd.DataFrame(cdf, index=grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = []
    for T in (252, 504):            # 12-month formation (primary) and 2-year robustness
        print(f"\nT = {T}")
        tab, cdf = run(args.n, T, args.seed)
        tab.index = [f"{i} (T={T})" for i in tab.index]
        tabs.append(tab)
        if T == 252:
            cdf.to_csv(OUT / "null_cdf.csv", index_label="p")
    tab = pd.concat(tabs)
    tab.to_csv(OUT / "calibration.csv")
    cols = ["corr_orientations"] + [f"{m}@0.05" for m in ("fixed", "best_raw", "sidak", "bonferroni")] \
        + ["sidak@0.01", "sidak@0.10", "exact_5pct_cutoff_best_raw"]
    (OUT / "calibration.md").write_text(tab[cols].astype(float).to_markdown(floatfmt=".4f"))
    null = tab[[i.startswith("N") for i in tab.index]]
    se = np.sqrt(0.05 * 0.95 / args.n)
    summary = {
        "n_pairs_per_dgp": args.n, "mc_se_at_5pct": se,
        "sidak_5pct_range_null": [float(null["sidak@0.05"].min()), float(null["sidak@0.05"].max())],
        "best_raw_5pct_range_null": [float(null["best_raw@0.05"].min()), float(null["best_raw@0.05"].max())],
        "fixed_5pct_range_null": [float(null["fixed@0.05"].min()), float(null["fixed@0.05"].max())],
        # Sidak minus the single fixed-orientation test, per null DGP: <= 0 means the
        # adjustment removes the extra look completely (relative to EG's own size).
        "sidak_minus_fixed_at_5pct": {k: float(v) for k, v in
                                      (null["sidak@0.05"] - null["fixed@0.05"]).items()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
