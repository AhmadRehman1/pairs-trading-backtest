"""
Statistical building blocks: a vectorised Engle-Granger cointegration screen,
an Ornstein-Uhlenbeck (OU) fit, and the distance (sum of squared deviations) metric
used by Gatev, Goetzmann and Rouwenhorst (2006).

Why vectorised: a single formation window has roughly 10,000 within-sector pairs, and
the walk-forward design re-screens every six months. statsmodels' `coint` takes a few
milliseconds per call with lag selection, which is fine once but slow 30+ times over.
The version here runs the same two-step test (OLS hedge regression, then an ADF test on
the residual, with MacKinnon p-values) in batched numpy. tests/test_stats.py checks it
against statsmodels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.adfvalues import mackinnonp


# ---------------------------------------------------------------------------
# Engle-Granger, many pairs at once
# ---------------------------------------------------------------------------
def _adf_tstat_columns(E: np.ndarray, lags: int = 1) -> np.ndarray:
    """
    ADF t-statistic (fixed lag order, no constant) for every column of E.

    Regression per column:  dE_t = g * E_{t-1} + sum_k phi_k dE_{t-k} + u_t
    No constant because E holds OLS residuals, which are mean zero by construction
    (this matches statsmodels' `coint`).
    Returns the t-stat on g. Solved with batched normal equations.
    """
    T, m = E.shape
    dE = np.diff(E, axis=0)                       # (T-1, m)
    y = dE[lags:]                                 # (n, m)
    n = y.shape[0]
    regs = [E[lags:-1]]                           # lagged level
    for k in range(1, lags + 1):
        regs.append(dE[lags - k:-k])              # lagged differences
    X = np.stack(regs, axis=2)                    # (n, m, p)
    p = X.shape[2]
    XtX = np.einsum("nmi,nmj->mij", X, X)         # (m, p, p)
    Xty = np.einsum("nmi,nm->mi", X, y)           # (m, p)
    # Degenerate columns (a constant series, or two identical series) make XtX singular.
    # They carry no information about cointegration: return NaN for them, not a crash.
    det = np.linalg.det(XtX)
    bad = ~np.isfinite(det) | (np.abs(det) < 1e-20)
    if bad.any():
        XtX = XtX.copy()
        XtX[bad] = np.eye(p)
    XtX_inv = np.linalg.inv(XtX)
    b = np.einsum("mij,mj->mi", XtX_inv, Xty)     # (m, p)
    resid = y - np.einsum("nmi,mi->nm", X, b)
    s2 = (resid ** 2).sum(axis=0) / (n - p)
    se_g = np.sqrt(s2 * XtX_inv[:, 0, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        t = b[:, 0] / se_g
    t[bad] = np.nan
    return t


def engle_granger_matrix(logp: pd.DataFrame, lags: int = 1) -> pd.DataFrame:
    """
    Run Engle-Granger for every ordered pair (y, x) of columns in `logp`.

    For each x, regress every other column y on [1, x] by OLS, take the residual, and
    ADF-test it. Returns a long DataFrame with one row per ordered pair:
        y, x, alpha, beta, tstat, pvalue
    p-values use MacKinnon (2010) asymptotic surfaces for N=2 variables, which is
    exactly what statsmodels.tsa.stattools.coint does.
    """
    cols = list(logp.columns)
    X = logp.values
    T, n = X.shape
    Xc = X - X.mean(axis=0)
    var = (Xc ** 2).sum(axis=0)
    rows = []
    for j in range(n):
        beta = (Xc * Xc[:, [j]]).sum(axis=0) / var[j]                  # beta of y_i on x_j
        alpha = X.mean(axis=0) - beta * X[:, j].mean()
        E = X - alpha - np.outer(X[:, j], beta)                         # residuals, (T, n)
        mask = np.arange(n) != j
        t = _adf_tstat_columns(E[:, mask], lags=lags)
        for i, ti, a, b in zip(np.flatnonzero(mask), t, alpha[mask], beta[mask]):
            rows.append((cols[i], cols[j], a, b, ti))
    out = pd.DataFrame(rows, columns=["y", "x", "alpha", "beta", "tstat"])
    out["pvalue"] = fast_mackinnonp(out["tstat"].values)
    return out


_GRID = np.linspace(-15, 5, 40001)
_GRID_P = None


def fast_mackinnonp(tstats: np.ndarray) -> np.ndarray:
    """MacKinnon p-values (constant, N=2) by interpolation on a fine precomputed grid of
    statsmodels' own values. Agrees with mackinnonp to < 1e-6 (tested); ~100x faster,
    which matters once a window holds 100,000+ tests (Study 3)."""
    global _GRID_P
    if _GRID_P is None:
        _GRID_P = np.array([mackinnonp(t, regression="c", N=2) for t in _GRID])
    t = np.clip(np.asarray(tstats, dtype=float), _GRID[0], _GRID[-1])
    return np.interp(t, _GRID, _GRID_P)


# ---------------------------------------------------------------------------
# Ornstein-Uhlenbeck
# ---------------------------------------------------------------------------
def fit_ou(spread: np.ndarray | pd.Series) -> dict:
    """
    Fit a discretely sampled OU process  ds = theta (mu - s) dt + sigma dW
    via its exact AR(1) representation  s_t = a + b s_{t-1} + e_t,  with dt = 1 day:

        b      = exp(-theta)          ->  theta     = -ln(b)
        a      = mu (1 - b)           ->  mu        = a / (1 - b)
        Var(e) = sigma^2 (1 - b^2) / (2 theta)
        half-life = ln(2) / theta     (days for an expected deviation to halve)
        sigma_eq  = sqrt(Var(e) / (1 - b^2))   (stationary std of the spread)

    If b >= 1 the spread is not mean-reverting and half-life is returned as inf.
    """
    s = np.asarray(spread, dtype=float)
    s = s[~np.isnan(s)]
    x, y = s[:-1], s[1:]
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    a = ym - b * xm
    resid = y - a - b * x
    var_e = resid.var(ddof=2)
    if b <= 0 or b >= 1:
        return {"b": b, "theta": np.nan, "mu": np.nan, "half_life": np.inf,
                "sigma_eq": np.nan, "sigma_e": np.sqrt(var_e)}
    theta = -np.log(b)
    return {
        "b": b,
        "theta": theta,
        "mu": a / (1 - b),
        "half_life": np.log(2) / theta,
        "sigma_eq": np.sqrt(var_e / (1 - b ** 2)),
        "sigma_e": np.sqrt(var_e),
    }


# ---------------------------------------------------------------------------
# Distance method (GGR 2006)
# ---------------------------------------------------------------------------
def ssd_matrix(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Sum of squared deviations between normalised cumulative-return price paths, for
    every unordered pair. GGR scale each price series to 1 at the start of formation
    and pick the pairs whose paths are closest.
    """
    norm = prices / prices.iloc[0]
    V = norm.values
    sq = (V ** 2).sum(axis=0)
    ssd = sq[:, None] + sq[None, :] - 2 * V.T @ V
    cols = list(prices.columns)
    iu = np.triu_indices(len(cols), k=1)
    return pd.DataFrame({"y": np.array(cols)[iu[0]], "x": np.array(cols)[iu[1]],
                         "ssd": ssd[iu]})


def benjamini_hochberg(pvalues: np.ndarray, q: float = 0.05) -> int:
    """Number of discoveries at false discovery rate q (Benjamini-Hochberg, 1995)."""
    p = np.sort(np.asarray(pvalues, dtype=float))
    p = p[np.isfinite(p)]
    m = len(p)
    if m == 0:
        return 0
    below = p <= q * np.arange(1, m + 1) / m
    return int(np.max(np.flatnonzero(below)) + 1) if below.any() else 0
