"""
Transaction costs, performance statistics and factor regressions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS = 252


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Costs:
    """
    commission_bps : per side, per leg, as bps of notional traded
    half_spread_bps: half the quoted bid-ask spread, paid on every execution
    borrow_bps_pa  : annual stock-borrow fee on the short leg's notional

    Defaults are for liquid S&P 500 names traded by a small institutional account:
    ~1bp commission, ~2bp half-spread (quoted spreads on large caps are typically 2-5bp),
    and 50bp/yr general-collateral borrow. These are deliberately middle-of-the-road.
    """
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    borrow_bps_pa: float = 50.0

    @property
    def per_side_bps(self) -> float:
        return self.commission_bps + self.half_spread_bps


ZERO = Costs(0.0, 0.0, 0.0)


def apply_costs(daily: pd.DataFrame, costs: Costs) -> pd.Series:
    """Net daily return. Costs are linear in notional, so no re-simulation is needed."""
    trading = daily["traded"] * costs.per_side_bps / 1e4
    borrow = daily["short"] * costs.borrow_bps_pa / 1e4 / TRADING_DAYS
    return daily["gross"] - trading - borrow


def trade_costs(trades: pd.DataFrame, costs: Costs) -> pd.Series:
    return (trades["traded"] * costs.per_side_bps / 1e4
            + trades["short_days"] * costs.borrow_bps_pa / 1e4 / TRADING_DAYS)


def breakeven_cost(daily: pd.DataFrame, borrow_bps_pa: float = 50.0) -> float:
    """
    Per-side execution cost (commission + half-spread, bps of notional) at which the
    strategy's mean net daily return is exactly zero, holding borrow cost fixed.
    Because cost is linear in notional:  gross - c * traded - borrow = 0.
    A negative answer means the strategy loses money before any execution cost.
    """
    borrow = (daily["short"] * borrow_bps_pa / 1e4 / TRADING_DAYS).sum()
    return float((daily["gross"].sum() - borrow) / daily["traded"].sum() * 1e4)


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------
def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def newey_west_t(r: pd.Series, lags: int | None = None) -> float:
    """t-stat on the mean with HAC (Newey-West) standard errors. Pairs returns are
    autocorrelated (positions persist for weeks), so the naive t overstates precision."""
    r = r.dropna()
    if lags is None:
        lags = int(np.floor(4 * (len(r) / 100) ** (2 / 9)))
    res = sm.OLS(r.values, np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def performance(r: pd.Series, daily: pd.DataFrame | None = None,
                trades: pd.DataFrame | None = None, net_trade: pd.Series | None = None) -> dict:
    """
    Headline statistics for a daily return series.

    On the Sharpe ratio. The old script computed mean/std over every day, including the
    many days with no position (return exactly 0). Those zeros drag the standard deviation
    down, so the volatility figure does not describe the risk actually borne while a trade
    is on. Two Sharpe ratios are reported:
      * sharpe_committed : all days. The right number for an investor whose capital is
                           allocated to this strategy full time (idle cash earns 0 here).
      * sharpe_active    : only days with at least one open position, i.e. the risk-return
                           of the strategy while it is actually running.
    Annualised volatility is reported on active days for the same reason.
    """
    r = r.dropna()
    n = len(r)
    years = n / TRADING_DAYS
    wealth = (1 + r).cumprod()
    out = {
        "days": n,
        "total_return": float(wealth.iloc[-1] - 1),
        "cagr": float(wealth.iloc[-1] ** (1 / years) - 1),
        "ann_vol_committed": float(r.std() * np.sqrt(TRADING_DAYS)),
        "sharpe_committed": float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)) if r.std() else np.nan,
        "max_drawdown": max_drawdown(r),
        "t_stat": float(r.mean() / (r.std() / np.sqrt(n))) if r.std() else np.nan,
        "t_stat_nw": newey_west_t(r),
    }
    if daily is not None:
        d = daily.loc[r.index]
        active = d["n_open"] > 0
        ra = r[active]
        out.update({
            "pct_days_invested": float(active.mean()),
            "avg_pairs_open": float(d["n_open"].mean()),
            "ann_vol_active": float(ra.std() * np.sqrt(TRADING_DAYS)),
            "sharpe_active": float(ra.mean() / ra.std() * np.sqrt(TRADING_DAYS)) if len(ra) > 1 else np.nan,
            # Turnover: notional traded per year as a multiple of capital (one-way, both legs)
            "turnover_pa": float(d["traded"].sum() / years),
        })
    if trades is not None and len(trades):
        pnl = net_trade if net_trade is not None else trades["gross"]
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        out.update({
            "n_trades": int(len(trades)),
            "trades_per_year": len(trades) / years,
            "hit_rate": float((pnl > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else np.nan,
            "avg_loss": float(losses.mean()) if len(losses) else np.nan,
            "win_loss_ratio": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) else np.nan,
            "avg_trade": float(pnl.mean()),
            "avg_days_held": float(trades["days"].mean()),
        })
    return out


# ---------------------------------------------------------------------------
# Factor exposure
# ---------------------------------------------------------------------------
def factor_regression(r: pd.Series, factors: pd.DataFrame, cols: list[str],
                      lags: int = 5) -> pd.DataFrame:
    """OLS of daily strategy returns on factor returns, Newey-West standard errors.
    Alpha is annualised (x252). Returns a tidy coefficient table plus R^2 and N."""
    df = pd.concat([r.rename("r"), factors[cols]], axis=1, join="inner").dropna()
    X = sm.add_constant(df[cols])
    res = sm.OLS(df["r"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    tab = pd.DataFrame({"coef": res.params, "t": res.tvalues, "p": res.pvalues})
    tab.loc["const", "coef"] *= TRADING_DAYS
    tab = tab.rename(index={"const": "alpha (ann.)"})
    tab.attrs.update(r2=res.rsquared, n=int(res.nobs))
    return tab


def regime_table(r: pd.Series, vix: pd.Series, bins=(0, 15, 25, np.inf),
                 labels=("Low (<15)", "Medium (15-25)", "High (>25)")) -> pd.DataFrame:
    """Performance by VIX regime, using the PREVIOUS day's VIX close so the regime is
    known before the return is earned."""
    v = vix.shift(1).reindex(r.index)
    regime = pd.cut(v, bins=list(bins), labels=list(labels))
    rows = []
    for lab in labels:
        x = r[regime == lab]
        if len(x) < 2:
            continue
        rows.append({
            "regime": lab, "days": len(x), "share_of_days": len(x) / len(r),
            "ann_return": x.mean() * TRADING_DAYS,
            "ann_vol": x.std() * np.sqrt(TRADING_DAYS),
            "sharpe": x.mean() / x.std() * np.sqrt(TRADING_DAYS) if x.std() else np.nan,
            "t_stat": newey_west_t(x),
        })
    return pd.DataFrame(rows).set_index("regime")


# ---------------------------------------------------------------------------
# Multiple-testing-aware Sharpe ratio
# ---------------------------------------------------------------------------
def deflated_sharpe(r: pd.Series, trial_sharpes_daily, n_trials: int | None = None) -> dict:
    """
    Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014): the probability that the
    true Sharpe ratio is above zero, after allowing for (a) non-normal returns and
    (b) the fact that this is the best of N tried specifications.

    The benchmark SR0 is the expected maximum Sharpe ratio of N trials whose true
    Sharpe is zero, given the observed spread (variance) of the trial Sharpe ratios:
        SR0 = sqrt(V) * [ (1 - g) z(1 - 1/N) + g z(1 - 1/(N e)) ],  g = Euler-Mascheroni
    Then
        DSR = Phi( (SR - SR0) sqrt(T - 1) / sqrt(1 - skew SR + (kurt - 1)/4 SR^2) )
    All Sharpe ratios are per-period (daily), not annualised.
    """
    from scipy.stats import kurtosis, norm, skew

    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    trials = np.asarray(trial_sharpes_daily, dtype=float)
    N = n_trials or len(trials)
    V = trials.var(ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(V) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    dsr = norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)
    psr0 = norm.cdf(sr * np.sqrt(T - 1) / denom)     # probabilistic SR vs zero, no deflation
    return {"sr_daily": float(sr), "sr_annual": float(sr * np.sqrt(TRADING_DAYS)),
            "sr0_annual": float(sr0 * np.sqrt(TRADING_DAYS)), "n_trials": int(N),
            "psr": float(psr0), "dsr": float(dsr)}
