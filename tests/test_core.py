"""
Sanity tests for the research engine. Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import coint

from pairs import analytics as an
from pairs import backtest as bt
from pairs import placebo, stats


def simulate_pair(T=400, beta=0.8, theta=0.15, sd=0.01, seed=0):
    """Cointegrated pair: log B is a random walk, log A = beta log B + OU spread."""
    rng = np.random.default_rng(seed)
    lb = np.cumsum(rng.normal(0, 0.012, T)) + np.log(50)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = s[t - 1] - theta * s[t - 1] + rng.normal(0, sd)
    la = beta * lb + s + 0.3
    return np.exp(la), np.exp(lb), s


def test_engle_granger_matches_statsmodels():
    pa, pb, _ = simulate_pair(seed=1)
    rng = np.random.default_rng(2)
    pc = np.exp(np.cumsum(rng.normal(0, 0.01, len(pa))) + 3)
    lp = pd.DataFrame({"A": np.log(pa), "B": np.log(pb), "C": np.log(pc)})
    eg = stats.engle_granger_matrix(lp, lags=1)
    for r in eg.itertuples():
        t_sm, p_sm, _ = coint(lp[r.y], lp[r.x], maxlag=1, autolag=None)
        assert r.tstat == pytest.approx(t_sm, rel=1e-8)
        assert r.pvalue == pytest.approx(p_sm, rel=1e-6)


def test_ou_recovers_half_life():
    theta = 0.1
    _, _, s = simulate_pair(T=20000, theta=theta, seed=3)
    ou = stats.fit_ou(s)
    true_hl = np.log(2) / -np.log(1 - theta)
    assert ou["half_life"] == pytest.approx(true_hl, rel=0.1)


def test_random_walk_has_no_finite_half_life_or_is_slow():
    rng = np.random.default_rng(4)
    rw = np.cumsum(rng.normal(size=5000))
    assert stats.fit_ou(rw)["half_life"] > 200


def test_benjamini_hochberg():
    assert stats.benjamini_hochberg(np.array([0.001, 0.2, 0.9]), 0.05) == 1
    assert stats.benjamini_hochberg(np.array([0.5, 0.6]), 0.05) == 0


def _run_trade(pa, pb, beta=1.0, cfg=None, max_hold=None):
    cfg = cfg or bt.Config(hold_rule="none")
    return bt.trade_pair(np.asarray(pa, float), np.asarray(pb, float), beta, 0.0,
                         0.0, 0.01, max_hold, cfg)


def test_no_lookahead_signal_day_earns_nothing():
    # Spread jumps to +3 sigma on day 2 (short signal), reverts on day 4.
    pa = [100, 100, 103, 102, 100, 100]
    pb = [100] * 6
    gross, traded, short, is_open, trades = _run_trade(pa, pb)
    assert len(trades) == 1
    t = trades[0]
    assert t["entry_idx"] == 2 and t["exit_idx"] == 4 and t["dir"] == -1
    # The jump from 100 to 103 happens ON the signal day and must not be captured.
    assert gross[2] == 0.0
    # Short A at 103 with weight 0.5 -> gains (103-102)/103*0.5 then (102-100)/103*0.5
    assert gross[3] == pytest.approx(0.5 * 1 / 103)
    assert gross[4] == pytest.approx(0.5 * 2 / 103)
    assert t["gross"] == pytest.approx(0.5 * 3 / 103)


def test_time_stop_and_period_end():
    pa = [100, 103, 103, 103, 103, 103, 103]
    pb = [100] * 7
    *_, trades = _run_trade(pa, pb, max_hold=2)
    assert trades[0]["reason"] == "time stop" and trades[0]["days"] == 2
    *_, trades = _run_trade(pa, pb)
    assert trades[-1]["reason"] == "period end" and trades[-1]["exit_idx"] == 6


def test_costs_linear_and_breakeven():
    daily = pd.DataFrame({"gross": [0.001, 0.0, 0.001], "traded": [1.0, 0.0, 1.0],
                          "short": [0.5, 0.5, 0.0], "n_open": [1, 1, 0]})
    be = an.breakeven_cost(daily, borrow_bps_pa=0.0)
    assert be == pytest.approx(10.0)  # 0.002 gross / 2.0 notional = 10bp
    net = an.apply_costs(daily, an.Costs(0, be, 0))
    assert net.sum() == pytest.approx(0.0, abs=1e-12)


def test_placebo_closed_form_matches_engine():
    pa, pb, _ = simulate_pair(T=126, seed=7)
    beta, alpha = 0.8, 0.3
    s = np.log(pa) - beta * np.log(pb) - alpha
    cfg = bt.Config(hold_rule="none", entry_z=1.0)
    g, tr, sh, op, trades = bt.trade_pair(pa, pb, beta, alpha, 0.0, s.std(), None, cfg)
    assert trades
    tdf = pd.DataFrame(trades).assign(period=0, slot=0)
    paths = {(0, 0): {"pa": pa, "pb": pb, "beta": beta, "alpha": alpha, "mu": 0.0,
                      "sigma": s.std()}}
    out = placebo.run_placebo(tdf, paths, pd.Series(np.zeros(len(tdf))), n_iter=10)
    assert out["engine_check_max_abs_diff"] < 1e-12


def test_kalman_tracks_constant_beta():
    pa, pb, _ = simulate_pair(T=1500, beta=0.8, seed=11)
    z, betas = bt.kalman_hedge(np.log(pa), np.log(pb), 0.0, 0.5, ve=1e-4, delta=1e-4)
    assert abs(np.nanmean(betas[-300:]) - 0.8) < 0.1
    assert abs(np.nanmean(z[-500:])) < 0.3          # standardised forecast errors


def test_kalman_uses_no_future_data():
    pa, pb, _ = simulate_pair(T=300, seed=12)
    y, x = np.log(pa), np.log(pb)
    z1, b1 = bt.kalman_hedge(y, x, 0.3, 0.8, 1e-4)
    y2 = y.copy(); y2[200:] += 1.0                  # change the future only
    z2, b2 = bt.kalman_hedge(y2, x, 0.3, 0.8, 1e-4)
    assert np.allclose(z1[:200], z2[:200]) and np.allclose(b1[:200], b2[:200])


def test_persistence_filter_rejects_unrelated_history():
    pa, pb, _ = simulate_pair(T=800, seed=13)
    rng = np.random.default_rng(14)
    hist = pd.DataFrame({"A": np.log(pa), "B": np.log(pb)})
    # Make the early history of A an unrelated random walk: cointegration only recently.
    hist.loc[:399, "A"] = np.cumsum(rng.normal(0, 0.02, 400)) + 4
    cand = pd.DataFrame({"y": ["A"], "x": ["B"]})
    cfg = bt.Config(persist_lags=(126, 252))
    assert len(bt._persistence_filter(cand, hist.iloc[-252:].pipe(lambda _: hist), cfg)) == 0
    cfg_recent = bt.Config(persist_lags=(126,))
    assert len(bt._persistence_filter(cand, hist, cfg_recent)) == 1


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0004, 0.01, 4000))
    trials = rng.normal(0, 0.02, 30)
    few = an.deflated_sharpe(r, trials[:2])
    many = an.deflated_sharpe(r, trials)
    assert many["dsr"] < few["dsr"] <= few["psr"] + 1e-9


def test_fast_mackinnonp_matches_statsmodels():
    from statsmodels.tsa.adfvalues import mackinnonp
    ts = np.array([-8.0, -4.2, -3.37, -2.86, -1.5, 0.0, 1.2])
    exact = np.array([mackinnonp(t, regression="c", N=2) for t in ts])
    assert np.allclose(stats.fast_mackinnonp(ts), exact, atol=1e-6)


def test_leg_costs_entry_exit_and_borrow():
    pa = [100, 100, 103, 103, 100, 100]
    pb = [100] * 6
    out = bt.trade_pair(np.array(pa, float), np.array(pb, float), 1.0, 0.0, 0.0, 0.01, None,
                        bt.Config(hold_rule="none"), leg_costs=(10.0, 20.0, 252.0, 0.0))
    *_, trades, cost = out
    t = trades[0]                        # short A (weight .5), long B (.5); entry day 2
    assert cost[2] == pytest.approx(0.5 * 10e-4 + 0.5 * 20e-4)
    # borrow on A's short leg (value .5) at 252bp/yr = 1bp/day, on days 3 and 4
    assert cost[3] == pytest.approx(0.5 * 1e-4)
    assert t["cost"] == pytest.approx(cost[2:t["exit_idx"] + 1].sum())


def test_degenerate_columns_do_not_crash():
    pa, pb, _ = simulate_pair(seed=21)
    lp = pd.DataFrame({"A": np.log(pa), "B": np.log(pb), "C": np.log(pb), "K": 3.0})
    eg = stats.engle_granger_matrix(lp)
    ok = eg[(eg["y"] == "A") & (eg["x"] == "B")]["pvalue"].iloc[0]
    assert np.isfinite(ok)
    assert eg[(eg["y"] == "C") & (eg["x"] == "B")]["pvalue"].isna().all()   # identical series
    assert stats.benjamini_hochberg(np.array([0.001, np.nan, 0.9])) == 1
