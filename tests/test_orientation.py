"""
Tests for the pair-level p-value correction (docs/correction_orientation.md).

Engle-Granger is run in both orientations and the better one is traded; the corrected
specification adjusts that minimum for two looks (Sidak), and uses the same adjusted
p-value for the p < pmax cut, BH/FDR and the screening counts.
"""

import numpy as np
import pandas as pd
import pytest

from pairs import backtest as bt
from pairs import spec as specmod
from pairs import stats
from calibration import both_orientations


def _universe(n=8, seed=0, T=252):
    """n log-price series in one sector: a few cointegrated pairs plus random walks."""
    rng = np.random.default_rng(seed)
    cols = {}
    for i in range(n // 2):
        b = np.cumsum(rng.normal(0, 0.015, T)) + 4
        s = np.zeros(T)
        for t in range(1, T):
            s[t] = 0.85 * s[t - 1] + rng.normal(0, 0.01)
        cols[f"B{i}"] = b
        cols[f"A{i}"] = (0.9 * b + s + 0.2) if i % 2 == 0 else np.cumsum(rng.normal(0, 0.015, T)) + 4
    logp = pd.DataFrame(cols)
    uni = pd.DataFrame({"yahoo": logp.columns, "cik": range(n), "sector": "S",
                        "sub_industry": "S"})
    return logp, uni


def test_sidak2_values():
    assert bt.sidak2(np.array([0.0, 0.05, 1.0])) == pytest.approx([0.0, 0.0975, 1.0])
    # the raw better-orientation cut-off equivalent to adjusted p < 0.05
    assert bt.sidak2(1 - np.sqrt(0.95)) == pytest.approx(0.05)


def test_original_spec_counts_fixed_orientation_and_trades_raw_min():
    logp, uni = _universe(seed=1)
    cfg = bt.Config(pair_pvalue="original", hl_max=1e9, n_pairs=100)
    top, scr = bt.select_pairs(logp, uni, cfg)
    eg = stats.engle_granger_matrix(logp)
    fixed = eg[eg["y"] < eg["x"]]
    assert scr["n_p05"] == int((fixed["pvalue"] < 0.05).sum()) == scr["n_p05_fixed"]
    assert not top.empty
    assert (top["pvalue"] == top["pvalue_raw"]).all()
    assert (top["pvalue"] < 0.05).all()


def test_corrected_spec_uses_adjusted_pair_pvalue_everywhere():
    logp, uni = _universe(seed=1)
    cfg = bt.Config(pair_pvalue="sidak", hl_max=1e9, n_pairs=100)
    top, scr = bt.select_pairs(logp, uni, cfg)
    eg = stats.engle_granger_matrix(logp)
    eg["key"] = [tuple(sorted(k)) for k in zip(eg["y"], eg["x"])]
    pmin = eg.groupby("key")["pvalue"].min().values
    assert scr["n_p05"] == int((bt.sidak2(pmin) < 0.05).sum()) == scr["n_p05_sidak"]
    assert scr["n_p05_best_raw"] == int((pmin < 0.05).sum())
    assert scr["n_p05_sidak"] <= scr["n_p05_best_raw"]
    assert not top.empty
    assert np.allclose(top["pvalue"], bt.sidak2(top["pvalue_raw"]))
    assert (top["pvalue"] < 0.05).all()
    # The corrected candidate set is a subset of the original one.
    orig, _ = bt.select_pairs(logp, uni, bt.Config(pair_pvalue="original", hl_max=1e9, n_pairs=100))
    k = lambda d: {tuple(sorted(p)) for p in zip(d["y"], d["x"])}
    assert k(top) <= k(orig)


def test_corrected_fdr_runs_bh_on_adjusted_pvalues():
    logp, uni = _universe(n=12, seed=3)
    cfg = bt.Config(pair_pvalue="sidak", fdr_q=0.05, hl_max=1e9, n_pairs=100)
    top, scr = bt.select_pairs(logp, uni, cfg)
    if not top.empty:
        assert (top["pvalue"] <= scr["fdr_threshold"]).all()
    eg = stats.engle_granger_matrix(logp)
    eg["key"] = [tuple(sorted(k)) for k in zip(eg["y"], eg["x"])]
    psid = bt.sidak2(eg.groupby("key")["pvalue"].min().values)
    assert scr["n_bh05"] == stats.benjamini_hochberg(psid, 0.05)


def test_unknown_pair_pvalue_rejected():
    logp, uni = _universe(seed=1)
    with pytest.raises(ValueError):
        bt.select_pairs(logp, uni, bt.Config(pair_pvalue="nonsense"))


def test_null_size_of_better_orientation_and_sidak():
    """Independent random walks, T=252: the raw better-orientation p passes 5% too often;
    the Sidak-adjusted p does not exceed the single fixed-orientation test's rate."""
    rng = np.random.default_rng(42)
    n = 6000
    A = np.cumsum(rng.standard_normal((252, n)), axis=0)
    B = np.cumsum(rng.standard_normal((252, n)), axis=0)
    pf, po = both_orientations(A, B)
    pmin = np.minimum(pf, po)
    se = np.sqrt(0.05 * 0.95 / n)
    assert (pmin < 0.05).mean() > 0.05 + 4 * se                  # inflated (about 8.5-9%)
    assert (bt.sidak2(pmin) < 0.05).mean() <= (pf < 0.05).mean() + 2 * se


def test_both_orientations_match_engle_granger_matrix():
    logp, _ = _universe(n=4, seed=5)
    eg = stats.engle_granger_matrix(logp)
    a, b = both_orientations(logp[["A0"]].values, logp[["B0"]].values)
    assert a[0] == pytest.approx(eg[(eg.y == "A0") & (eg.x == "B0")]["pvalue"].iloc[0], rel=1e-9)
    assert b[0] == pytest.approx(eg[(eg.y == "B0") & (eg.x == "A0")]["pvalue"].iloc[0], rel=1e-9)


def test_spec_argument_parsing():
    assert specmod.from_argv([]) == "corrected"
    assert specmod.from_argv(["--quick", "--spec", "original"]) == "original"
    assert specmod.from_argv(["--spec=corrected"]) == "corrected"
    assert specmod.pair_pvalue("original") == "original"
    assert specmod.results_dir("original", "study2").name == "study2"
    assert "corrected" in specmod.results_dir("corrected", "study1").parts
    with pytest.raises(SystemExit):
        specmod.from_argv(["--spec", "other"])


def test_original_rerun_spec_keeps_published_results_untouched():
    assert specmod.pair_pvalue("original_rerun") == "original"
    d = specmod.results_dir("original_rerun", "study1")
    assert "original_rerun" in d.parts and d != specmod.results_dir("original", "study1")
    assert specmod.cache_suffix("original_rerun") == "_original_rerun"
