# Correction: pair-level p-value for the two-orientation Engle-Granger screen

*December 2026. This note documents a methodological issue in the selection step of all
three studies, the correction, its calibration, and the corrected results next to the
original ones. The original results are kept unchanged as the **original specification**.*

## The issue

Engle-Granger is not symmetric: regressing log *A* on log *B* and log *B* on log *A* give
different residuals and different p-values. The selection step (`select_pairs` in
`pairs/backtest.py`) ran the test in both orientations and kept, for trading, whichever
orientation had the lower p-value, subject to p < 0.05. Each pair therefore had **two
chances** to pass a nominal 5% test.

The multiple-testing bookkeeping did not reflect this. The screening counts (pairs with
p < 0.05, the number expected by chance) and the Benjamini-Hochberg step used **one fixed
orientation** per pair (the one with the alphabetically first ticker as *y*). So:

- the trading screen was more permissive than its stated 5% threshold. Under the null of
  no cointegration, the better-orientation p-value falls below 0.05 for about 8.5% of pairs
  (6.4–10.7% across the simulated processes below), not 5%;
- in the FDR specifications (Study 2 V3, Study 3), BH was computed on fixed-orientation
  p-values but the resulting threshold was applied to better-orientation p-values, so the
  realised false discovery rate was not the stated q = 0.05.

What this does **not** say: it does not say the original results are too optimistic or too
pessimistic. A looser screen admits additional pairs, and their trades can raise or lower
the realised Sharpe ratio. The original results are the observed results of the original
implementation. How the corrected implementation performs is established below by
rerunning it.

### What is affected

Every specification that selects on Engle-Granger p-values:

- **Study 1:** the primary specification and every cointegration-based robustness and
  holding-rule variant (the distance-method variants do not use p-values and are unaffected).
- **Study 2:** all variants V1–V7b and X1. V3 (FDR) is affected twice over, through the
  p < 0.05 cut and through the BH threshold. V2, V4 and V7b's persistence filter re-tests
  the *traded* orientation only, so it is one test per earlier window and needs no
  adjustment; their initial screen is affected.
- **Study 3:** Part A (FDR + persistence), and the forward test, which had not yet made a
  decision (see the amendment below).

### What is not affected

- The statement that about 513 of ~7,900 pairs pass p < 0.05 in a typical Study 1 window
  against 393 expected by chance. That count uses one fixed orientation per pair, so it is a
  correctly calibrated (single-test) count, and the conclusion drawn from it stands.
- The out-of-sample persistence diagnostic (7.5% of selected pairs still cointegrated when
  traded) re-tests each selected pair in its traded orientation only. The figure is correct
  for the pairs the original specification selected. The corrected specification selects a
  different pool, so its own figure is reported below.

## The correction

For each unordered pair, with p₁ and p₂ the Engle-Granger p-values of the two orientations,

  p_pair = 1 − (1 − min(p₁, p₂))²,

the Šidák adjustment for the better of two looks. It is now used consistently: for the
p < 0.05 candidate cut (applied to the traded orientation, i.e. the lower p among the
orientations with an admissible hedge ratio), for the Benjamini-Hochberg step, and for the
screening counts. The traded orientation is unchanged: still the better-fitting one.
Adjusted p < 0.05 is equivalent to a raw better-orientation p < 1 − √0.95 ≈ 0.0253.

Code: `Config.pair_pvalue` in `pairs/backtest.py` (`"sidak"`, the default, or `"original"`).
Every runner takes `--spec corrected` (default) or `--spec original`. The original
specification reproduces the pre-correction code exactly (checked on simulated universes
for the plain, FDR and no-half-life-cap configurations).

## Calibration

The Šidák formula is exact only if the two p-values are independent. They are not: both
come from the same two series (their correlation under the null is 0.25–0.73 in the
simulations). With positive dependence, Šidák is expected to be conservative, but that
was checked by simulation rather than assumed. `calibration.py` simulates 50,000 pairs for
each of ten null processes and two cointegrated alternatives, at T = 252 (the formation
window) and T = 504, with the same batched test the engine uses (ADF with one lag,
MacKinnon p-values). Full table: `results/corrected/calibration/calibration.md`.

Rejection rates at nominal 5%, T = 252 (Monte Carlo standard error ≈ 0.1 pp):

| Null process (no cointegration) | Fixed orientation | Better orientation, raw | Šidák-adjusted |
|:--|--:|--:|--:|
| N1 independent random walks | 5.2% | 8.6% | 4.5% |
| N2 correlated increments, ρ = 0.5 | 5.2% | 8.2% | 4.3% |
| N3 correlated increments, ρ = 0.9 | 5.1% | 6.6% | 3.5% |
| N4 unequal volatility (3:1) | 5.3% | 8.7% | 4.6% |
| N5 drifts | 4.9% | 8.4% | 4.4% |
| N6 fat tails, t(3) increments | 5.3% | 9.0% | 4.9% |
| N7 GARCH(1,1) increments | 6.3% | 10.7% | 5.9% |
| N8 AR(1) increments, φ = +0.3 | 5.2% | 8.6% | 4.7% |
| N9 AR(1) increments, φ = −0.3 | 5.0% | 8.5% | 4.5% |
| N10 ρ = 0.9 + GARCH + unequal volatility | 5.9% | 7.6% | 4.1% |

What the simulations support, and what they do not:

- **The extra look is removed.** In all 20 null cases (ten processes, two window lengths)
  the Šidák-adjusted rate is *below* the rate of the single fixed-orientation test, by
  0.3–1.8 pp. Relative to what one Engle-Granger test delivers, the adjustment is
  conservative in every process tried, and more so the more correlated the two series are.
- **It is not conservative relative to nominal 5% in general.** Under GARCH volatility
  clustering, Engle-Granger itself over-rejects (6.3% for one orientation, consistent with
  known size distortions of ADF-type tests under heteroskedasticity), and the adjusted
  pair-level rate is 5.9% (5.7% at T = 504). The adjustment corrects for the two
  orientations; it does not fix the size of the underlying test. Daily equity returns do
  show volatility clustering, so the corrected screen should be read as "approximately 5%,
  possibly somewhat above", not as exactly or conservatively 5%.
- **The cost is power.** Under a cointegrated alternative with a 10-day half-life, the
  probability of passing falls from 50% (raw better orientation) to 35% at T = 252; with a
  30-day half-life, from 12% to 7%. Some of that loss is the conservativeness above. A
  simulation-calibrated cut-off would recover part of it, but it depends on the unknown
  data-generating process, which is why the closed-form Šidák rule was preferred.
- Bonferroni (2 × min p) gives almost identical rates, as expected for small p.

## Amendment to the Study 3 forward test

The forward test's first decision is at the 31 December 2026 close; no forward data
existed when this correction was made. The selection rule in `forward.py` was amended on
14 December 2026 to use the corrected pair-level p-value, and the stop rule and *N*\* are
re-derived from the corrected Part A. See Amendment 1 in `docs/preregistration_study3.md`.

## Results: original versus corrected

All Engle-Granger specifications were rerun twice on the same data, downloaded on
16 December 2026 (sample to 2026-12-16): once with the corrected selection
(`--spec corrected`, `results/corrected/`) and once with the original selection
(`--spec original_rerun`, `results/original_rerun/`). The comparison between those two is
like-for-like. The published results (`results/tables`, `results/study2`,
`results/study3`, `results/synthesis`) are the original specification on the original data
vintage and are unchanged.

### Study 1 (primary specification, net of 3 bp/side + 50 bp/yr borrow)

| | Original (rerun) | Corrected |
|:--|--:|--:|
| Pairs with p < 0.05 per window (mean of 7,864 tests; 393 expected by chance) | 512.9 (fixed orientation) | 424.2 (Šidák) |
| Pairs passing on the raw better orientation | 772.1 | — |
| Benjamini-Hochberg discoveries per window (windows with none) | 2.6 (19 of 32) | 2.2 (20 of 32) |
| Trades | 1,233 | 1,237 |
| Net Sharpe (Newey-West *t*) | −0.04 (−0.18) | −0.02 (−0.08) |
| Gross Sharpe | 0.13 | 0.15 |
| Breakeven cost, bp per side | 2.1 | 2.6 |
| Placebo percentile (contrarian / coin flip) | 19 / 75 | 25 / 78 |
| Selected pairs still cointegrated out of sample | 7.3% | 7.3% |
| Median half-life, formation → trading (days) | 4.2 → 15.9 | 4.2 → 16.2 |

Two points. First, the raw better-orientation screen passed 772 pairs per window, about
twice the 393 expected by chance under a single test and well above the fixed-orientation
count of 513 that was reported. That is the size of the permissiveness. Second, the
selected top-20 pool barely changes, because ranking already favoured the lowest p-values:
the correction mainly removes marginal candidates. Study 1's conclusion is unchanged.

Every cointegration-based robustness variant stays within |net *t*| ≤ 1.6 under both
specifications (`results/*/study1/tables/robustness.csv`).

### Study 2 (pre-registered variants)

Net Sharpe / Newey-West *t* / deflated Sharpe ratio / trades. No variant passes the
pre-registered bar (*t* ≥ 2 **and** DSR ≥ 0.95) under either specification.

| Variant | Original (rerun) | Corrected |
|:--|--:|--:|
| V1 Sub-industry | 0.18 / 0.79 / 0.14 / 1,163 | 0.13 / 0.58 / 0.13 / 1,081 |
| V2 Persistence | 0.19 / 0.88 / 0.16 / 373 | 0.04 / 0.20 / 0.07 / 229 |
| V3 FDR | 0.53 / 1.79 / 0.64 / 119 | 0.38 / 1.55 / 0.46 / 94 |
| V4 Sub-industry + persistence | 0.04 / 0.17 / 0.06 / 68 | 0.03 / 0.13 / 0.07 / 40 |
| V5 Kalman hedge | 0.46 / 1.60 / 0.54 / 69 | 0.46 / 1.60 / 0.60 / 69 |
| V6 Point-in-time universe | 0.07 / 0.29 / 0.07 / 1,243 | 0.18 / 0.75 / 0.18 / 1,239 |
| V7 ETFs | 0.22 / 1.26 / 0.14 / 1,777 | 0.18 / 1.05 / 0.14 / 1,452 |
| V7b ETFs + persistence | 0.36 / 2.00 / 0.34 / 127 | 0.32 / 1.95 / 0.33 / 105 |
| X1 Kalman, MLE-tuned (exploratory) | 0.20 / 0.97 / 0.17 / 2,922 | 0.20 / 0.96 / 0.21 / 2,925 |

The correction lowers the net Sharpe ratio of most variants and raises it for V6. This is
the expected pattern of a selection change, not a bias in one direction: the pairs it
removes were sometimes profitable and sometimes not. V5's trades are identical in both
runs; its mis-scaled signal (see the paper) only fires on the strongest pairs, which both
specifications select. V7b's original-rerun *t* of 2.00 meets the *t* bar but its DSR of
0.34 does not.

### Study 3 Part A (frozen Study 3 strategy)

| | Published (original data) | Original (rerun) | Corrected |
|:--|--:|--:|--:|
| Median tests per window | 101,659 | 78,435 | 78,435 |
| Median BH threshold | 3.4 × 10⁻⁶ | 2.5 × 10⁻⁶ | 2.0 × 10⁻⁶ |
| Pairs selected / trades | 42 / 88 | 29 / 48 | 26 / 43 |
| Mean net per trade (*t* clustered) | +4.9 bp (0.18) | +20.4 bp (0.51) | +35.3 bp (1.06) |
| Stop rule | proceed | proceed | proceed |
| *N*\* | 62,445 | 4,184 | 1,396 |
| Expected forward trades by 2031 | 28 | 15 | 14 |
| Power at deadline (half edge) | 5.6% | 6.7% | 8.1% |
| Portfolio net Sharpe (NW *t*) | 0.04 (0.16) | 0.10 (0.42) | 0.19 (0.67) |
| Placebo percentile (contrarian) | 78 | 78 | 83 |

**Data-vintage sensitivity.** The original-specification rerun does not reproduce the
published Part A: 48 trades instead of 88, with about 23% fewer tests per window. The
selection code is identical (checked), so the difference is the data. The wide universe is
rebuilt from today's constituent lists and Yahoo's current price history, in which some
instruments have since dropped out or been re-adjusted. With only a few dozen pairs
selected in 16 years, Part A's per-trade numbers move a lot with small changes in the
universe. This is a robustness finding in its own right and is reported, not resolved.
Comparisons of the correction should use the two rerun columns.

The corrected Part A is the basis for the amended forward test (Amendment 1): the stop
rule does not trigger, *N*\* = 1,396, and at the historical rate about 14 forward trades
would close by the 2031 deadline, giving about 8% power if the true edge is half the
historical one. The forward test remains far from decisive.

### Synthesis (24 specifications)

| | Original (rerun) | Corrected |
|:--|--:|--:|
| Expected best Sharpe of 24 zero-edge trials (SR₀, annual) | 0.43 | 0.41 |
| Largest \|Newey-West *t*\| across the 24 | 2.00 (V7b) | 1.95 (V7b) |
| Study 3 deflated Sharpe ratio | 0.09 | 0.18 |

### Conclusion of the correction

The selection procedure was more permissive than its stated 5% threshold, and the FDR
specifications were not calibrated to the p-values they were applied to. Correcting both
changes individual numbers in both directions, and does not change any conclusion of the
three studies: no specification passes, the best *t*-statistics remain about 2 or below
across 24 trials, and selected pairs still mostly stop being cointegrated out of sample.
