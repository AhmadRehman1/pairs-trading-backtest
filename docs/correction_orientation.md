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

*To be completed from the reruns (`--spec corrected`); outputs in `results/corrected/`.
The original-specification outputs stay where they were (`results/tables`,
`results/study2`, `results/study3`).*
