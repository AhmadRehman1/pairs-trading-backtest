# Study 3 pre-registration: strict selection on a wide universe, tested forward

Written and committed **before any Study 3 code was written or run**. The commit timestamp
is the record. Deviations will be reported as deviations.

## Motivation

Study 2 found one promising pattern. With strict selection (Benjamini-Hochberg false
discovery rate control, or a multi-window persistence filter), the ±2σ entry signal beat
99.7–99.9% of randomly timed placebo trades and broke even at 18–37 bp a side. But so few
pairs qualified that the strategy traded about 5–8 times a year, and no portfolio-level edge
could be shown. Study 2's positive results were also concentrated in single sub-periods.
These come from a specification search of 23 trials, so they are hypotheses, not findings.

Study 3 asks: **with a universe wide enough for strict selection to find enough pairs, does
the per-trade edge survive on data that did not exist when the strategy was fixed?**

## Hypotheses

- **H3 (primary).** Mean net return per closed trade is positive in the forward sample.
- **H3b (secondary).** Forward trades beat randomly timed trades: the actual mean net return
  per trade is at or above the 95th percentile of 5,000 contrarian-direction placebos.
- **H3c (secondary, expected to be underpowered).** Newey-West *t* ≥ 2 on daily net
  portfolio returns.

## Strategy (frozen)

**Universe.** Current members of the S&P 500, S&P MidCap 400 and S&P SmallCap 600 (the
S&P 1500) from Wikipedia, plus the fixed list of ETFs below, in thematic groups. Where two
ETFs track the same index or the same physical holding (e.g. SPY/IVV/VOO, GLD/IAU), only one
is included. Dual-class shares of one issuer are excluded.

| Group | ETFs |
|---|---|
| Technology | XLK VGT IYW SMH SOXX IGV FDN |
| Financials | XLF VFH IYF KBE KRE IAI KIE |
| Health care | XLV VHT IYH IBB XBI IHI |
| Energy | XLE VDE IYE XOP OIH AMLP |
| Industrials | XLI VIS IYJ ITA IYT |
| Consumer discretionary | XLY VCR IYC XRT XHB ITB |
| Consumer staples | XLP VDC IYK |
| Utilities | XLU VPU IDU |
| Materials | XLB VAW IYM XME |
| Real estate | XLRE VNQ IYR REM |
| Communication | XLC VOX IYZ |
| Developed countries | EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWN EWO EWP EWQ EWS EWU EIS EWY EWT |
| Emerging countries | EWZ EWW EZA EWM EIDO EPHE THD TUR ECH EPOL INDA MCHI EPU |
| International broad | EFA VEA EEM VWO VGK EZU AAXJ ACWX |
| Treasuries | SHY IEI IEF TLH TLT GOVT SCHO SCHR |
| Credit | LQD VCIT VCSH IGIB HYG JNK SHYG EMB |
| Other bonds | AGG MBB TIP SCHP MUB BNDX |
| Commodities | GLD SLV GDX GDXJ USO BNO DBC DBA UNG PPLT |
| US size and style | SPY QQQ DIA IWM MDY IJR IWD IWF IVE IVW VTV VUG VB VO MTUM USMV QUAL VLUE |

ETFs enter the universe once they have a full formation window of history.

**Grouping.** Stocks pair only within their GICS sector, across the three indices. ETFs pair
only within their group.

**Selection, at each decision date.**
1. Engle-Granger (one ADF lag) on every within-group pair over the last 252 trading days.
2. Keep pairs whose p-value clears the Benjamini-Hochberg threshold, q = 0.05, computed over
   all tests that window (stocks and ETFs together, one fixed orientation per pair).
3. Keep pairs that were also cointegrated (p < 0.05, same orientation, β in [0.25, 4]) in the
   252-day windows ending 126 and 252 trading days before the decision date.
4. β in [0.25, 4]; OU half-life between 1 and 63 days.
5. Rank by p-value rank + half-life rank; trade up to **50** pairs.

**Trading.** Static formation hedge ratio. Enter at |z| > 2, exit when z crosses 0. Time stop
at 3 × formation half-life; after a time stop, no re-entry until |z| < 1. All positions close
at the end of the 126-day trading window. Committed capital with 50 slots and 1× gross per
pair. Signals at the close, P&L from the next day.

**Costs** (per side per leg: commission plus half-spread; borrow per year on the short leg):

| Bucket | Per side | Borrow |
|---|--:|--:|
| ETFs | 2 bp | 50 bp |
| S&P 500 | 3 bp | 50 bp |
| S&P MidCap 400 | 6 bp | 50 bp |
| S&P SmallCap 600 | 11 bp | 100 bp |

## Part A: historical replication (not confirmatory)

The frozen strategy is run walk-forward over 2011–2026 using today's constituents, which is
survivorship-biased. Its results are used for three things only:

1. **Stop rule.** If the mean net return per trade, μ_h, is ≤ 0, there is no case for a
   forward test. Study 3 stops and that is reported.
2. **Sample size.** The forward test needs
   N\* = max(100, ⌈((1.645 + 0.842) · σ_h / (0.5 · μ_h))²⌉) closed trades, where σ_h is the
   standard deviation of net per-trade returns. This gives 80% power at one-sided α = 0.05 if
   the true edge is **half** the historical one, allowing for winner's-curse shrinkage.
3. Engineering checks: trade frequency, cost share, capacity.

Part A results do **not** change any parameter above.

## Part B: forward test (confirmatory)

- **Decision dates.** The close of 31 December 2026, then every 126 trading days.
- **Freezing.** At each decision date, run selection on data up to that close. Commit the
  constituent snapshot and the selected pairs with their parameters (β, α, μ, σ, half-life)
  before trading starts. Later price revisions do not change committed selections.
- **Ledger.** Trades are simulated daily from Yahoo closes with the frozen parameters, and
  the ledger is committed with each update.
- **Evaluation.** Once N\* forward trades have closed, or on **31 December 2031**, whichever
  comes first. There are no interim significance decisions; interim updates are descriptive.
- **Primary test.** One-sided t-test of mean net per-trade return > 0, standard errors
  clustered by trading window, α = 0.05.
- **Secondary tests.** H3b and H3c as above. They are interpreted only if H3 is evaluated.

## Not allowed

No change to any parameter, cost or rule after this commit. Bug fixes that change results
are reported with before and after numbers. Any additional analysis is labelled exploratory.

## Amendment 1 (14 December 2026, before the first decision date)

*Added after registration. Everything above is unchanged.*

A methodological issue was found in the selection step shared by all three studies: pairs
were screened at p < 0.05 on the better of the two Engle-Granger orientations, while the
Benjamini-Hochberg step and the screening counts used one fixed orientation per pair. The
screen was therefore more permissive than its stated threshold, and the FDR step was not
calibrated to the p-values it was applied to. Details and simulations:
`docs/correction_orientation.md`.

The forward test is amended as follows. This was decided on 14 December 2026, before the
first decision date (31 December 2026) and before any forward-test data existed.

1. **Selection.** Each pair's p-value is the Šidák-adjusted better-orientation p-value,
   1 − (1 − min(p₁, p₂))². It is used for the p < 0.05 cut, for Benjamini-Hochberg at
   q = 0.05 over every test in the window, and for the screening counts. The persistence
   filter is unchanged (it re-tests the traded orientation only). Every other element of
   the frozen strategy is unchanged.
2. **Part A, stop rule and N\*.** Part A is rerun with the amended selection
   (`python research3.py --spec corrected`, outputs in `results/corrected/study3/partA/`).
   The pre-registered stop rule and the N\* formula are applied to that rerun, not to the
   original Part A. If the stop rule triggers, there is no forward test.
3. **Reporting.** The original Part A is kept and reported as the original specification
   alongside the corrected one.
4. **Result of the rerun (17 December 2026).** The corrected Part A
   (`results/corrected/study3/partA/summary.json`) has 43 trades with mean net per-trade
   return +35.3 bp (s.d. 265 bp), so the stop rule does not trigger and the forward test
   proceeds. N\* = 1,396.
