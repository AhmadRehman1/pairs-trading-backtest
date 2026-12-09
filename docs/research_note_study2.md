# Can the selection step be fixed? A pre-registered follow-up on pairs trading

<div class="byline">Ahmad Rehman · Research note 2 · December 2026 · Pre-registration: docs/preregistration_study2.md (commit 1eb86eb, written before any Study 2 code ran)</div>

<div class="abstract">

**Summary.** Study 1 found no out-of-sample edge in cointegration-selected S&P 500 pairs and traced the failure to selection: in-sample cointegration rarely persisted. This follow-up tests eight pre-registered variants: the fixes Study 1 proposed (sub-industry pairing, a persistence filter, false-discovery-rate control, a Kalman-filtered hedge ratio), a survivorship-corrected universe, and an ETF universe where pairs share structural drivers. **None meets the pre-registered bar** (Newey-West *t* ≥ 2 and deflated Sharpe ratio ≥ 0.95 across 23 trials). The best are ETFs with a persistence filter (net Sharpe 0.35, *t* = 1.95, DSR 0.32) and FDR-controlled selection (0.53, *t* = 1.79, DSR 0.64). Two findings are new. First, once selection is strict, the ±2σ entry signal *does* beat randomly timed trades (99.7th–99.96th percentile, versus the 21st in Study 1), with breakeven costs of 18–51 bp. But those variants trade so rarely (69–127 trades in 16–25 years) that no portfolio-level edge can be established. Second, the strongest results are each concentrated in one sub-period, and no variant is significant across sub-periods. The survivorship correction changes nothing material.

</div>

## 1. Design

All variants keep Study 1's primary specification except for the one change listed: 252-day formation, 126-day trading, rolled every 126 days, entry at |z| > 2, exit at z = 0, time stop at 3 OU half-lives, up to 20 pairs on committed capital, and costs of 3 bp per side plus 50 bp a year borrow. Code defaults reproduce Study 1 exactly (identical trades and P&L, checked).

| ID | Variant | Change |
|:--|:--|:--|
| V1 | Sub-industry | pairs only within the same GICS sub-industry |
| V2 | Persistence | also cointegrated (p < 0.05, same orientation) in the windows ending 126 and 252 days earlier |
| V3 | FDR | p-value must clear the Benjamini-Hochberg q = 0.05 threshold over all tests that window |
| V4 | V1 + V2 | both |
| V5 | Kalman hedge | random-walk (α, β), δ = 10⁻⁴, observation variance = formation residual variance |
| V6 | Point-in-time | historical index membership (fja05680/sp500) plus 111 former members still priced on Yahoo |
| V7 | ETFs | 60 ETFs in 5 groups (US sectors, countries, bonds, commodities, size/style), 2002–2026 |
| V7b | ETFs + V2 | both |
| X1 | Kalman, MLE-tuned | *exploratory, added after results*: δ and observation variance by maximum likelihood on formation |

**Success criterion (pre-registered).** Net Newey-West *t* ≥ 2 **and** deflated Sharpe ratio (DSR; Bailey and López de Prado, 2014) ≥ 0.95. The DSR asks how likely the true Sharpe ratio is above zero, given that the result is the best of many specifications. Every specification evaluated in Studies 1 and 2 counts as a trial: 14 + 8 + 1 = 23. Their dispersion implies that the best of 23 *null* strategies would show an annualised Sharpe ratio of about **0.44** by chance alone.

**Deviation from the plan.** The pre-registered Kalman spec (V5) set the observation variance to the variance of the spread's *level*. The filter's one-step forecast errors are far smaller, so the standardised signal had a standard deviation of about 0.25 and rarely reached 2: V5 traded 69 times in 16 years. V5 is reported as registered. X1 fixes the scaling by maximum likelihood; it is labelled exploratory, excluded from the pass/fail verdict, and included in the trial count.

## 2. Results

| Variant | Net Sharpe | NW *t* | DSR | Trades | Pairs open | Breakeven (bp) | OOS coint. | HL form → OOS | Placebo pct |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Study 1 primary | −0.04 | −0.17 | – | 1,232 | 3.6 | 2.1 | 7.5% | 4.2 → 16 | 21 |
| V1 Sub-industry | 0.19 | 0.85 | 0.15 | 1,164 | 4.3 | 7.5 | 8.0% | 5.4 → 15 | 71 |
| V2 Persistence | 0.20 | 0.90 | 0.17 | 372 | 1.6 | 10.6 | 5.9% | 6.3 → 15 | 47 |
| V3 FDR | 0.53 | 1.79 | 0.64 | 119 | 0.3 | 37.5 | 9.4% | 3.6 → 15 | **99.8** |
| V4 Sub-ind. + persist. | 0.04 | 0.17 | 0.05 | 68 | 0.3 | 5.4 | 11.9% | 5.9 → 11 | 39 |
| V5 Kalman (as registered) | 0.46 | 1.60 | 0.54 | 69 | 0.06 | 51.4 | 7.5% | 4.2 → 16 | **99.96** |
| V6 Point-in-time | 0.07 | 0.30 | 0.07 | 1,243 | 3.6 | 4.6 | 7.2% | 4.1 → 17 | 45 |
| V7 ETFs | 0.21 | 1.20 | 0.12 | 1,786 | 4.0 | 7.7 | 7.6% | 5.4 → 13 | 94 |
| V7b ETFs + persist. | 0.35 | 1.95 | 0.32 | 127 | 0.2 | 18.3 | 11.1% | 5.0 → 11 | **99.9** |
| X1 Kalman MLE* | 0.20 | 0.94 | 0.17 | 2,923 | 1.9 | 4.8 | 7.5% | 4.2 → 16 | **99.7** |

<div class="cap">Table 1. Net of costs. "Pairs open" is the average number of the 20 slots in use. OOS coint. is the share of selected pairs still cointegrated at 5% in their trading window. HL is the median OU half-life in days, formation → trading window. Placebo pct is the percentile of the actual mean net return per trade among 5,000 random-entry placebos with contrarian direction (Study 1 method). V7/V7b run 2002–2026; all others 2011–2026. *Exploratory.</div>

<img class="full" src="../results/study2/figures/variant_sharpes.png" style="width:74%">
<div class="cap">Figure 1. Net Sharpe ratios with 95% intervals implied by the Newey-West t. Dashed line: the expected best Sharpe ratio among 23 trials with zero true Sharpe.</div>

### 2.1 None of the fixes rescues the portfolio

No variant passes. Six of the eight pre-registered point estimates exceed Study 1's by more than 0.2, and two (V3, V5) sit above the 0.44 best-of-23 benchmark. But their intervals are wide and their DSRs are 0.54–0.64. Results like these are what one should expect after 23 tries. The persistence diagnostic explains why: the share of selected pairs still cointegrated out of sample rises only from 7.5% to at most 12% (V4), still far from the near-100% a working filter would deliver. Half-life shrinkage eases (V4 and V7b: about 5–6 → 11 days, versus 4 → 16) but does not disappear.

<div class="figrow" style="width:96%;margin:4pt auto 0 auto"><div><img src="../results/study2/figures/persistence.png"></div><div style="flex:0.68"><img src="../results/study2/figures/pit_coverage.png"></div></div>
<div class="cap">Figure 2 (left). Share of selected pairs still cointegrated in their trading window; 5% would be pure chance. Figure 3 (right). Share of actual S&P 500 members covered by each universe.</div>

### 2.2 Stricter selection makes the signal real but rare

The clearest change from Study 1 is in the placebo test. In Study 1 the entry signal did *worse* than random timing (21st percentile). With strict selection (V3 FDR, V7b ETF persistence) or an adaptive hedge (V5, X1), actual trades beat 99.7–99.96% of random-entry placebos. That survives a Bonferroni correction over the 18 placebo tests run here (p ≤ 0.003 each, except X1 at the margin). Breakeven costs rise from 2 bp to 18–51 bp, so per-trade edge is no longer a cost problem.

What remains is a *frequency* problem. These variants hold 0.06–0.3 of 20 slots on average and make 69–127 trades in 16–25 years. Per-trade edge is real; portfolio-level significance is not reachable at that rate. X1 shows the trade-off from the other side: a properly scaled Kalman signal trades 2,923 times with a 63% hit rate and the second-highest *gross* Sharpe ratio of any variant (0.55, after V3's 0.58). But its very short trades pay costs 2,923 times, and the net Sharpe ratio falls to 0.20.

### 2.3 The edges that exist are not stable

<img class="full" src="../results/study2/figures/variant_equity.png" style="width:72%">
<div class="cap">Figure 4. Cumulative net returns of the four strongest variants.</div>

| Net Sharpe (NW *t*) | 2002–2010 | 2011–2018 | 2019–2026 |
|:--|--:|--:|--:|
| V2 Persistence | | 0.61 (1.95) | −0.07 (−0.23) |
| V3 FDR | | −0.15 (−0.45) | 0.79 (1.94) |
| V5 Kalman (as registered) | | 0.25 (0.76) | 0.67 (1.45) |
| V7 ETFs | 0.52 (1.94) | 0.06 (0.21) | −0.04 (−0.11) |
| V7b ETFs + persistence | 0.59 (2.11) | 0.52 (1.57) | −0.87 (−1.70) |
| X1 Kalman MLE* | | 0.53 (1.56) | −0.01 (−0.03) |

<div class="cap">Table 2. Sub-period net Sharpe ratios (exploratory).</div>

Only V1, V5 and V6 are positive in every sub-period they cover, and none of them is significant in any; the strongest variants concentrate their gains in one sub-period. ETF pairs earned a Sharpe ratio of about 0.5 in 2002–2010 and nothing afterwards: the same decay Do and Faff (2010) document for US equity pairs, a decade later. V3's entire profit comes from 2020–21 (Figure 4), the window in which Study 1 found Benjamini-Hochberg "discoveries" briefly spiking from near zero to 37. That is one episode, not a repeatable edge.

### 2.4 Survivorship and factor exposure

Point-in-time membership raises coverage of true index members in 2010 from 56% to 67% (235 former members have no Yahoo data; 24 tickers were dropped as reused by a different company). Net Sharpe moves from −0.04 to 0.07 (*t* = 0.30). The bias does not drive Study 1's conclusion. For ETFs, the FF5 + momentum alpha is 0.09% a year (*t* = 0.32). Market beta is 0.025 (*t* = 4.9) and SMB −0.012 (*t* = −3.0): ETF pairs carry a small but significant long-large/short-small tilt. No VIX regime is significant (VIX data from 2010).

## 3. Conclusions

1. **Pre-registered verdict: no variant works.** After 23 specifications, the best net Sharpe ratios (0.35–0.53) are in line with what the best of 23 zero-edge strategies would show.
2. **Selection quality matters for the signal, not yet for the portfolio.** Strict selection turns the ±2σ signal from worse-than-random into better than 99.7% of random timings, with breakevens far above realistic costs. The binding constraint is that too few pairs qualify.
3. **Cointegration still does not persist.** No filter raises the out-of-sample cointegration rate above 12%.
4. **Edges decay.** ETF pairs worked in the 2000s and not since; no variant is significant across sub-periods.

**Next step (to be pre-registered before running).** Study 2's one promising result is high per-trade edge from strict selection, limited by frequency. The natural test is to widen the strictly filtered universe (all US-listed ETFs plus the S&P 1500, with FDR + persistence selection) to raise the number of qualifying pairs, and to evaluate it only on data after December 2026, the one truly untouched sample.

## 4. Limitations

Study 1's limitations carry over: close-to-close fills, no market impact, a flat borrow rate. Former members' sectors come from Yahoo's classification mapped to GICS, and sub-industries from today's GICS, which was revised in 2018 and 2023. ETF costs are set equal to equity costs, which is conservative. The placebo percentiles are corrected for the number of placebo tests only, not for the variant search, and should be read as evidence about signal timing rather than profitability. Sub-period results are exploratory and each rests on few trades.

## References

<div class="refs">

Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1), 289–300.

Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.

Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95.

Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.

</div>
