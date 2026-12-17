# Cointegrated in sample, random walk out of sample: three tests of statistical pairs trading on US equities and ETFs

<div class="byline">Ahmad Rehman · December 2026 · Working paper · Code, data pipeline and every output: github.com/AhmadRehman1/pairs-trading-backtest</div>

<div class="abstract">

**Abstract.** I test whether classic statistical pairs trading, which selects pairs by Engle-Granger cointegration and trades ±2σ deviations of the spread, earns a reliable profit on US equities and ETFs when traded strictly out of sample. The test is three sequential studies using one walk-forward engine. Studies 2 and 3 were pre-registered before any of their code ran. **Study 1** screens within-sector S&P 500 pairs over 2011–2026 (1,232 trades). It finds a net Sharpe ratio of −0.04, a breakeven cost of 2.1 bp per side, and an entry signal that does *worse* than randomly timed trades. The failure sits in the selection step: in a typical window, 513 pairs pass a 5% test against 393 expected by chance, only 7.5% of selected pairs remain cointegrated out of sample, and their half-life lengthens fourfold. **Study 2** tests eight pre-registered repairs: sub-industry pairing, a persistence filter, false-discovery-rate control, a Kalman hedge, a point-in-time universe and ETF pairs. None passes the bar of a Newey-West *t* ≥ 2 and a deflated Sharpe ratio ≥ 0.95. Strict selection made the entry signal beat 99.7% of random timings, but it traded too rarely to matter. **Study 3** widens the strictly filtered universe to the S&P 1500 plus 143 ETFs. Multiple-testing control scales with the number of tests (about 100,000 per window), so selection becomes stricter still: 42 pairs in 16 years, 88 trades, +4.9 bp per trade (*t* = 0.18). Study 2's signal does not replicate. The registered forward test needs 62,445 trades and will have about 6% power by 2031. Across 24 specifications, no net Sharpe ratio exceeds what the best of 24 zero-edge strategies would show (0.43) by more than noise, and the strongest results each owe most of their profit to a single episode. I find no evidence that this strategy family is exploitable with public daily data. The mechanism is a *selection frontier*: any rule strict enough to pick pairs that stay cointegrated trades too rarely to be profitable or even testable.

</div>

<div class="abstract"><b>Correction (December 2026).</b> The selection step screened each pair on the better of its two Engle-Granger orientations at p &lt; 0.05, while the screening counts and the Benjamini-Hochberg step used one fixed orientation. The screen was therefore more permissive than its stated 5% threshold. The results in this paper are kept as the <b>original specification</b>. Every affected study was rerun with a Šidák-adjusted pair-level p-value, whose calibration was checked by simulation; the corrected and original results are compared in Appendix C and in <code>docs/correction_orientation.md</code>. Individual numbers move in both directions; no conclusion changes.</div>

## 1. Introduction

Pairs trading is the textbook statistical arbitrage. Find two securities whose prices move together, wait for the spread between them to diverge, and bet on convergence. Gatev, Goetzmann and Rouwenhorst (2006, "GGR") documented excess returns of about 11% a year for US equity pairs in 1962–2002. Later work found those profits declining (Do and Faff, 2010) and found that cointegration-based selection performs no better than GGR's distance method (Rad, Low and Faff, 2016). The cointegration version remains the most taught: an Engle-Granger test identifies pairs whose spread is stationary, and an Ornstein-Uhlenbeck (OU) model of that spread sets entry, exit and holding period.

This paper started from a single-pair case study. Coca-Cola and PepsiCo are highly correlated (daily return correlation 0.64) but not cointegrated in any subsample (Engle-Granger *p* = 0.51), and a ±2σ strategy on them lost 34%. One pair is a sample of one. The question here is whether the *method* works: does a systematic screen that trades only pairs that *are* cointegrated in a formation window produce profits that survive genuine out-of-sample trading, realistic costs and honest accounting for how many strategies were tried?

I answer it with three studies, each designed in response to the last:

1. **Study 1, the baseline.** A GGR-style walk-forward screen of within-sector S&P 500 pairs, with every analytic needed to locate a failure: costs and breakeven, a random-entry placebo, factor regressions and selection diagnostics.
2. **Study 2, the repairs.** Eight variants that each target the failure Study 1 identified, pre-registered with a pass/fail criterion that corrects for the number of specifications tried.
3. **Study 3, the remedy and a forward test.** One pre-registered strategy built on Study 2's most promising pattern. It was replicated historically and is frozen for a confirmatory test on data from after December 2026.

The paper makes four contributions. First, it shows the failure *mechanism* directly in the selection step, rather than inferring it from P&L: in-sample cointegration on one year of daily prices is mostly a multiple-testing artefact, and the parameters that rank pairs suffer a winner's curse. Second, it shows that the obvious statistical repairs trade one problem for another. Strict multiple-testing control and persistence filters do select better pairs, but so few that no portfolio-level edge can be established. Widening the universe to compensate makes the control stricter, not looser. I call this trade-off the selection frontier. Third, it shows that the strongest results across 24 specifications and three universes each earn most of their profit in a single episode: 2020–21 for equities, 2002–2010 for ETFs. Fourth, it shows by a pre-registered power calculation that the best surviving candidate is not falsifiable on any practical horizon. That is itself a finding about how much of the backtest literature could ever be confirmed.

Section 2 reviews related work. Section 3 describes the data and the common method. Sections 4–6 report the three studies, Section 7 brings them together, and Sections 8–9 discuss limitations and conclude. Appendix A holds supplementary Study 1 tables. Appendix B is a research log: pre-registrations, deviations, bugs found, and how to reproduce every number.

## 2. Related literature

GGR (2006) introduced the formation/trading design used here: pairs are chosen on 12 months of data by the smallest sum of squared distances between normalised prices, then traded over the next 6 months at a 2σ entry. Do and Faff (2010) extended their sample and found that profits declined over time, holding up mainly in turbulent periods such as 2000–02 and 2007–09. Rad, Low and Faff (2016) compared distance, cointegration and copula selection on US equities over 1962–2014 and found the distance and cointegration methods similar, with both weakening over time. Krauss (2017) surveys the field. Avellaneda and Lee (2010) replace pairs with residuals from a factor model and report strong but declining results over 1997–2007.

On methodology, cointegration testing follows Engle and Granger (1987), with MacKinnon (2010) critical values. The multiple-testing problem at the selection stage is a direct case of what Harvey, Liu and Zhu (2016) discuss for factor discovery. I use Benjamini and Hochberg's (1995) false-discovery-rate control for selection, and Bailey and López de Prado's (2014) deflated Sharpe ratio to evaluate a best-of-many result. What this paper adds is to apply these tools to the selection step itself, to pre-register the repairs, and to report a forward-test power calculation alongside the backtest.

## 3. Data and common methodology

### 3.1 Data and universes

Prices are daily dividend- and split-adjusted closes from Yahoo Finance. Fama-French five-factor and momentum returns come from Kenneth French's data library, and VIX and SPY from Yahoo. Table 1 lists the universes.

| Universe | Used in | Period | Instruments | Tests per window | Costs (bp) |
|:--|:--|:--|--:|--:|:--|
| S&P 500, today's constituents, within GICS sector | S1, S2 (V1–V5) | 2011–2026 | 270 → 490 eligible | 4,051 → 13,280 | 3 / 50 |
| S&P 500, point-in-time membership | S2 (V6) | 2011–2026 | adds 111 former members | – | 3 / 50 |
| 60 ETFs in 5 groups | S2 (V7, V7b) | 2002–2026 | 60 | – | 3 / 50 |
| S&P 1500 + 143 ETFs in 19 groups | S3 | 2011–2026 | 1,161 → 1,622 eligible | 66,475 → 131,460 | 2–11 / 50–100 |

<div class="cap">Table 1. Universes. Tests per window count fixed-orientation Engle-Granger tests in the first and last window (not recorded for V6 and the ETF variants). Costs are bp per side per leg / bp a year borrow on the short leg. A stock is eligible at a decision date only if it has already joined its index and has a complete formation-window history. Dual-class shares of one issuer (GOOG/GOOGL and others) and ETFs tracking the same index are excluded because they are trivially cointegrated. Study 3's cost buckets, per leg: ETFs 2 bp, S&P 500 3 bp, MidCap 6 bp, SmallCap 11 bp; borrow is 100 bp a year for small caps.</div>

The default universe uses *today's* index members, filtered by the date each joined. That removes stocks not yet in the index but keeps survivors only. Study 2's V6 tests how much this matters by rebuilding membership point-in-time (fja05680/sp500) and adding the 111 former members that Yahoo still prices. That raises coverage of the true 2010 index from 56% to 67%; 235 former members have no data, and 24 reused tickers are dropped.

### 3.2 Walk-forward design

Following GGR, a 252-day *formation* window is used to screen pairs and estimate every parameter of the trading rule. The selected pairs are then traded over the next 126 days with those parameters frozen. The window rolls forward 126 days, giving 32 non-overlapping trading periods from January 2011 to December 2026 (50 for the ETF variants from 2002). A signal at day *t*'s close earns returns from *t*+1. The engine is unit-tested for lookahead, and nothing in a trading window is used to design that window's trades.

### 3.3 Selection

For each eligible pair in both orderings, OLS of log *A* on log *B* gives the hedge ratio β. An ADF test with one lag and no constant on the residual gives a MacKinnon *p*-value. The test is vectorised (one batched regression per window) and matches `statsmodels.coint` to eight significant figures. Candidates need *p* < 0.05 in the better of the two orientations (in the original specification; see the correction notice and Appendix C), 0.25 ≤ β ≤ 4, and an OU half-life between 1 and 63 days. A near-zero β means one leg is stationary on its own, which is not a hedged pair. Candidates are ranked on the sum of their *p*-value rank and half-life rank, and the top 20 are traded (50 in Study 3). The repairs in Studies 2 and 3 tighten this step (Sections 5 and 6).

### 3.4 OU model, trading rule and accounting

The formation spread *s* = log *A* − β log *B* is fitted to the exact AR(1) discretisation of an OU process, *s*<sub>t</sub> = *a* + *b s*<sub>t−1</sub> + ε. That gives θ = −ln *b* and a half-life of ln 2/θ. With z = (*s* − μ)/σ from formation moments, a position opens when |z| > 2 and closes when z crosses 0, after **three half-lives** (by which time 87.5% of an expected deviation should have decayed), or at the period end. Each of the 20 slots holds 1/20 of capital whether or not it trades (GGR's committed capital). A trade is long 1/(1+β) of one leg and short β/(1+β) of the other, held without rebalancing. Sharpe ratios, *t*-statistics and breakevens do not depend on this scaling.

### 3.5 Costs and breakeven

The base case is 1 bp commission plus a 2 bp half-spread per execution and leg (3 bp per side), plus a 50 bp a year borrow fee on the short notional. Costs are linear in traded notional, so the breakeven cost per side is exact: *c*\* = (gross P&L − borrow) / notional traded.

### 3.6 Inference

- **Time series.** *t*-statistics use Newey-West standard errors. Sharpe ratios are annualised over all days ("committed"); Study 1 also reports Sharpe over days with a position open.
- **Placebo.** Each real trade keeps its pair, trading window, holding length and cost, but gets a random entry day. Direction follows the sign of z on that day (contrarian) or a coin flip. This is repeated 5,000 times. A closed-form P&L for the placebo is checked against the engine to 10⁻¹⁶. The placebo asks whether the *timing* of the ±2σ signal adds anything.
- **Multiple testing.** The deflated Sharpe ratio (DSR) gives the probability that the true Sharpe ratio is positive, given that this specification is the best of *N* tried. Every specification evaluated anywhere in the programme counts as a trial: 14 in Study 1, 9 in Study 2 and 1 in Study 3. Their dispersion implies the best of 24 *zero-edge* strategies would show an annualised Sharpe ratio of about **0.43** by chance.
- **Pre-registration.** Study 1's primary specification was fixed before results were examined, but it was not formally registered. The designs, success criteria and analysis plans of Studies 2 and 3 were committed to the repository before any of their code ran (Appendix B).

## 4. Study 1: within-sector S&P 500 pairs

**Hypothesis (H1).** Pairs selected on formation-period cointegration and speed of reversion earn positive risk-adjusted returns in the following trading period, net of realistic costs, better than randomly timed trades in the same pairs, and not explained by factor exposure.

### 4.1 Performance

| | Gross | Net of costs |
|:--|--:|--:|
| Annualised return | +0.20% | −0.08% |
| Sharpe, all days / active days | 0.13 / 0.15 | −0.04 / −0.03 |
| *t*-stat, Newey-West | 0.54 | −0.17 |
| Maximum drawdown | −6.7% | −8.2% |
| Trades (per year) / hit rate | 1,232 (77) / 49.5% | 48.1% |
| Avg win / avg loss per trade | +2.26% / −2.11% | +2.25% / −2.13% |
| Average holding / pairs open | 11.8 days / 3.6 of 20 | |
| Breakeven cost per side | 2.13 bp (2.75 bp without borrow) | |

<div class="cap">Table 2. Study 1 primary specification, 3 January 2011 – 8 December 2026. Absolute returns are small because only 3.6 of 20 slots are invested on average; the scale-free figures are the ones to compare.</div>

There is no detectable edge even before costs. A gross *t* of 0.54 over 16 years puts the 95% interval on the Sharpe ratio at roughly 0.13 ± 0.50. Net of 3 bp per side the result is negative. The 2.1 bp breakeven is about equal to the half-spread alone on a typical large-cap name, leaving nothing for commissions or impact. At 10 bp, a common retail assumption, the net Sharpe ratio is −0.38.

### 4.2 Why: selection picks chance results

<img class="full" src="../results/figures/screening.png" style="width:72%">
<div class="cap">Figure 1. Per formation window: pairs with Engle-Granger p < 0.05, the number expected if 5% of tests are false positives, and the number surviving Benjamini-Hochberg control at a 5% false discovery rate.</div>

The screen is a large multiple-testing problem (Figure 1). In an average window 513 of 7,864 within-sector pairs have *p* < 0.05, against **393 expected by chance**. (This count uses one fixed orientation per pair. Trading used the better of the two orientations, which passes 772 pairs per window on the same data; see Appendix C.) Only 2.6 survive Benjamini-Hochberg control at a 5% false discovery rate, and in 19 of 32 windows none do. The top-20 ranking therefore mostly picks the luckiest false positives. The trading-period data confirm it. Only **7.5%** of selected pairs are still cointegrated at 5% when traded, barely above the 5% false-positive rate, and the median trading-period *p*-value is 0.42.

Ranking on speed adds a winner's curse. The formation half-life of selected pairs (median 4.2 days) is the shortest of thousands of noisy estimates, and the same spreads revert with a median half-life of about **16 days** once traded (Figure 2). Because the holding period is set in units of the formation half-life, 81% of trades end at the time stop rather than converging. The 15% that converge gain 4.1% on average; those that time out lose 0.7%.

<div class="figrow" style="width:82%;margin:4pt auto 0 auto"><div><img src="../results/figures/half_life_shrinkage.png"></div><div><img src="../results/figures/holding_vs_half_life.png"></div></div>
<div class="cap">Figure 2. Left: formation versus trading-period OU half-life for all 640 selected pairs. Right: holding period in units of formation half-life; 81% of trades hit the 3-half-life stop.</div>

### 4.3 The signal is worse than random timing

<img class="full" src="../results/figures/placebo.png" style="width:72%">
<div class="cap">Figure 3. Placebo distributions of mean net return per trade, 5,000 draws each. Orange line: actual strategy (−1.7 bp).</div>

The actual strategy sits at the **21st percentile of the contrarian placebo** (Figure 3; one-sided *p* = 0.79). Waiting for a 2σ divergence is, if anything, *worse* than entering a reversion bet at a random time. That fits Section 4.2: a 2σ move in a spread whose relationship has broken is more often the start of a drift than a stretched spring.

### 4.4 Factors, regimes and robustness

The net alpha is −0.17% a year against FF5 plus momentum (*t* = −0.42). Market beta is tiny (0.013) but significant (*t* = 2.5), and the portfolio loses 3 bp a day on the worst 5% of SPY days, when spreads that should be idiosyncratic move together. No VIX regime has a significant edge. Of ten alternative specifications (portfolio size, entry threshold, a stop-loss, a two-year formation, GGR's distance method) and four holding rules, none has a net *t* above 0.7 (Appendix A). Two patterns recur later. Broader portfolios do slightly better (top 50: net Sharpe 0.17). GGR's distance method is at least as good as cointegration screening (Rad, Low and Faff, 2016, find the same). Survivorship does not drive the result: the point-in-time re-run in Study 2 moves the net Sharpe from −0.04 to +0.07 (*t* = 0.30).

**H1 is rejected on every count.** The diagnosis points to the repairs: fewer, economically motivated tests; selection on *repeated* cointegration; and thresholds that account for multiple testing.

## 5. Study 2: can the selection step be repaired?

### 5.1 Design (pre-registered)

Each variant changes one thing from Study 1's primary specification:

| ID | Variant | Change |
|:--|:--|:--|
| V1 | Sub-industry | pairs only within the same GICS sub-industry (fewer, economically closer tests) |
| V2 | Persistence | also cointegrated in the windows ending 126 and 252 days earlier |
| V3 | FDR | *p* must clear the Benjamini-Hochberg threshold at q = 0.05 over all tests that window |
| V4 | V1 + V2 | both |
| V5 | Kalman hedge | random-walk (α, β); δ = 10⁻⁴, observation variance = residual variance |
| V6 | Point-in-time | historical membership plus 111 former members (survivorship check) |
| V7 / V7b | ETFs / + V2 | 60 ETFs in 5 structural groups, 2002–2026 |
| X1 | Kalman, MLE-tuned | *exploratory*, added after V5 failed: δ and noise variance by maximum likelihood |

**Success criterion.** A variant passes only if its net Newey-West *t* ≥ 2 **and** its DSR ≥ 0.95. Each must also be judged on the placebo, out-of-sample cointegration and sub-period stability.

**Deviation.** V5's registered observation variance was the variance of the spread *level*. The filter's forecast errors are far smaller, so the standardised signal had a standard deviation of about 0.25 and rarely reached 2: V5 made 69 trades in 16 years. V5 is reported as registered. X1 fixes the scaling, is labelled exploratory, is excluded from the verdict, and counts as a trial.

### 5.2 Results

| Variant | Net Sharpe | NW *t* | DSR | Trades | Pairs open | Breakeven (bp) | OOS coint. | Placebo pct |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Study 1 primary | −0.04 | −0.17 | – | 1,232 | 3.6 | 2.1 | 7.5% | 21 |
| V1 Sub-industry | 0.19 | 0.85 | 0.15 | 1,164 | 4.3 | 7.5 | 8.0% | 71 |
| V2 Persistence | 0.20 | 0.90 | 0.17 | 372 | 1.6 | 10.6 | 5.9% | 47 |
| V3 FDR | 0.53 | 1.79 | 0.64 | 119 | 0.3 | 37.5 | 9.4% | **99.8** |
| V4 Sub-industry + persistence | 0.04 | 0.17 | 0.05 | 68 | 0.3 | 5.4 | 11.9% | 39 |
| V5 Kalman (as registered) | 0.46 | 1.60 | 0.54 | 69 | 0.06 | 51.4 | 7.5% | **99.96** |
| V6 Point-in-time | 0.07 | 0.30 | 0.07 | 1,243 | 3.6 | 4.6 | 7.2% | 45 |
| V7 ETFs | 0.21 | 1.20 | 0.12 | 1,786 | 4.0 | 7.7 | 7.6% | 94 |
| V7b ETFs + persistence | 0.35 | 1.95 | 0.32 | 127 | 0.2 | 18.3 | 11.1% | **99.9** |
| X1 Kalman MLE (exploratory) | 0.20 | 0.94 | 0.17 | 2,923 | 1.9 | 4.8 | 7.5% | **99.7** |

<div class="cap">Table 3. Net of costs. "Pairs open" is the average number of 20 slots in use. OOS coint. is the share of selected pairs still cointegrated at 5% in their trading window. Placebo pct is the actual mean net return per trade's percentile among 5,000 contrarian random-entry placebos. V7/V7b run 2002–2026; the rest 2011–2026.</div>

**No variant passes.** Two point estimates (V3, V5) exceed the 0.43 best-of-24 benchmark, but their intervals are wide and their DSRs are 0.54–0.64. The persistence diagnostic explains why. No filter raises the out-of-sample cointegration rate above 12%, still far from the near-100% a filter that worked would deliver. Half-life shrinkage eases (about 5–6 → 11 days for V4 and V7b, against 4 → 16) but does not disappear.

<img class="full" src="../results/study2/figures/persistence.png" style="width:60%">
<div class="cap">Figure 4. Share of selected pairs still cointegrated in their trading window, by variant. 5% would be pure chance.</div>

**Strict selection makes the signal real but rare.** This is the one new result. With strict selection (V3, V7b) or an adaptive hedge (V5, X1), the actual trades beat 99.7–99.96% of random-entry placebos. That survives a Bonferroni correction over the 18 placebo tests run, and breakeven costs rise from 2 bp to 18–51 bp. Per-trade edge is no longer a cost problem. The constraint is now *frequency*: these variants hold 0.06–0.3 of 20 slots on average and make 69–127 trades in 16–25 years. X1 shows the trade-off from the other side. A properly scaled Kalman signal trades 2,923 times with a 63% hit rate and a gross Sharpe ratio of 0.55, but it pays costs 2,923 times and nets 0.20.

**The edges that exist are episodic.** Only V1, V5 and V6 are positive in every sub-period they cover (2002–10, 2011–18, 2019–26), and none of them is significant in any. The strongest variants concentrate their gains in one sub-period. ETF pairs earned a net Sharpe ratio of about 0.5 in 2002–2010 and nothing afterwards: Do and Faff's decay, a decade later. V3's entire profit comes from 2020–21, the window in which Study 1 saw Benjamini-Hochberg "discoveries" jump from near zero to 37 (Figure 1). For ETFs, the FF5 + momentum alpha is 0.09% a year (*t* = 0.32), with a small but significant long-large/short-small tilt.

## 6. Study 3: strict selection on a wide universe, and a forward test

### 6.1 Design (pre-registered)

Study 2's promising pattern was high per-trade edge from strict selection, limited by how few pairs qualified. The pre-registered remedy is to apply the same strict rule (Benjamini-Hochberg at q = 0.05 over every test in the window, plus cointegration in the windows ending 126 and 252 days earlier) to a much wider universe. That universe is the S&P 500, MidCap 400 and SmallCap 600, plus 143 ETFs in 19 thematic groups, with up to 50 pairs and costs by liquidity bucket (Table 1). The universe has 3.3 times as many instruments as Study 2's, and about 13 times as many tests per window. The study has two parts:

- **Part A**, a historical replication over 2011–2026. It is not confirmatory. It is used only to apply a stop rule (halt if the mean net per-trade return is ≤ 0) and to set the forward sample size *N*\* for 80% power if the true edge is half the historical one.
- **Part B**, the confirmatory forward test. Decisions start at the 31 December 2026 close, each frozen to the repository before any outcome exists. It is evaluated at *N*\* trades or on 31 December 2031, whichever comes first.

### 6.2 Part A: widening the universe made selection stricter

| | Value |
|:--|--:|
| Tests per formation window (median) | 101,659 |
| Benjamini-Hochberg *p*-value threshold (median) | 3.4 × 10⁻⁶ |
| Pairs selected, 32 windows | 42 (20 in mid-2020; none in 19 windows) |
| Trades / per year | 88 / 5.5 |
| Mean net return per trade (s.d.) / *t* clustered by window | +4.9 bp (245 bp) / 0.18 |
| Mean net per trade: 2020–21 windows / all others | +21.8 bp (54) / −22.1 bp (34) |
| Exits by time stop | 78 of 88 |
| Placebo percentile (contrarian / coin flip) | 78 / 73 |
| Selected pairs still cointegrated out of sample | 11.9% |
| Portfolio net Sharpe (NW *t*) / DSR (24 trials) | 0.04 (0.16) / 0.06 |

<div class="cap">Table 4. Study 3 Part A, January 2011 – December 2026, today's constituents.</div>

<img class="full" src="../results/study3/partA/fdr_squeeze.png" style="width:74%">
<div class="cap">Figure 5. Top: the Benjamini-Hochberg threshold per window (log scale). Bottom: pairs that also pass the persistence filter.</div>

The remedy fails for a structural reason (Figure 5). The Benjamini-Hochberg threshold scales roughly with the number of tests, so 13 times more tests raises the evidence each pair needs by about an order of magnitude. Genuinely cointegrated pairs did not become 13 times more common, because most added pairs are unrelated stocks in the same broad sector. Strict selection therefore got *stricter* and found fewer pairs per test. The exception is mid-2020, when the COVID shock made many spreads co-move strongly for a few months and the threshold briefly relaxed by two orders of magnitude. That window alone supplied 20 of the 42 pairs, and the 2020–21 windows supplied all of the profit. Study 2's placebo result does not replicate (78th percentile, against 99.7+). The likeliest explanation is that it was a product of the specification search, not a stable property of strict selection.

### 6.3 Part B: a forward test that cannot be decisive

The stop rule does not trigger (+4.9 bp > 0), so the forward test proceeds as registered. But the registered sample size is *N*\* = ⌈((1.645 + 0.842) × 245 / (0.5 × 4.9))²⌉ = **62,445 trades**, because the edge is tiny relative to per-trade noise. At 5.5 trades a year about **28** forward trades will have closed by the 2031 deadline. The test's power is then **5.6%** if the true edge is half the historical one, and 6.2% if it equals it: barely above the 5% false-positive rate. A "significant" result in 2031 would be about as likely to be luck as edge. The forward test is built: `forward.py` freezes each decision with the prices it was made at, and it reproduced Part A's trades exactly in a dry run on past dates. It will run and be reported as registered. Its main value is already known, though: the best surviving candidate is not falsifiable on a practical horizon.

## 7. Synthesis

<img class="full" src="../results/synthesis/sharpe_vs_frequency.png" style="width:78%">
<div class="cap">Figure 6. All 24 specifications evaluated in the three studies: net Sharpe ratio against trades per year. Dashed line: the expected best Sharpe ratio of 24 zero-edge strategies with the same dispersion. No specification has |NW t| above 1.95.</div>

Figure 6 puts every specification tried on one chart. Two facts stand out. First, the cloud sits around zero and spreads out as trading thins: the high-Sharpe points are the ones with the fewest trades. Only V3 and V5 clear the best-of-24 benchmark, and only by noise-sized margins (DSR 0.64 and 0.54). Second, the frequent traders (Study 1 and its variants, V1, V6, V7, X1) cluster between −0.4 and +0.2.

<img class="full" src="../results/synthesis/episodes.png" style="width:84%">
<div class="cap">Figure 7. Yearly net return of the main specifications, each row scaled by its own yearly standard deviation (blue positive, orange negative, grey not running). The strongest variants earn mostly in one episode: 2020–21 for equities, 2002–2010 for ETFs.</div>

Figure 7 shows *when* the money was made. V3, V5 and Study 3 make their best year in 2020 or 2021 (2020 alone is about half of V5's total), and the ETF variants make theirs in 2002–03. Only weak, insignificant specifications earn evenly across the sample.

Four lessons follow, and they generalise beyond this strategy.

1. **Selection is a multiple-testing problem, and an unadjusted screen selects noise.** Testing thousands of pairs at 5% guarantees hundreds of discoveries whether or not any relationship exists. Ranking those discoveries picks the most extreme false positives. The out-of-sample cointegration rate (5.9–11.9% across Study 1, the Study 2 variants and Study 3, against 5% by chance) is the most direct measure of this, and it is rarely reported.
2. **Parameters estimated during selection inherit a winner's curse.** Selected half-lives were four times shorter in formation than when traded. Any rule that scales holding periods, stops or position sizes by a selection-stage estimate builds in that bias.
3. **There is a selection frontier.** Strict selection (FDR control, persistence) produces pairs whose signal beats random timing, but so few that portfolio-level significance is out of reach. Loose selection trades often, but on noise. Widening the universe does not escape the frontier, because the multiple-testing correction scales with it. In mid-2020, a common shock briefly produced many strongly co-moving pairs. That made a strict rule productive for one window, which is exactly why it cannot be relied on.
4. **A backtest's surviving candidate may be untestable.** The power calculation turns "promising but not significant" into a concrete statement: confirming this edge would take more than 11,000 years at its trading rate. Reporting that number is more honest than reporting the point estimate.

## 8. Limitations

- **Survivorship.** Studies 1 and 3 use today's constituents. The point-in-time check (V6) found the bias immaterial for the S&P 500, but 235 former members have no data. For Study 3's small caps the bias is untested and likely larger. It would probably flatter the strategy rather than hide an edge.
- **Execution.** Fills are at the signal day's close with fixed costs and no market impact. Borrow is a flat general-collateral rate. Real hard-to-borrow names cost more and can be recalled. Every one of these would lower net returns.
- **Data.** Yahoo Finance adjusted closes are not independently verified. Sectors for former members are mapped from Yahoo's scheme to GICS, and sub-industries use today's GICS, which was revised in 2018 and 2023. Factor data end in October 2026.
- **Scope.** The conclusions cover Engle-Granger and distance selection with a ±2σ rule on daily data. They say nothing about intraday pairs, structurally linked instruments (dual listings, ETF versus basket), factor-residual statistical arbitrage, or alternative data.
- **Power.** Sixteen years of daily data cannot distinguish a true Sharpe ratio of 0.2–0.3 from zero. The conclusion is "no economically useful, demonstrable edge", not "exactly zero".
- **Research degrees of freedom.** Study 1 was specified in advance but not registered, and Study 2's sub-period table and X1 were added after results were seen. Both are labelled exploratory. The trial count of 24 includes every specification run, but it cannot include the choices that shaped the programme itself.

## 9. Conclusion

Classic cointegration pairs trading on liquid US equities and ETFs did not produce a reliable edge in any of three studies, 24 specifications or three universes over 2002–2026, after realistic costs and honest accounting for the search. The failure is not a tuning problem. In-sample cointegration on a year of daily data mostly reflects multiple testing. The repairs that select genuinely better pairs find too few of them, and the largest profits that do appear belong to single episodes. The most useful output of the programme may be the method rather than the verdict: pre-registered repairs, a placebo for signal timing, out-of-sample selection diagnostics, a deflated Sharpe ratio across every trial, and a forward-test power calculation. That combination separated a real-looking per-trade signal from a tradeable strategy, and it showed when a further test would be uninformative before running it.

## References

<div class="refs">

Avellaneda, M. and Lee, J.-H. (2010). Statistical arbitrage in the US equities market. *Quantitative Finance*, 10(7), 761–782.

Bailey, D. and López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1), 289–300.

Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95.

Engle, R. and Granger, C. (1987). Co-integration and error correction. *Econometrica*, 55(2), 251–276.

Fama, E. and French, K. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.

Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.

Harvey, C., Liu, Y. and Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.

Krauss, C. (2017). Statistical arbitrage pairs trading strategies: review and outlook. *Journal of Economic Surveys*, 31(2), 513–545.

MacKinnon, J. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper 1227.

Newey, W. and West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

Rad, H., Low, R. and Faff, R. (2016). The profitability of pairs trading strategies: distance, cointegration and copula methods. *Quantitative Finance*, 16(10), 1541–1558.

</div>

## Appendix A. Supplementary Study 1 results

| Variant | Gross Sharpe | Net Sharpe | Net NW *t* | Net max DD | Trades | Breakeven (bp) |
|:--|--:|--:|--:|--:|--:|--:|
| Primary | 0.13 | −0.04 | −0.17 | −8.2% | 1,232 | 2.1 |
| Top 5 / Top 10 pairs | 0.13 / 0.07 | 0.02 / −0.07 | 0.09 / −0.28 | −11.5% / −10.6% | 318 / 627 | 3.7 / 1.3 |
| Top 50 pairs | 0.37 | 0.17 | 0.70 | −4.3% | 3,002 | 6.0 |
| Entry 1.5σ / 2.5σ | 0.10 / 0.14 | −0.11 / −0.02 | −0.44 / −0.07 | −10.1% / −7.7% | 1,607 / 1,010 | 1.1 / 2.6 |
| Stop-loss at 3σ | −0.13 | −0.37 | −1.58 | −8.2% | 1,249 | −2.1 |
| 2-year formation | 0.04 | −0.08 | −0.32 | −9.8% | 905 | 0.3 |
| Distance (GGR): no cap / OU cap | 0.17 / 0.29 | −0.02 / 0.07 | −0.07 / 0.29 | −9.2% / −3.4% | 848 / 953 | 2.5 / 4.4 |

<div class="cap">Table A1. Sensitivity analysis, one change at a time from the primary specification.</div>

| Holding rule | Net ann. | Net Sharpe | NW *t* | Avg days | Breakeven (bp) |
|:--|--:|--:|--:|--:|--:|
| OU: 2 × half-life | −0.02% | −0.01 | −0.02 | 8.3 | 2.9 |
| **OU: 3 × half-life (primary)** | −0.08% | −0.04 | −0.17 | 11.8 | 2.1 |
| OU: 5 × half-life | −0.30% | −0.14 | −0.59 | 18.0 | −0.7 |
| Fixed 30 days | −0.57% | −0.23 | −0.99 | 23.7 | −4.5 |
| No cap (GGR) | −1.34% | −0.34 | −1.45 | 54.1 | −16.1 |

<div class="cap">Table A2. Holding rules. Shorter caps help because a spread that has not reverted when the formation half-life says it should have is more likely to have broken. No rule rescues the strategy.</div>

| | Alpha (ann.) | Mkt−RF | SMB | HML | RMW | CMA | MOM | *R*² |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SPY only | −0.19% (−0.47) | 0.015 (2.82) | | | | | | 0.024 |
| FF5 + momentum | −0.17% (−0.42) | 0.013 (2.50) | −0.002 (−0.54) | 0.009 (1.80) | −0.003 (−0.67) | −0.011 (−1.60) | 0.001 (0.21) | 0.027 |

<div class="cap">Table A3. Study 1 daily net returns on factor returns, Newey-West t-statistics in brackets, N = 3,981 days. By prior-day VIX, net Sharpe ratios are −0.01 (VIX < 15), −0.19 (15–25) and 0.33 (> 25, t = 0.45).</div>

<img class="full" src="../results/figures/equity_drawdown.png" style="width:62%">
<div class="cap">Figure A1. Study 1 cumulative return and drawdown, gross and net.</div>

## Appendix B. Research log and reproducibility

**Pre-registrations.** Study 2: `docs/preregistration_study2.md`, commit 1eb86eb. Study 3: `docs/preregistration_study3.md`, commit 64a9a6a. Both were committed before any code for that study ran. The repository history shows the order.

**Deviations and post-hoc additions.**

- V5's observation variance was mis-specified at registration. V5 is reported as registered; X1, which fixes it, is labelled exploratory.
- Study 2's sub-period table was added after the results were seen and is labelled exploratory.
- **Orientation correction (December 2026).** Candidates were screened on the better of two Engle-Granger orientations, while counts and BH used one fixed orientation. All Engle-Granger specifications were rerun with a Šidák-adjusted pair-level p-value, and the original specification was rerun on the same data for comparison (Appendix C). The Study 3 forward test was amended before its first decision date to use the corrected rule (Amendment 1 to its pre-registration).
- Study 3's ETF grouping puts Korea and Taiwan with developed markets, against MSCI's classification. This was frozen at registration and is reported unchanged.

**Bugs found while running Study 3** (neither changes an earlier result):

- A constant price series made the batched ADF regression singular. It is now treated as "no test".
- A Wikipedia footnote marker was attached to one ticker.

**Checks.** Twenty-four unit tests cover:

- the Engle-Granger implementation against statsmodels;
- OU recovery on simulated data;
- the Benjamini-Hochberg procedure;
- no-lookahead timing and time stops;
- cost linearity and breakeven;
- the placebo's closed-form P&L against the engine;
- Kalman tracking and causality;
- the persistence filter;
- the deflated Sharpe ratio;
- per-leg costs and degenerate inputs;
- the pair-level p-value: the original specification reproduces the pre-correction code, the corrected one uses the adjusted p-value for the cut, BH and counts, and its null rejection rate.

The engine's defaults reproduce Study 1 trade-for-trade. The forward-test harness reproduced Part A's trades exactly in a dry run.

**Reproducing.** These commands regenerate every table and figure. Prices are downloaded and cached on first run.

- `python research.py` (Study 1)
- `python research2.py` (Study 2)
- `python research3.py` (Study 3 Part A)
- `python synthesis.py` (Section 7)
- Each of the four commands above takes `--spec corrected` (default since the correction, writes `results/corrected/`), `--spec original_rerun` (original selection, writes `results/original_rerun/`) or `--spec original` (original selection, overwrites the published results)
- `python calibration.py` (null and power simulations for the pair-level p-value)
- `python forward.py update` (daily, from 31 December 2026), then `status` and `evaluate`
- `python -m pytest -q`
- `python docs/build_note.py` (builds the PDFs)

## Appendix C. Correction: pair-level p-value

Engle-Granger was run in both orientations of each pair and the better one was traded, so each pair had two chances to pass a nominal 5% test. Under the null, the better-orientation p-value falls below 0.05 for 6.4–10.7% of pairs across ten simulated processes (8.6% for independent random walks over 252 days). The correction uses p<sub>pair</sub> = 1 − (1 − min(p₁, p₂))² for the cut, the Benjamini-Hochberg step and the counts. In simulation its rejection rate is below that of a single fixed-orientation test in all 20 null cases, but not always below 5%: under GARCH volatility clustering it is 5.9%, because the Engle-Granger test itself over-rejects there (6.3%). It costs power: a pair with a 10-day half-life passes 35% of the time instead of 50% over one year.

All Engle-Granger specifications were rerun on data downloaded on 16 December 2026, once with each rule. Both columns below use the same data; the published results above are the original rule on the original data.

| | Original (rerun) | Corrected |
|:--|--:|--:|
| Study 1: pairs passing per window (393 expected by chance) | 513 fixed / 772 traded rule | 424 |
| Study 1: net Sharpe (NW *t*), trades | −0.04 (−0.18), 1,233 | −0.02 (−0.08), 1,237 |
| Study 1: selected pairs cointegrated out of sample | 7.3% | 7.3% |
| Study 2 V3 FDR: net Sharpe (*t*), DSR | 0.53 (1.79), 0.64 | 0.38 (1.55), 0.46 |
| Study 2 V6 point-in-time: net Sharpe (*t*) | 0.07 (0.29) | 0.18 (0.75) |
| Study 2 V7b ETFs + persistence: net Sharpe (*t*), DSR | 0.36 (2.00), 0.34 | 0.32 (1.95), 0.33 |
| Study 2 variants passing the bar | 0 of 8 | 0 of 8 |
| Study 3 Part A: trades, mean net per trade (*t*) | 48, +20.4 bp (0.51) | 43, +35.3 bp (1.06) |
| Study 3 Part A: *N*\* | 4,184 | 1,396 |
| Largest \|*t*\| of 24 trials / SR₀ | 2.00 / 0.43 | 1.95 / 0.41 |

<div class="cap">Table C1. Original versus corrected selection, same data (sample to 16 December 2026). Full tables: docs/correction_orientation.md.</div>

The correction lowers the net Sharpe ratio of most specifications and raises it for some (V6, Study 1, Study 3), as expected when a selection rule changes which marginal pairs are traded. The original-rule rerun does not reproduce the published Study 3 Part A (48 trades against 88, with about 23% fewer tests per window): the wide universe is rebuilt from current constituent lists and price histories, and with so few selected pairs its per-trade figures are sensitive to the data vintage. No conclusion of the paper changes: no specification passes, no *t*-statistic across 24 trials exceeds about 2, and selected pairs still mostly stop being cointegrated once traded.
