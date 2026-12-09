# Study 3: strict selection on a wide universe, and why the forward test cannot be decisive

<div class="byline">Ahmad Rehman · Research note 3 · December 2026 · Pre-registration: docs/preregistration_study3.md (commit 64a9a6a, written before any Study 3 code)</div>

<div class="abstract">

**Summary.** Study 2's one promising pattern was that strict pair selection (false-discovery-rate control plus a persistence filter) made the ±2σ entry beat random timing, but it found too few pairs to trade. Study 3 pre-registered a direct remedy: apply the same strict selection to a much wider universe (the S&P 1500 plus 143 ETFs: 3.3 times as many instruments and about 13 times as many tests per window), then confirm on data from after December 2026. The remedy fails for a structural reason. With ~100,000 tests per window, the Benjamini-Hochberg threshold falls to a median p of 3×10⁻⁶. Only **42 pairs in 16 years** qualify, half of them in a single window (mid-2020), giving 88 trades (5.5 a year). The historical replication shows a mean net return of +4.9 bp per trade (clustered *t* = 0.18), concentrated in 2020–21 (+22 bp; −22 bp in all other years). The placebo percentile is 78, so Study 2's 99.7th-percentile pattern does not replicate. By the pre-registered rules the forward test proceeds, because the mean is positive. But it needs **62,445 trades**, and at the historical rate about 28 will close by the 2031 deadline, giving **~6% power**. The forward test is fully built and will run as registered, but it cannot confirm H3.

</div>

## 1. Design (as registered)

- **Universe.** 1,501 S&P 1500 stocks (S&P 500, MidCap 400, SmallCap 600; current Wikipedia lists) and 143 ETFs in 19 thematic groups. Stocks pair within GICS sectors and ETFs within groups. Dual classes and same-index ETFs are excluded.
- **Selection.** Engle-Granger over 252 days. A pair must pass Benjamini-Hochberg at q = 0.05 across all tests in the window, *and* be cointegrated in the windows ending 126 and 252 days earlier. Hedge ratio and half-life bounds as before. Up to 50 pairs.
- **Trading and costs.** Study 1 rules: ±2σ entry, exit at the mean, a 3-half-life time stop, and a static hedge. Costs by bucket, per side per leg: ETFs 2 bp, S&P 500 3 bp, MidCap 6 bp, SmallCap 11 bp. Borrow is 50 bp a year, or 100 bp for small caps.
- **Part A** is a historical replication (2011–2026). It is used only for a stop rule and to set the forward sample size N\*.
- **Part B** is the confirmatory forward test. Decisions start at the 31 December 2026 close, with frozen selections committed to git. The test is evaluated at N\* trades or on 31 December 2031.

## 2. Part A: historical replication (not confirmatory)

| | Value |
|:--|--:|
| Tests per formation window (median) | 101,659 |
| Benjamini-Hochberg p-value threshold (median) | 3.4 × 10⁻⁶ |
| Pairs selected, 32 windows | 42 (20 in the mid-2020 window; none in 19 windows) |
| Trades / per year | 88 / 5.5 |
| Mean net return per trade (s.d.) | +4.9 bp (245 bp) |
| *t*, clustered by window | 0.18 |
| Hit rate (net) | 46.6% |
| Mean net per trade: 2020–21 windows / all others | +21.8 bp (54 trades) / −22.1 bp (34 trades) |
| Exits by time stop | 78 of 88 |
| Placebo percentile (contrarian / coin flip) | 78 / 73 |
| Selected pairs still cointegrated out of sample | 11.9% |
| Gross P&L / costs | 1.37× |
| Portfolio net Sharpe (NW *t*) | 0.04 (0.16) |

<div class="cap">Table 1. Frozen Study 3 strategy, January 2011 – December 2026, today's constituents (survivorship-biased). Engine check: the placebo's closed-form P&L matches the engine to 2 × 10⁻¹⁶.</div>

<img class="full" src="../results/study3/partA/fdr_squeeze.png" style="width:76%">
<div class="cap">Figure 1. Top: Benjamini-Hochberg threshold per window (log scale). Bottom: pairs that also pass the persistence filter.</div>

**Why widening the universe backfired.** The Benjamini-Hochberg threshold scales with the number of tests. Thirteen times more tests raises the evidence each pair needs by roughly an order of magnitude. Genuinely cointegrated pairs did not become thirteen times more common, because most of the added pairs are unrelated stocks in the same broad sector. So strict selection got *stricter* and found fewer pairs per test, not more. The exception is mid-2020, when the COVID shock made many spreads co-move strongly for a short time and the threshold briefly relaxed by two orders of magnitude. That episode produced most of the trades and all of the profit, the same pattern Studies 1 and 2 found.

**Study 2's signal does not replicate.** Study 2's strict variants beat 99.7–99.9% of random-timing placebos. The frozen Study 3 strategy reaches only the 78th percentile, and 89% of its trades end at the time stop rather than converging. The likeliest explanation is that Study 2's result was a product of its specification search, not a stable property of strict selection.

## 3. Part B: the forward test

**Pre-registered decisions.** The stop rule requires a mean net per-trade return ≤ 0 to halt. It is +4.9 bp, so the forward test proceeds. The sample-size rule sets N\* = ⌈((1.645 + 0.842) × 245 / (0.5 × 4.9))²⌉ = **62,445** trades, because the edge being tested is tiny relative to per-trade noise.

**What that implies.** At 5.5 trades a year, about **28** forward trades will have closed by the 31 December 2031 deadline. The test's power is then about **5.6%** if the true edge is half the historical one, and 6.2% if it equals it. That is barely above the 5% false-positive rate. Whatever the 2031 number shows, it will not separate this strategy from one with no edge. This is a result in its own right: the strategy is **not falsifiable on any practical horizon**, and a "significant" forward result would be about as likely to be luck as a real edge.

**Status.** `forward.py` is complete and tested. A dry run on past decision dates reproduced Part A's trades exactly (pair, dates, P&L and costs). It froze its selections with the late-snapshot deviation flagged. The real ledger starts after the 31 December 2026 close. Running `python forward.py update` then, and every few weeks after, and committing the output, keeps the study honest. The registered evaluation will be run in 2031 and reported whatever it shows.

## 4. What the three studies add up to

| Study | Question | Answer |
|:--|:--|:--|
| 1 | Do cointegration-selected S&P 500 pairs earn out of sample? | No: net Sharpe −0.04; signal worse than random timing; selection mostly picks chance results (7.5% persist). |
| 2 | Can better selection, hedging or universes fix that? (8 pre-registered variants) | No variant passes. Strict selection looked promising per trade but traded too rarely, and gains sit in single sub-periods. |
| 3 | Does strict selection on a much wider universe (13× the tests) trade enough? | No: multiple-testing control scales with the universe, so it trades *less* per test. The promising per-trade signal does not replicate, and no forward test can be decisive. |

Across 24 specifications, three universes and sixteen years (twenty-five for ETFs), the strongest results each earn most of their profit in a single episode: 2020–21 for equities, and the early 2000s for ETF pairs. No edge survives realistic costs and honest multiple-testing control. These studies find no evidence that classic statistical pairs trading on liquid US equities and ETFs is exploitable with public daily data. That matches the decay the literature reports (Do and Faff, 2010; Rad, Low and Faff, 2016), and here it was reached by tests designed to be able to reject that conclusion.

## 5. Limitations

Part A uses today's constituents, so it is survivorship-biased. Study 2 found this immaterial for the S&P 500, but it is untested for small caps, where it is likely larger. The ETF grouping puts Korea and Taiwan under developed countries, against MSCI's classification; this was frozen in the pre-registration and is reported, not changed. The cost buckets are judgement calls. Power is computed under independent trades, which is optimistic if trades cluster. Two bugs were found and fixed while running Part A; neither changes any earlier result. A constant price series crashed the ADF batch (now treated as "no test"), and a Wikipedia footnote was attached to one ticker.

## References

<div class="refs">

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1), 289–300.

Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95.

Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.

Rad, H., Low, R. and Faff, R. (2016). The profitability of pairs trading strategies: distance, cointegration and copula methods. *Quantitative Finance*, 16(10), 1541–1558.

</div>
