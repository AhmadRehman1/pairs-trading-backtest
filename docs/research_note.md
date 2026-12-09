# Cointegrated in-sample, random walk out-of-sample: a walk-forward test of within-sector pairs trading in the S&P 500, 2011–2026

<div class="byline">Ahmad Rehman · Research note · December 2026 · Code and full outputs: github.com/AhmadRehman1/pairs-trading-backtest</div>

<div class="abstract">

**Summary.** I test whether pairs selected by cointegration within GICS sectors of the S&P 500 earn a reliable profit when traded strictly out of sample. Using a Gatev, Goetzmann and Rouwenhorst (2006) formation/trading design rolled forward 32 times over 2011–2026 (1,232 trades), the top-20 portfolio earns a gross Sharpe ratio of 0.13 (Newey-West *t* = 0.54) and **−0.04 net of costs** (*t* = −0.17). The edge disappears at **2.1 bp per side** of execution cost, below a realistic 3 bp. Randomly timed trades in the same pairs do *better* than the ±2σ signal (real result at the 21st percentile of 5,000 placebo draws). The cause is visible in the selection step: in a typical window, 513 of ~7,900 within-sector pairs pass the 5% test against 393 expected by chance; only 7.5% of selected pairs are still cointegrated in their trading period; and their median half-life lengthens from 4 days to 16. None of 10 alternative specifications is significant. The single-pair finding that motivated this work (KO/PEP correlated but not cointegrated) generalises: in-sample cointegration in large-cap US equities is mostly a multiple-testing artefact.

</div>

## 1. Hypothesis and motivation

An earlier single-pair study of Coca-Cola and PepsiCo found the pair highly correlated (daily return correlation 0.64) but not cointegrated in any subsample (Engle-Granger *p* = 0.51 full sample). A ±2σ z-score strategy on it lost 34%. One pair is a sample of one, so the question here is whether the *method* works: does a systematic screen that selects only pairs that *are* cointegrated in a formation window produce profits that survive genuine out-of-sample trading?

**H1.** Within-sector S&P 500 pairs selected on formation-period cointegration and mean-reversion speed earn positive risk-adjusted returns in the following trading period, (a) net of realistic transaction and borrow costs, (b) better than randomly timed trades in the same pairs, and (c) not explained by market or Fama-French factor exposure.

The primary specification below was fixed before any results were examined; Section 3.7 reports alternatives as sensitivity analysis only.

## 2. Data and method

**Universe and data.** Current S&P 500 constituents with GICS sectors (Wikipedia, 503 tickers) and daily dividend- and split-adjusted closes from Yahoo Finance, January 2010 to December 2026. At each decision date a stock is eligible only if it had already joined the index (using the listed date added) and has a complete price history over the formation window. Dual-class shares of the same issuer (GOOG/GOOGL, FOX/FOXA, NWS/NWSA) are excluded, since they are trivially cointegrated. The eligible universe grows from 270 to 490 stocks; the number of within-sector pairs tested per window grows from 4,051 to 13,280.

**Walk-forward design.** Following GGR (2006): a 252-day *formation* window is used to screen pairs and estimate every parameter of the trading rule, and the selected pairs are then traded over the next 126 days (the *trading* window) with those parameters frozen. The window then rolls forward 126 days, giving 32 non-overlapping trading periods from January 2011 to December 2026. Every trade occurs after the data used to design it.

**Selection.** For every within-sector pair, in both orderings, I run the Engle-Granger two-step test: OLS of log *A* on log *B* gives the hedge ratio β, and an ADF test (one lag) on the residual gives a MacKinnon *p*-value. The implementation is vectorised and matches `statsmodels.coint` to eight significant figures (unit-tested). Candidates must have *p* < 0.05, 0.25 ≤ β ≤ 4 (a near-zero β means one stock is stationary on its own, which is not a hedged pair), and an Ornstein-Uhlenbeck half-life between 1 and 63 days. Candidates are ranked on the sum of their *p*-value rank and half-life rank, and the top 20 are traded.

**OU model and holding period.** The formation spread *s* = log *A* − β log *B* is fitted to the exact discretisation of an OU process, *s*<sub>t</sub> = *a* + *b s*<sub>t−1</sub> + ε, giving θ = −ln *b* and half-life ln 2/θ. A position that has not converged after **3 half-lives** is closed (under the OU model, 87.5% of an expected deviation has decayed by then; failure to converge is evidence the model no longer holds). This replaces the arbitrary 30-day cap of the earlier study.

**Trading rule and accounting.** z = (*s* − μ)/σ with μ, σ from formation. Enter when |z| > 2, exit when z crosses 0, at the time stop, or at the end of the trading period. A signal at day *t*'s close earns returns from *t*+1 (no lookahead; unit-tested). Each of the 20 slots gets 1/20 of capital whether or not it trades (GGR's committed-capital convention). A trade buys 1/(1+β) of one leg and sells β/(1+β) of the other, so gross exposure equals slot capital; legs are held without rebalancing. GGR's $1-long/$1-short convention would double returns and costs but leave Sharpe ratios, *t*-statistics and breakeven costs unchanged.

**Costs.** Per execution and leg: 1 bp commission plus a 2 bp half-spread (quoted spreads on S&P 500 names are typically 2–5 bp), i.e. **3 bp per side**, plus **50 bp a year** borrow fee on the short leg's notional. Because costs are linear in traded notional, the breakeven cost is solved exactly: *c*\* = (gross P&L − borrow) / notional traded.

**Analytics.** Two Sharpe ratios are reported. The earlier study computed Sharpe over all days including flat days at zero, which understates the volatility borne while a position is on; *committed* Sharpe (all days) is the investor's view, and *active* Sharpe uses only days with at least one open pair. *t*-statistics use Newey-West standard errors, since positions persist and returns are autocorrelated. The placebo, factor and regime tests are described with their results.

## 3. Results

### 3.1 Headline performance

| | Gross | Net of costs |
|:--|--:|--:|
| Total return, 2011–2026 | +3.2% | −1.3% |
| Annualised return | +0.20% | −0.08% |
| Sharpe, committed (all days) | 0.13 | −0.04 |
| Sharpe, active days only | 0.15 | −0.03 |
| *t*-stat, mean daily return (Newey-West) | 0.54 | −0.17 |
| Maximum drawdown | −6.7% | −8.2% |
| Trades (per year) | 1,232 (77) | |
| Hit rate | 49.5% | 48.1% |
| Avg win / avg loss per trade | +2.26% / −2.11% | +2.25% / −2.13% |
| Average holding period | 11.8 days | |
| Days with a pair open / avg pairs open | 91% / 3.6 of 20 | |
| Turnover (notional / capital, per year) | 7.8× | |

<div class="cap">Table 1. Primary specification, 3 January 2011 – 8 December 2026, 4,007 trading days. Absolute returns are small because on average only 3.6 of the 20 slots are invested at 1× gross exposure; the scale-free figures (Sharpe, t, breakeven) are the ones to compare.</div>

<img class="full" src="../results/figures/equity_drawdown.png" style="width:66%">
<div class="cap">Figure 1. Cumulative return and drawdown. The gross curve is a random walk around zero; the largest loss comes in March 2020, when spreads widened together.</div>

The strategy has no detectable edge even before costs. A gross *t* of 0.54 over 16 years means the 95% confidence interval on the annualised Sharpe ratio is roughly 0.13 ± 0.50. The data can rule out a Sharpe ratio much above 0.6, but cannot distinguish what remains from zero. The flat-day correction to the Sharpe ratio matters little here (0.13 vs 0.15) because some pair is open on 91% of days; it mattered much more for the single-pair study, where the position was flat for 41% of days.

### 3.2 Transaction costs and breakeven

Cumulative gross P&L of 3.4% (summed daily returns) is outweighed by 3.7% of execution costs and 0.8% of borrow. Solving for the breakeven gives **2.13 bp per side** with borrow, or 2.75 bp without it. This is below the 3 bp base case and about equal to the half-spread alone on a typical large-cap name (1–2.5 bp), leaving essentially nothing to pay commissions or market impact. Each 1 bp of cost per side lowers the Sharpe ratio by about 0.05 (`results/tables/cost_sensitivity`). At 10 bp, a common retail assumption, the Sharpe ratio is −0.38.

### 3.3 Why: the selected relationships do not persist

<img class="full" src="../results/figures/screening.png" style="width:74%">
<div class="cap">Figure 2. Per formation window: pairs with Engle-Granger p < 0.05, the number expected under the null if 5% of tests are false positives, and the number surviving a Benjamini-Hochberg 5% false discovery rate.</div>

The screen is a large multiple-testing problem. In an average window, 513 of 7,864 within-sector pairs have *p* < 0.05, against **393 expected by chance**. Only 2.6 pairs on average survive Benjamini-Hochberg control at a 5% false discovery rate, and in 19 of 32 windows none do (Bonferroni: 0.8). Pairs share stocks and sector shocks, so the tests are positively correlated and the count of discoveries is very noisy. The spikes in 2020–21 and 2025–26 are consistent with that rather than with a sudden increase in genuine relationships. The top-20 ranking therefore mostly picks the luckiest of the false positives.

Out of sample, the trading-period data confirm this. Only **7.5%** of selected pairs are still cointegrated at 5% in their trading window (close to the 5% false-positive rate), and the median trading-period *p*-value is 0.42. The ranking also suffers a winner's curse on speed: the formation half-life (median 4.2 days) is the shortest of thousands of noisy estimates, and the same spreads revert with a median half-life of about **16 days** once traded (Figure 3). KO/PEP was never selected in any of the 32 windows.

<div class="figrow" style="width:82%;margin:4pt auto 0 auto"><div><img src="../results/figures/half_life_shrinkage.png"></div><div><img src="../results/figures/holding_vs_half_life.png"></div></div>
<div class="cap">Figure 3 (left). Formation versus trading-period OU half-life for all 640 selected pairs. Figure 4 (right). Holding period in units of formation half-life: 81% of trades hit the 3-half-life time stop rather than converging.</div>

### 3.4 Holding period from the OU model

The holding rule shows the same shrinkage. Only 189 trades (15%) converge, gaining 4.1% on average; 996 (81%) hit the time stop, losing 0.7% on average. Table 2 compares holding rules. The OU-derived cap beats both the earlier fixed 30-day cap and GGR's hold-until-convergence rule. Shorter caps help because the longer a trade stays open after the formation half-life implies it should have reverted, the more likely it is that the relationship has broken. But no holding rule rescues the strategy: the best (2 half-lives) is still breakeven net. Its advantage over the primary specification was found after the fact, so it is not adopted.

| Holding rule | Gross ann. | Net ann. | Net Sharpe | NW *t* | Avg days | Breakeven (bp) |
|:--|--:|--:|--:|--:|--:|--:|
| OU: 2 × half-life | +0.26% | −0.02% | −0.01 | −0.02 | 8.3 | 2.9 |
| **OU: 3 × half-life (primary)** | +0.20% | −0.08% | −0.04 | −0.17 | 11.8 | 2.1 |
| OU: 5 × half-life | 0.00% | −0.30% | −0.14 | −0.59 | 18.0 | −0.7 |
| Fixed 30 days (KO/PEP study) | −0.27% | −0.57% | −0.23 | −0.99 | 23.7 | −4.5 |
| No cap (GGR) | −0.95% | −1.34% | −0.34 | −1.45 | 54.1 | −16.1 |

<div class="cap">Table 2. Holding-rule comparison; all other settings as in the primary specification. A negative breakeven means the rule loses money before execution costs.</div>

### 3.5 Placebo test

For each of the 1,232 real trades I keep the pair, the trading window and the holding length, but draw a random entry day, charge the same cost, and recompute the mean net return per trade; this is repeated 5,000 times. In the *contrarian* placebo, direction follows the sign of the z-score on the random day (bet on reversion, but without waiting for 2σ). In the *coin-flip* placebo, direction is random.

<img class="full" src="../results/figures/placebo.png" style="width:74%">
<div class="cap">Figure 5. Placebo distributions of mean net return per trade (5,000 draws each); orange line = actual strategy (−1.7 bp).</div>

The actual strategy (−1.7 bp per trade) sits at the **21st percentile of the contrarian placebo** (mean +4.7 bp; one-sided *p* = 0.79): waiting for a 2σ divergence is, if anything, *worse* than entering a mean-reversion bet at a random time. That fits Section 3.3: a 2σ move in a spread whose relationship has broken is more often the start of a drift than a stretched spring. Against coin-flip direction the strategy is at the 76th percentile (*p* = 0.24), so there is a weak, insignificant contrarian tendency in these spreads, but the signal adds nothing to it.

### 3.6 Market neutrality and volatility regimes

| | Alpha (ann.) | Mkt−RF | SMB | HML | RMW | CMA | MOM | *R*² |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SPY only | −0.19% (−0.47) | 0.015 (2.82) | | | | | | 0.024 |
| FF5 + momentum | −0.17% (−0.42) | 0.013 (2.50) | −0.002 (−0.54) | 0.009 (1.80) | −0.003 (−0.67) | −0.011 (−1.60) | 0.001 (0.21) | 0.027 |

<div class="cap">Table 3. Daily net returns regressed on factor returns; Newey-West t-statistics in brackets; N = 3,981 days (factor data end October 2026).</div>

There is no alpha to explain away: the intercept is insignificant with or without factors. The portfolio is close to market-neutral but not exactly so. Its market beta is tiny (0.013) yet statistically significant, and its returns are asymmetric: on the worst 5% of SPY days it loses 3.0 bp a day on average against +0.13 bp on other days. That is the predicted failure mode: in sell-offs, correlations converge and spreads that should be idiosyncratic move together.

| VIX regime (prior close) | Days | Ann. return | Ann. vol | Sharpe | NW *t* |
|:--|--:|--:|--:|--:|--:|
| Low (< 15) | 1,455 | −0.02% | 1.3% | −0.01 | −0.03 |
| Medium (15–25) | 2,054 | −0.31% | 1.6% | −0.19 | −0.53 |
| High (> 25) | 498 | +0.77% | 2.3% | 0.33 | 0.45 |

<div class="cap">Table 4. Net performance by VIX regime. The regime is set by the previous day's close, so it is known before the return is earned.</div>

High-VIX days show higher volatility and a higher point estimate, consistent with wider dislocations to trade, but with 498 days and *t* = 0.45 this is noise. No regime has a significant edge.

### 3.7 Robustness

| Variant | Gross Sharpe | Net Sharpe | Net NW *t* | Net max DD | Trades | Breakeven (bp) |
|:--|--:|--:|--:|--:|--:|--:|
| Primary | 0.13 | −0.04 | −0.17 | −8.2% | 1,232 | 2.1 |
| Top 5 / Top 10 pairs | 0.13 / 0.07 | 0.02 / −0.07 | 0.09 / −0.28 | −11.5% / −10.6% | 318 / 627 | 3.7 / 1.3 |
| Top 50 pairs | 0.37 | 0.17 | 0.70 | −4.3% | 3,002 | 6.0 |
| Entry 1.5σ / 2.5σ | 0.10 / 0.14 | −0.11 / −0.02 | −0.44 / −0.07 | −10.1% / −7.7% | 1,607 / 1,010 | 1.1 / 2.6 |
| Stop-loss at 3σ | −0.13 | −0.37 | −1.58 | −8.2% | 1,249 | −2.1 |
| 2-year formation | 0.04 | −0.08 | −0.32 | −9.8% | 905 | 0.3 |
| Distance (GGR): no cap / OU cap | 0.17 / 0.29 | −0.02 / 0.07 | −0.07 / 0.29 | −9.2% / −3.4% | 848 / 953 | 2.5 / 4.4 |

<div class="cap">Table 5. Sensitivity analysis, one change at a time from the primary specification. The 2-year formation variant starts trading in 2012.</div>

No variant has a net *t*-statistic above 0.7, and the best of the ten is exactly what a search over ten noise strategies would be expected to produce. Two patterns are worth noting. Broader portfolios (top 50) do slightly better, consistent with diversifying away pair-specific breakdowns, and their breakeven rises to 6 bp. GGR's distance method is at least as good as cointegration screening: matching normalised price paths is less prone to fitting noise than estimating a hedge ratio and testing its residual. A stop-loss hurts, as it did in the single-pair study: it realises losses on divergences that later partially revert.

## 4. Discussion

H1 is rejected on all three counts. There is no significant gross profit, the net result is negative at realistic costs, the entry signal underperforms random timing, and there is no factor-adjusted alpha. The result fits the literature: Do and Faff (2010) document the decline of GGR's distance-method profits after the early 2000s, and Rad, Low and Faff (2016) find cointegration-based selection performs similarly to the distance method, with both weakening over time. The contribution here is to show the mechanism directly in the selection step, rather than inferring it from P&L. In-sample cointegration on one year of daily large-cap prices has almost no out-of-sample persistence (7.5% versus a 5% false-positive rate), and the half-life used to set both rank and holding period is shrunk fourfold by selection.

This is the KO/PEP lesson at scale. The earlier study found a pair that was correlated but not cointegrated. Here, the pairs that *were* cointegrated in-sample behave out of sample much like KO/PEP did: their spreads drift. Passing a 5% test once, out of thousands of tries, is not evidence of a stable economic relationship.

What would plausibly work better follows from the diagnosis: fewer, economically motivated tests (same sub-industry, common business drivers) instead of an exhaustive sector screen; selection on *repeated* cointegration across several past windows, which directly targets persistence; and multiple-testing-aware thresholds (Harvey, Liu and Zhu, 2016). Each of these should be specified in advance and tested in the same walk-forward framework.

## 5. Limitations

- **Survivorship bias.** The universe is today's constituents, filtered by date added. This removes stocks that were not yet in the index, but companies that have since left the index (often after poor performance or mergers) are missing. *Update (Study 2):* re-running on point-in-time membership, adding the 111 former members Yahoo still prices, moved the net Sharpe from −0.04 to +0.07 (*t* = 0.30). The bias does not drive the conclusion, though delisted names without Yahoo data are still missing.
- **Execution.** Trades fill at the signal day's close with a fixed cost. Real fills face market impact and the close-to-close assumption ignores the auction. Borrow costs are a flat general-collateral rate; hard-to-borrow names cost more and can be recalled.
- **Parameters.** Formation and trading lengths, the 2σ entry, the 3-half-life cap and the ranking rule follow convention and were fixed in advance. Section 3.7 explores some alternatives, but the space is far from exhausted, and exhausting it would create its own multiple-testing problem.
- **Capital efficiency.** On average only 3.6 of 20 slots are active, so absolute returns are small. Recycling idle capital would scale returns and costs alike and leave the Sharpe ratio, *t*-statistics and breakeven unchanged.
- **Statistical power.** Sixteen years of daily data cannot distinguish a true Sharpe ratio of 0.2–0.3 from zero. The conclusion is "no economically useful edge", not "exactly zero".
- **Data.** Yahoo Finance adjusted closes, without independent verification; factor data end in October 2026, so regressions omit the last five weeks.

## References

<div class="refs">

Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B*, 57(1), 289–300.

Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal*, 66(4), 83–95.

Engle, R. and Granger, C. (1987). Co-integration and error correction. *Econometrica*, 55(2), 251–276.

Fama, E. and French, K. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.

Gatev, E., Goetzmann, W. and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies*, 19(3), 797–827.

Harvey, C., Liu, Y. and Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.

MacKinnon, J. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper 1227.

Newey, W. and West, K. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

Rad, H., Low, R. and Faff, R. (2016). The profitability of pairs trading strategies: distance, cointegration and copula methods. *Quantitative Finance*, 16(10), 1541–1558.

</div>
