# Pairs Trading Research: three out-of-sample tests of cointegration pairs trading

This project started as a single-pair backtest of Coca-Cola and PepsiCo. That study found the
pair correlated but not cointegrated, and the strategy lost money (see `legacy/`). One pair is
a sample of one, so this version tests the **method** on many pairs: screen every within-sector
S&P 500 pair for cointegration, trade the best ones strictly out of sample, and check whether
anything survives costs, a placebo test and factor adjustment.

**Start with the combined paper: [`docs/paper.pdf`](docs/paper.pdf)** ([Markdown](docs/paper.md)).
It covers all three studies in 9 pages, with a cross-study synthesis and a research log. The
individual study notes are [`research_note.pdf`](docs/research_note.pdf) (Study 1),
[`research_note_study2.pdf`](docs/research_note_study2.pdf) and
[`research_note_study3.pdf`](docs/research_note_study3.pdf).

## Headline findings (2011–2026, 32 walk-forward periods, 1,232 trades)

| | Gross | Net of costs |
|:--|--:|--:|
| Sharpe ratio (all days) | 0.13 | −0.04 |
| Newey-West *t*-stat, mean daily return | 0.54 | −0.17 |
| Max drawdown | −6.7% | −8.2% |
| Hit rate | 49.5% | 48.1% |

- **No edge, even before costs.** Breakeven execution cost is **2.1 bp per side**, below a
  realistic 3 bp (1 bp commission plus 2 bp half-spread, with 50 bp/yr borrow).
- **The signal is worse than random timing.** In 5,000 placebo runs with random entry dates
  (same pairs, same holding lengths, same costs), the real strategy ranks at the 21st percentile.
- **Selected pairs are mostly false positives.** About 513 of ~7,900 pairs pass p < 0.05 in a
  typical window, against 393 expected by chance. Only 7.5% of selected pairs are still
  cointegrated when traded, and their median half-life goes from 4 days in formation to 16 out
  of sample.
- **A tighter cut-off does not help** (exploratory, added later at a reader's suggestion). Following
  every screened pair, not only the traded ones, 7–7.5% are cointegrated over the next six months whether
  the cut-off is p < 0.05 or p < 0.0001. The rate for all pairs tested is about 6%.
  See `cutoff_persistence.py` and [`results/cutoff_persistence/`](results/cutoff_persistence/cutoffs.md).
- **No alpha.** The FF5 + momentum alpha is −0.17%/yr (*t* = −0.42). Market beta is small (0.013)
  but significant, and the strategy loses on the market's worst days.
- **Robustness.** Ten alternative specifications (portfolio size, entry threshold, stop-loss,
  formation length, GGR distance method) all have |net *t*| ≤ 1.6.

![Equity curve](results/figures/equity_drawdown.png)

## Study 2: can the selection step be fixed? (pre-registered)

**Note: [`docs/research_note_study2.pdf`](docs/research_note_study2.pdf)**. The plan,
[`docs/preregistration_study2.md`](docs/preregistration_study2.md), was committed before
any Study 2 code ran.

Eight pre-registered variants were tested: sub-industry pairing, a 2-year persistence filter,
false-discovery-rate control, a Kalman hedge ratio, a point-in-time (survivorship-corrected)
universe, and a 60-ETF universe with and without persistence. The bar for success was a
Newey-West *t* ≥ 2 **and** a deflated Sharpe ratio ≥ 0.95, counting all 24 specifications
across the three studies as trials.

- **No variant passes.** The best are ETFs + persistence (net Sharpe 0.35, *t* = 1.95,
  DSR 0.32) and FDR selection (0.53, *t* = 1.79, DSR 0.64). The best of 24 zero-edge
  specifications would be expected to show a Sharpe ratio of about 0.43 by chance
  (assuming independent tests).
- **Strict selection makes the signal real but rare.** The ±2σ entry beats 99.7–99.96% of
  random-timing placebos (it was at the 21st percentile in Study 1), with breakevens of
  18–51 bp. But those variants trade only 69–127 times in 16–25 years.
- **Cointegration still doesn't persist.** At most 12% of selected pairs stay cointegrated
  out of sample.
- **Edges decay.** ETF pairs earned a Sharpe ratio of about 0.5 in 2002–2010 and nothing
  since. FDR's profit comes almost entirely from 2020–21.
- **Survivorship correction changes little.** Net Sharpe moves from −0.04 to 0.07.
- **Deviation from the plan.** The pre-registered Kalman spec mis-scaled its signal (69
  trades in 16 years). An MLE-tuned version is reported as exploratory.

![Study 2 variants](results/study2/figures/variant_sharpes.png)

## Study 3: strict selection on a wide universe, plus a forward test (pre-registered)

Study 2's one promising pattern was strict selection: Benjamini-Hochberg false-discovery control
plus a persistence filter. It beat random entry timing, but it found too few pairs. Study 3
([pre-registration](docs/preregistration_study3.md), [note](docs/research_note_study3.pdf))
tests the obvious fix: apply the same rule to a much wider universe. That universe is the S&P 500,
MidCap 400 and SmallCap 600, plus 143 ETFs in 19 groups, with per-bucket costs.

**Part A, the historical replication (2011–2026):**

| | |
|---|---|
| Tests per window (median) | ~101,700 (13× Study 2) |
| BH p-value threshold (median) | 3.4 × 10⁻⁶ |
| Pairs selected, 32 windows | 42, of which 20 are in mid-2020; none in 19 windows |
| Trades | 88 (5.5 a year) |
| Mean net return per trade | +4.9 bp (sd 245 bp), clustered t = 0.18 |
| 2020–21 vs. everything else | +21.8 bp vs. −22.1 bp per trade |
| Placebo percentile (contrarian / coin flip) | 78 / 73 (Study 2: 99.7+) |

The widening backfired. The multiple-testing threshold scales with the number of tests, and
genuinely cointegrated pairs did not become 13 times more common. Study 2's random-timing result
does not replicate.

**Part B, the forward test.** Decisions start at the 31 December 2026 close and are frozen to
git before any outcome exists. The registered sample size is **N\* = 62,445 trades**, because the
historical edge is tiny relative to trade noise. At about 5.5 trades a year, roughly 28 trades will
have closed by the 2031 deadline, so the test has about **6% power**. The forward test runs
as registered, but it cannot confirm the hypothesis on any practical horizon.

**Across all three studies:** the strongest results each earn most of their profit in a single
episode, and nothing survives realistic costs plus honest multiple-testing control.

## What the code does

| Step | Where |
|---|---|
| Universe: current S&P 500 constituents by GICS sector, filtered to stocks already in the index at each decision date; dual-class shares excluded | `pairs/data.py` |
| Screening: vectorised Engle-Granger on every within-sector pair (checked against `statsmodels.coint`), hedge-ratio bounds, OU half-life filter, ranking on p-value and half-life | `pairs/stats.py`, `pairs/backtest.py` |
| Walk-forward (GGR 2006): 12-month formation, 6-month trading, parameters frozen, rolled every 6 months | `pairs/backtest.py` |
| Holding period from the data: OU fit per spread, time stop at 3 half-lives | `pairs/stats.py`, `pairs/backtest.py` |
| Costs: commission + half-spread per side, borrow fee on the short leg, exact breakeven solver | `pairs/analytics.py` |
| Analytics: drawdown, hit rate, win/loss, turnover, time invested, Newey-West t, Sharpe on all days and on active days | `pairs/analytics.py` |
| Placebo: random entry timing with the real holding-period distribution, contrarian and coin-flip variants | `pairs/placebo.py` |
| Market neutrality: regressions on SPY and FF5 + momentum (HAC errors), worst-day analysis, VIX regimes | `pairs/analytics.py` |
| Multiple testing: Benjamini-Hochberg and Bonferroni counts each window; out-of-sample persistence of selected pairs | `pairs/backtest.py` |

## Running it

```bash
pip install -r requirements.txt
```

```bash
python research.py
```

The first run downloads about 500 tickers from Yahoo Finance and the Fama-French factors into
`data/` (git-ignored), which takes a few minutes. The full run, including ten robustness variants
and 5,000 placebo draws, takes about 8 minutes. `python research.py --quick` skips the robustness
grid. Outputs go to `results/tables/` (CSV and Markdown), `results/figures/` and
`results/summary.json`. Results will drift slightly as the sample extends.

Study 2 needs Study 1's outputs and takes about 30 minutes, mostly the persistence filter and
the placebo tests. It also downloads the point-in-time membership file, the former members'
prices and the ETF prices:

```bash
python research2.py
```

Study 3 Part A takes about 40 minutes; `--reuse` skips the walk-forward if the cached result exists:

```bash
python research3.py
```

The forward test is run with `forward.py`. Run `update` after each trading day's close from
31 December 2026 onward, and commit `results/study3/forward/` each time. `evaluate` refuses to
run until N\* trades have closed or the 31 December 2031 deadline has passed.

```bash
python forward.py update
```

```bash
python forward.py status
```

```bash
python forward.py evaluate
```

```bash
python -m pytest -q
```

The tests check the Engle-Granger implementation against statsmodels, OU half-life recovery on
simulated data, no-lookahead timing of the engine, time stops, cost linearity and breakeven, and
that the placebo's closed-form P&L matches the engine exactly.

To rebuild the PDF note (needs pandoc and Playwright with Chromium):

```bash
python docs/build_note.py
```

## Repository layout

```
pairs/            research library (data, universes, stats, backtest, analytics, placebo, plots)
research.py       Study 1: end-to-end run producing every table and figure in note 1
research2.py      Study 2: pre-registered variants, writes results/study2/
research3.py      Study 3 Part A: wide-universe replication, writes results/study3/partA/
forward.py        Study 3 Part B: frozen forward test (update / status / evaluate)
cutoff_persistence.py  exploratory: does a tighter p-value cut-off find more persistent pairs?
synthesis.py      cross-study figures and the 24-trial table for the paper, writes results/synthesis/
tests/            unit tests
results/          tables, figures and summary.json from the latest run
docs/             combined paper and research notes 1-3 (Markdown + PDF), Study 2 and 3 pre-registrations, build script
legacy/           the original KO/PEP single-pair study and its charts
```

## Main limitations

Study 1's universe is survivorship-biased: it uses today's constituents. Study 2's point-in-time
re-run (V6) adds the former members that Yahoo still prices and finds no material change.
Fully delisted names are still missing. Fills are at the close with fixed costs and no market impact. Sixteen years of data
cannot tell a true Sharpe ratio of 0.2 from zero. See section 5 of the note.
