# Pairs Trading Research: S&P 500 within-sector walk-forward test

This project started as a single-pair backtest of Coca-Cola and PepsiCo. That study found the
pair correlated but not cointegrated, and the strategy lost money (see `legacy/`). One pair is
a sample of one, so this version tests the **method** on many pairs: screen every within-sector
S&P 500 pair for cointegration, trade the best ones strictly out of sample, and check whether
anything survives costs, a placebo test and factor adjustment.

**Read the research note: [`docs/research_note.pdf`](docs/research_note.pdf)**
([Markdown version](docs/research_note.md)).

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
- **No alpha.** The FF5 + momentum alpha is −0.17%/yr (*t* = −0.42). Market beta is small (0.013)
  but significant, and the strategy loses on the market's worst days.
- **Robustness.** Ten alternative specifications (portfolio size, entry threshold, stop-loss,
  formation length, GGR distance method) all have |net *t*| ≤ 1.6.

![Equity curve](results/figures/equity_drawdown.png)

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
pairs/            research library (data, stats, backtest, analytics, placebo, plots)
research.py       end-to-end run producing every table and figure in the note
tests/            unit tests
results/          tables, figures and summary.json from the latest run
docs/             research note (Markdown source + PDF) and build script
legacy/           the original KO/PEP single-pair study and its charts
```

## Main limitations

The universe is survivorship-biased: it uses today's constituents, so companies that have left
the index are missing. This probably flatters the results, which only strengthens the negative
conclusion. Fills are at the close with fixed costs and no market impact. Sixteen years of data
cannot tell a true Sharpe ratio of 0.2 from zero. See section 5 of the note.
