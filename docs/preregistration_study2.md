# Study 2 pre-registration: can the selection step be fixed?

Written and committed **before** any Study 2 code was run. Its git commit timestamp is
the record. Any deviation from this plan will be reported as a deviation in the
Study 2 note.

## Background

Study 1 (`docs/research_note.pdf`) found no out-of-sample edge in within-sector S&P 500
pairs selected by Engle-Granger cointegration. Gross Sharpe was 0.13 and net −0.04. The
diagnosis was that the selection step mostly picks chance results: only 7.5% of selected
pairs stayed cointegrated in the trading window, and the median half-life went from 4 days
to 16. The Study 1 discussion proposed specific fixes. Study 2 tests those fixes, a dynamic
hedge ratio, a survivorship-corrected universe, and a universe with structural reasons to
cointegrate.

## Fixed elements (identical to Study 1 unless stated)

252-day formation and 126-day trading windows, rolled every 126 days. Entry at |z| > 2,
exit when z crosses 0, time stop at 3 OU half-lives. Hedge ratio bounds 0.25–4,
half-life 1–63 days. Up to 20 pairs, committed capital, 1× gross exposure per pair. Costs
are 3 bp per side (1 bp commission plus 2 bp half-spread) and 50 bp a year borrow on the
short leg.

## Variants

| ID | Name | Change from the Study 1 primary specification |
|---|---|---|
| V1 | Sub-industry | Pairs only within the same GICS sub-industry (not sector). |
| V2 | Persistence | A candidate must also have EG p < 0.05 (same orientation, β within bounds) in the two 252-day windows ending 126 and 252 trading days before the decision date, i.e. cointegrated in three overlapping windows spanning two years. |
| V3 | FDR | A candidate's p-value must be at or below the Benjamini-Hochberg threshold (q = 0.05) computed over all within-sector tests in that window. |
| V4 | Sub-industry + persistence | V1 and V2 combined. |
| V5 | Kalman hedge | Study 1 selection. Trading uses a Kalman-filtered (α, β) random-walk state with δ = 1e-4 and observation variance equal to the formation OLS residual variance, initialised at the formation OLS estimates and run through the formation window. Signal: z = forecast error / √(forecast variance). Leg weights use β at entry and are held. Time stop: 3 × formation half-life. |
| V6 | Point-in-time universe | Study 1 primary specification on historical S&P 500 membership (fja05680/sp500), including former members that Yahoo still has prices for. Sector is GICS for current members and Yahoo's sector mapped to GICS for others. Coverage is reported. This variant measures bias; it is not a hypothesis test. |
| V7 | ETF universe | Study 1 primary specification on a fixed list of ETFs grouped as US sectors, countries, bonds, commodities and US size/style; pairs only within a group; identical-index duplicates excluded; 2002 onward. Same costs as equities, which is conservative for ETFs; breakeven reported. |
| V7b | ETF + persistence | V7 with the V2 filter. |

## Success criteria

A variant counts as working only if **both**:

1. the Newey-West *t*-statistic on mean daily net return is ≥ 2, and
2. its **deflated Sharpe ratio** (Bailey and López de Prado, 2014) is ≥ 0.95, counting
   every specification evaluated across Studies 1 and 2 as a trial (14 in Study 1, plus
   the 8 above = 22), using the variance of those trials' daily Sharpe ratios.

Secondary diagnostics are reported for every variant: the out-of-sample cointegration
persistence rate, formation versus trading-period half-life, and placebo percentile
(5,000 draws).

## Not allowed

No parameter in this file is changed after results are seen. Any extra analysis is labelled
exploratory and does not count toward the success criteria.

## Correction notice (14 December 2026)

*Added after the study was completed. The plan above is unchanged.*

The selection step screened pairs at p < 0.05 on the better of two Engle-Granger
orientations, while the screening counts and the Benjamini-Hochberg step of V3 used one
fixed orientation per pair. All Study 2 variants were rerun with a Šidák-adjusted
pair-level p-value. The results as registered and first run are kept as the original
specification and reported alongside the corrected ones: see
`docs/correction_orientation.md`. This is reported as a deviation (a bug fix that changes
results), with before and after numbers.
