# Systematic Factor Backtesting Engine

A factor research engine built the way a systematic asset manager evaluates an
investment idea: point-in-time correct data, vectorised cross-sectional factor
construction, a friction-aware portfolio simulation, and — the part that
actually decides whether any of it means anything — genuine statistical testing
of whether the result could have been produced by noise.

The emphasis throughout is research correctness, not execution latency.

---

## The headline result

**Over 2010–2026, on 242 liquid US equities, a top-decile long-only portfolio
built on *randomly shuffled* signals achieved a mean Sharpe ratio of 0.77–0.82.**

That single number reframes everything else in this repository. The benchmark
(buy-and-hold SPY) returned a Sharpe of 0.79 over the same window. So a factor
portfolio posting a Sharpe of 0.86 has not demonstrated an edge — it has
demonstrated that it is long US equities.

Measured against that bar rather than against zero:

| Sleeve | Net Sharpe | Null mean | Permutation *p* | Verdict |
|---|---|---|---|---|
| Momentum (12-1) | 0.86 | 0.77 | 0.106 | **not significant** |
| Low volatility | 0.85 | 0.81 | 0.289 | **not significant** |
| Value (B/P + E/P) | 1.02 | 0.82 | 0.002 | significant — *until you clean the data* |
| Multi-factor blend | 0.99 | 0.81 | 0.002 | significant — inherits the same caveat |
| Benchmark (SPY) | 0.79 | — | — | — |

**The caveat turned out to matter more than the result.** Value was the only
sleeve to clear its null, and it was also the only sleeve whose data is
compromised: 79% of its observations rested on a cold-start carry-back of
fundamentals that were not published until years later. The pipeline flags every
one of those rows, so the obvious next step is to switch them off and re-run:

```bash
python scripts/run_pipeline.py --value-prehistory nan
```

| Value sleeve | Sample | Net Sharpe | Null mean | Permutation *p* | Bootstrap 95% CI |
|---|---|---|---|---|---|
| With carry-back (79% contaminated) | 16.5y | 1.02 | 0.82 | **0.002** | [0.48, 1.55] |
| Genuinely-known filings only | 3.6y | 0.93 | 0.62 | **0.058** | [−0.03, 1.97] |

**It does not survive.** Strip the lookahead and the only significant result in
the study becomes insignificant, its CAPM alpha *t*-statistic falls from 2.43 to
0.73, and its bootstrap interval starts including zero.

Two things change at once here and intellectual honesty requires naming both:
the contamination is removed, *and* the sample shrinks from 16.5 years to 3.6,
because that is how far back genuinely-known filings extend in this data source.
A shorter sample has less power, so this is not proof that the edge was purely
contamination. What it does establish is that **the headline result cannot be
defended on clean data** — and a claim that needs the contaminated version to
reach significance is not a claim worth making.

There is a second lesson in the same table. Every one of the four sleeves has a
**bootstrap confidence interval that excludes zero** in the headline run. All
four would be reported as "statistically significant" by the test most backtests
actually use. Two of them cannot beat a coin flip. That gap is the entire
argument for building the permutation test.

---

## The point-in-time problem

This is the design decision the rest of the project is built around.

A company's Q4 balance sheet describes the world as of 31 December. Nobody could
trade on it on 31 December — it was filed in late February. A backtest that
joins fundamentals on the **period** date lets a December portfolio act on
information that did not exist for another seven weeks. Nothing errors. The
numbers just come out better, systematically, at every rebalance, for the entire
sample. Because earnings surprises move prices in the days after a filing, such
a backtest is partly a backtest of "buy the companies that are about to report
well" — a magnificent strategy, and an unavailable one.

The fix is to give every observation two dates and never confuse them:

| | meaning | example |
|---|---|---|
| `as_of_date` | the period the number describes | 31-Dec-2023 |
| `known_date` | the date it became public | 22-Feb-2024 |

Every downstream join filters on `known_date <= current_date` and never on
`as_of_date`. `as_of_date` survives only to answer *which vintage is freshest
among the things already knowable*. The store enforces `known_date >=
as_of_date` at construction, so it cannot even represent a number published
before the period it describes.

The same discipline applies to prices. A signal computed from the close of day
*t* cannot be traded at the close of day *t* — you would need that closing price
both to compute the signal and to trade on it. The engine decides on the close
of *t* and executes at the **open of *t+1***, and splits the execution day in
two: from the previous close to the open the portfolio still holds yesterday's
book, and only from the open onward does it hold the new one. Skipping that
split hands the strategy the overnight gap on positions it had not yet bought.

`tests/test_engine.py` plants a 50% overnight gap immediately after a decision
date and asserts the engine captures **none** of it. `tests/test_pit_store.py`
constructs a value that is deliberately reported late and asserts the backtest
cannot see it early. Both are designed to fail loudly if anyone "simplifies" the
join or the timing.

---

## Quick start

```bash
pip install -e ".[dev,api]"
```

```bash
python scripts/fetch_data.py
```

```bash
python scripts/run_pipeline.py
```

That downloads ~250 symbols (cached to `data/raw/`, so subsequent runs are
offline), runs all four sleeves, and writes a self-contained HTML report to
`reports/report.html`.

The full run takes about **12 minutes**, almost all of it in the permutation
test: 500 draws × 4 sleeves means 2,000 complete backtests. For a fast smoke run
with reduced resample counts:

```bash
python scripts/run_pipeline.py --quick
```

To reproduce the clean-data robustness check from the results section:

```bash
python scripts/run_pipeline.py --value-prehistory nan --out reports/clean_value
```

Run the test suite — the point-in-time and friction tests are the ones that
matter:

```bash
python -m pytest -q
```

Serve the strategy configuration API:

```bash
uvicorn api.main:app --reload
```

---

## Architecture

```
src/
  config.py                 single serialisable description of a run
  pipeline.py               the one code path the CLI, notebooks and API share
  ingestion/
    universe.py             static universe + an explicit survivorship warning
    price_loader.py         cached OHLCV; one adjustment factor for all fields
    fundamentals_loader.py  statements -> per-share fundamentals, lag-tagged
    pit_store.py            THE correctness component: known_date joins
  factors/
    momentum.py             12-1 total return
    value.py                book-to-price + earnings-to-price composite
    low_vol.py              trailing realised vol, beta, idiosyncratic vol
    ranking.py              winsorise, rank, z-score, neutralise, blend
  backtest/
    portfolio.py            decile selection, weighting, capping
    frictions.py            commission + spread + sqrt-law market impact
    engine.py               next-open execution, weight drift, cost accounting
  stats/
    bootstrap.py            circular & stationary block bootstrap
    permutation.py          signal-free null distribution
    attribution.py          CAPM / cross-factor regressions with HAC errors
  reporting/
    metrics.py              drawdown, rolling vol, rolling & sub-period Sharpe
    charts.py               figures, rendered for light and dark surfaces
    report.py               self-contained HTML report
api/main.py                 FastAPI: strategy config in, results out
notebooks/                  data exploration, single-factor, multi-factor
docs/METHODOLOGY.md         why each choice was made, at length
```

Three design points worth calling out:

**Everything is a pure function of (ranks, eligibility, config).** That is what
makes the permutation test possible: it re-derives weights from shuffled ranks
several hundred times and must not pick up state from the real run.

**The engine loops once per rebalance, not once per day.** Within a holding
period the whole (days × names) block is one numpy expression. A full backtest
runs in ~0.3s, which is what makes 500 permutations × 4 sleeves feasible at all.

**No per-ticker or per-date Python loops in the factor layer.** Cross-sectional
ranking is a single whole-panel `rank(axis=1, pct=True)` call.

---

## Results walkthrough

Sample: 2010-01 to 2026-07, 242 names (of 252 declared), monthly rebalancing,
top decile (~24 names), equal weighted, 5% position cap, $5m ADV liquidity
screen, costs of 1bp commission + 4bp half-spread + square-root impact at $50m
AUM.

### What frictions cost

| Sleeve | Gross SR | Net SR | Lost | Turnover (1-way) | Drag |
|---|---|---|---|---|---|
| Momentum | 0.94 | 0.86 | 0.08 | 363%/yr | 0.44%/yr |
| Low vol | 0.98 | 0.85 | 0.13 | 377%/yr | 0.46%/yr |
| Value | 1.07 | 1.02 | 0.05 | 120%/yr | 0.14%/yr |
| Multi-factor | 1.10 | 0.99 | 0.11 | 370%/yr | 0.46%/yr |

Realised all-in cost is ~6bps per unit of notional traded, of which roughly
two-thirds is the spread, and one-sixth each commission and impact — at $50m.
The impact share is what makes capacity finite; `notebooks/02` runs the same
strategy from $10m to $20bn and shows the Sharpe degrading.

### How much is just the market?

| Sleeve | Beta | Alpha (ann.) | Alpha *t* (HAC) | R² | Return explained by market |
|---|---|---|---|---|---|
| Momentum | 1.10 | +4.70% | 1.71 | 0.71 | 78% |
| Low vol | 0.59 | +3.37% | 1.49 | 0.57 | 69% |
| Value | 1.19 | +8.78% | 2.43 | 0.68 | 68% |
| Multi-factor | 0.77 | +5.26% | 2.35 | 0.69 | 67% |

Around 70–80% of every sleeve's return is market beta. The two sleeves whose
permutation test fails to reject the null — momentum and low volatility — also
have alpha *t*-statistics below 2 under Newey–West standard errors. Two
independent tests reaching the same conclusion is reassuring; had they
disagreed, that would itself have been worth chasing down.

### Does the signal predict anything?

The information coefficient is the rank correlation between a factor score and
the return that followed it. It measures the signal directly, independent of
portfolio construction:

| Sleeve | Mean IC | IC *t*-stat | Months positive |
|---|---|---|---|
| Momentum | +0.006 | 0.42 | 52% |
| Low volatility | **−0.031** | **−1.67** | 46% |
| Value | +0.041 | 3.25 | 57% |
| Multi-factor | +0.012 | 0.84 | 56% |

Low volatility is the interesting one. Its IC is *negative*: the signal
anti-predicts next-month returns. Yet the sleeve posts a Sharpe of 0.85. It gets
there entirely through the denominator — low-volatility names have low
volatility — not because the signal picks winners. A Sharpe ratio alone would
never have told you that, which is precisely why the IC is reported separately.

### Is the blend more than the sum of its parts?

Regressing the multi-factor sleeve on its own three components:

```
alpha (ann.)     +0.19%   t =  0.14
beta momentum     0.172   t = 13.2
beta low_vol      0.645   t = 38.1
beta value        0.183   t = 13.9
R²                0.883
```

Alpha is indistinguishable from zero. The blend is exactly its components, with
no incremental return beyond them.

That is not the same as saying the blend is pointless. It runs at 15.8%
volatility against momentum's 22.3% and value's 24.7%, and posts a higher Sharpe
(0.99) than either momentum (0.86) or low volatility (0.85) — genuine
diversification, doing exactly what diversification does. But its Calmar ratio
(0.44) is *worse* than momentum's (0.57), because its 38.7% peak-to-trough
drawdown is deeper than either momentum's or low volatility's. Blending reduced
volatility without reducing tail risk, which is a distinction worth being precise
about. What the regression rules out is the blend being a *new source of return*.

### Stability

Sharpe over three equal contiguous sub-periods:

| Sleeve | 2010–2015 | 2015–2021 | 2021–2026 |
|---|---|---|---|
| Momentum | 1.09 | 0.85 | 0.86 |
| Low volatility | 1.32 | 0.79 | 0.88 |
| Value | 1.40 | 0.77 | 1.15 |
| Multi-factor | 1.55 | 0.63 | 1.18 |

No sleeve is carried by a single window, which is mildly reassuring, but every
sleeve was materially weaker in the middle period. Sleeve correlations run
0.62–0.67 pairwise, so the three are related but not redundant.

### Sensitivity to the choices I made

Lookback windows, the decile cut and the rebalance frequency were taken from
convention rather than optimised — but they were still chosen, and a result that
survives only one configuration is a result about that configuration.
`notebooks/03` varies one assumption at a time on the blended sleeve:

| Variant | Net Sharpe | Ann. return | Max DD | Turnover |
|---|---|---|---|---|
| Baseline | 0.99 | 17.0% | −38.7% | 370% |
| Quarterly rebalance | 0.90 | 15.9% | −43.7% | 199% |
| Top 20% not decile | 0.98 | 17.2% | −39.6% | 287% |
| Inverse-vol weights | 0.98 | 16.5% | −38.0% | 377% |
| Double the spread (8bp) | 0.97 | 16.7% | −38.8% | 370% |
| $1bn AUM instead of $50m | 0.97 | 16.7% | −38.8% | 370% |

The result is stable in the range 0.90–0.99 across every variation, which means
the headline figure is not an artefact of one lucky parameter set. It also means
none of these knobs rescues it: nothing here moves the number far enough to
change a single conclusion above.

### Robustness: what survives cleaning the data

Re-running with `--value-prehistory nan`, which drops every fundamental
observation that was not genuinely published by its decision date:

| Sleeve | Headline *p* | Clean-data *p* | Clean-data alpha *t* |
|---|---|---|---|
| Momentum | 0.106 | 0.106 (unchanged — price-derived) | 1.71 |
| Low volatility | 0.289 | 0.289 (unchanged — price-derived) | 1.49 |
| Value | 0.002 | **0.058** | 0.73 |
| Multi-factor | 0.002 | **0.020** | 1.95 |

Momentum and low volatility are computed purely from prices and are unaffected
by any of this. Value collapses. The blend, which is one-third value, degrades
from decisively significant to marginal — and at *p* = 0.020 across four
simultaneous tests, a Bonferroni threshold of 0.0125 would not clear it either.

The clean value sample is also only 3.6 years, because that is how far back
genuinely-known filings extend in this data source. A 3.6-year sample is not
enough to establish a factor regardless of what the p-value says.

### Reading the verdict

The honest summary: **this study does not establish a statistically significant
edge for any of the three factors once the data is cleaned.** Momentum and low
volatility never clear their nulls. Value clears decisively on contaminated data
and fails on clean data — which is itself the most useful result in the project,
because it is a controlled demonstration of exactly how much lookahead bias
inflates a backtest.

That is a real research outcome, and it is what the machinery was built to
detect. A backtest reporting Sharpe ratios of 0.85–1.02 with bootstrap intervals
excluding zero, presented without a permutation test and without the
contaminated-fraction flag, would look like a far more impressive project and
would be telling you much less.

None of this says the momentum or low-volatility premia do not exist — decades of
literature on far better data say otherwise. It says *this* study, on *this*
universe, with *this* sample and a survivorship-biased ticker list, cannot
distinguish them from noise. Those are different claims and the difference is
the point.

---

## What is built vs. what is a documented follow-up

### Built

- Point-in-time store with vintage/restatement semantics, enforced invariants,
  and dedicated leakage tests
- Cached OHLCV ingestion with a single consistent adjustment basis
- Momentum, value and low-volatility factors, plus alternative specifications
  (risk-adjusted momentum, low beta, idiosyncratic volatility)
- Vectorised cross-sectional ranking, winsorisation, sector neutralisation and
  multi-factor blending with availability-aware renormalisation
- Decile portfolio construction with liquidity screening, position capping and
  optional inverse-volatility weighting
- Cost model: commission, half-spread, and square-root market impact driven by
  participation in ADV — the term that makes capacity finite
- Day-level simulation with next-open execution, explicit overnight-gap
  handling, weight drift between rebalances, and mid-period delisting treated as
  liquidation to cash
- Circular and stationary block bootstrap; permutation test with a signal-free
  null; CAPM and cross-factor attribution with Newey–West standard errors
- Self-contained HTML report, rendered for light and dark surfaces, with a
  CVD-validated palette and a table backing every figure
- FastAPI service with `/backtest` and `/compare` endpoints
- 155 tests, including a synthetic leak detector: the full pipeline is run on a
  universe with no cross-sectional signal, and must fail to reject its own null

### Documented follow-ups, deliberately not half-built

**Full point-in-time fundamentals ingestion.** The largest gap. The current
source is restated vendor data covering only recent years. Filing *timing* is
modelled with a conservative lag, so the value sleeve is not trading on
unpublished numbers — but the *values* are today's restatements, and history
before the earliest available filing is covered by a flagged carry-back that
accounts for 79% of value observations. Switching that carry-back off is what
collapsed the value result from *p* = 0.002 to *p* = 0.058 — but it also cut the
sample to 3.6 years, so the clean test is underpowered rather than conclusive. A
Compustat PIT or Refinitiv feed would give sixteen clean years instead of three
and a half, and would settle the question this study can only raise.

**Long-short construction with borrow modelling.** Top-decile long portfolios
inherit the equity risk premium, which is why the permutation test rather than
the bootstrap is the honest bar here. A long-short book would isolate the factor
properly. Doing it credibly needs borrow fees, a hard-to-borrow availability
model, and recall risk — a subsystem in its own right. Assuming shorts are free
and always available produces a Sharpe ratio that is fiction, so this is
deferred rather than faked.

**Point-in-time index membership.** The universe is a static present-day list,
so anything acquired or delisted since 2010 is absent and every result is biased
upward by an unmeasurable amount. This is not hypothetical: eight declared
tickers (`ANSS`, `JNPR`, `HOLX`, `CTLT`, `MMC`, `BK`, `HES`, `CTRA`) no longer
return any data because they were acquired or taken private during the sample.
The loader reports them rather than silently shrinking the universe.

**Cross-market replication.** One country, one universe, one sample. Replication
across regions and asset classes is the strongest available evidence that a
factor is not a data-mining artefact, and none of it is here.

**Measured rather than modelled costs.** The impact term is a calibrated
square-root law, not fills from a broker.

**Multiple-testing correction.** Four sleeves were tested at the 5% level with
no family-wise adjustment. With four tests, one spurious rejection at *p* < 0.05
is roughly a 1-in-5 event. A Bonferroni or Benjamini–Hochberg correction is the
right next step. It would not change the headline conclusion — the two
price-derived sleeves fail at any threshold — but it would take the clean-data
blend result (*p* = 0.020) below the Bonferroni bar of 0.0125 as well, which is
worth stating explicitly rather than leaving as an exercise for the reader.

---

## Testing

```bash
python -m pytest -q                        # everything
python -m pytest tests/test_pit_store.py   # lookahead leakage
python -m pytest tests/test_engine.py      # execution timing
python -m pytest tests/test_frictions.py   # cost and turnover arithmetic
python -m pytest tests/test_integration.py # end-to-end leak detector
```

The tests that matter most, in order:

1. `test_pit_store.py` — a value reported late must be invisible until its
   publication date, including under restatements.
2. `test_engine.py::test_signal_on_the_decision_date_cannot_be_traded_the_same_day`
   — a planted overnight gap the engine must not capture.
3. `test_integration.py::test_pure_noise_does_not_beat_its_own_null` — the full
   pipeline on a universe containing no signal. A significant result here would
   mean something upstream is peeking.
4. `test_frictions.py` — turnover conventions and the square-root impact law
   pinned to hand-computed values.

The suite caught three real bugs during development: a `min_periods` that could
exceed its rolling window, a weight cap that could be breached by its own
redistribution loop, and a Sharpe ratio that returned 7×10¹⁶ instead of NaN on a
constant series.

Two further bugs were caught only by opening the generated report in a browser
and looking at it — a CSS specificity collision that rendered both the light and
dark copy of every figure, and theme tokens scoped to a descendant of `<body>`
where `body { background: var(--page) }` could never resolve them. Neither would
have been caught by any test in the suite, which is a reasonable argument for
rendering your output and looking at it before calling it done.

---

## Further reading

`docs/METHODOLOGY.md` gives the long-form justification for each choice: why
`known_date` and not `as_of_date`, why costs are charged two-way but turnover is
quoted one-way, why a block bootstrap rather than the textbook standard error,
and why the permutation null is the significance test that actually matters.
