# Methodology notes

Longer-form justification for choices the README states without arguing. Written
for a reader who wants to know *why* a decision was made, not just what it was.

---

## 1. Why `known_date` and not `as_of_date`

A fundamental data point has two dates that matter and they are almost never the
same:

| | meaning | example |
|---|---|---|
| `as_of_date` | the period the number describes | 31-Dec-2023 |
| `known_date` | the date it became public | 22-Feb-2024 |

Joining on `as_of_date` is the default behaviour of almost every naive pipeline,
because it is the date printed on the statement and the one the vendor indexes
by. It lets a portfolio formed on 31-Dec-2023 act on a number nobody had until
late February — roughly seven weeks of hindsight, applied systematically, at
every rebalance, for the entire sample.

The damage is not subtle. Earnings surprises move prices in the days after a
filing. A backtest with a seven-week lookahead is partly a backtest of "buy the
companies that are about to report well", which is a fantastic strategy and an
unavailable one.

**What this project does.** `PITStore` carries both dates and every read filters
on `known_date <= current_date`. `as_of_date` survives only to answer "which
vintage is freshest among the things already knowable". The invariant
`known_date >= as_of_date` is enforced at construction, so the store cannot even
represent a number published before the period it describes.

### The restatement wrinkle

A naive "latest known row wins" rule breaks on restatements. Consider, ordered by
publication:

1. FY2023 results, published Feb-2024
2. a *correction to FY2022*, published Mar-2024

On 1-Apr-2024 the freshest view of the company is FY2023, not the more recently
*published* FY2022 correction. A `known_date`-only sort would pick the wrong one.

`effective_vintages()` therefore walks each ticker in `known_date` order and
keeps a row only when its `as_of_date` is at least the running maximum. That
retains genuine new periods and same-period restatements while discarding
corrections to already-superseded periods. The surviving rows are monotone in
both dates, which is precisely the condition that makes a backward `merge_asof`
on `known_date` correct.

---

## 2. Why execution timing is a correctness issue, not a refinement

Suppose the signal uses the close of day *t*. Three possible executions:

| execution | valid? | why |
|---|---|---|
| close of *t* | **no** | needs the close to compute the signal *and* to trade on it |
| open of *t+1* | yes | the first price at which the order could realistically fill |
| close of *t+1* | yes, conservative | assumes a full day of delay |

The first is the common bug and it is invisible: nothing errors, the numbers just
come out better. `tests/test_engine.py` plants a 50% overnight gap immediately
after a decision date and asserts the engine captures **none** of it. If someone
"simplifies" the engine to trade at the decision close, that test fails loudly.

### The overnight split

Executing at the next open creates a subtlety worth handling properly. On the
execution day the portfolio is *two different books*:

```
close(t) ──── overnight gap ────> open(t+1) ──── intraday ────> close(t+1)
        held: yesterday's book              held: today's book
```

Collapsing the day into one return with the new weights hands the strategy the
overnight gap on positions it had not yet bought. Small per event, systematic
across ~200 rebalances. The engine computes the two segments separately.

---

## 3. Why weights drift between rebalances

Positions are left alone between rebalances and their weights drift with relative
performance. The tempting alternative — renormalising to equal weight every day —
is wrong twice over:

1. It is an implicit **daily rebalance**, which manufactures a short-term
   reversal profit that no monthly strategy could collect.
2. It **understates turnover** by roughly an order of magnitude, because the
   daily rebalancing trades are never charged.

Turnover is measured against the drifted book, which is what a real trading desk
would have to move.

---

## 4. Why costs are charged two-way but turnover is quoted one-way

Two conventions that are individually standard and jointly confusing:

- **traded notional** = `Σ |w_new − w_old|`. Selling 10% of A to buy 10% of B is
  0.20.
- **one-way turnover** = traded notional / 2 = 0.10. This is the number quoted as
  "the strategy turns over 10% a month".

Costs are charged on traded notional, because every dollar that changes hands
pays commission and crosses a spread regardless of direction. Charging costs on
the one-way figure halves the cost estimate; quoting turnover two-way doubles the
headline number. Both are common errors. The convention is stated in
`frictions.py` and pinned by tests.

### The impact term

Commission and spread are proportional to size, so they say nothing about
capacity. Market impact is modelled with the square-root law:

```
impact_bps_i = k · sqrt(participation_i)
participation_i = |Δw_i| · AUM / ADV_i
```

This is the term that makes capacity finite. A signal that looks fine at \$50m can
be uninvestable at \$5bn, and a cost model without an impact term will never tell
you which you have. `notebooks/02` runs the capacity curve directly.

---

## 5. Why a block bootstrap rather than the textbook formula

The standard Sharpe standard error, `sqrt((1 + S²/2) / T)`, assumes i.i.d. normal
returns. Strategy returns violate every part of that: they are skewed, fat
tailed, and autocorrelated — volatility clusters, and a monthly-rebalanced book
holds the same names for weeks.

An i.i.d. bootstrap that resamples single days destroys exactly the dependence
that creates the uncertainty, and reports an interval that is too narrow. The
project reports both, side by side, so the gap is visible rather than asserted.

Two block schemes are implemented:

- **Circular block** — fixed-length blocks, wrapping at the end of the sample so
  every observation is equally likely to be drawn. Without the wrap, points near
  the sample boundaries are systematically under-sampled.
- **Stationary (Politis–Romano)** — geometric block lengths with a given mean.
  Its resamples are strictly stationary, which removes sensitivity to one
  arbitrary block length.

Agreement between the two is evidence the result is not an artefact of the
resampling scheme.

---

## 6. Why the permutation test is the significance test that matters

The bootstrap takes the return series as given and asks how uncertain its Sharpe
is. Its implicit null is "the true Sharpe is zero".

For a long-only equity portfolio, that null is far too easy. Such a portfolio
earns the equity risk premium regardless of what it holds. Over 2010–2026 the
signal-free version of this exact strategy — same universe, same decile size,
same construction, same costs, *randomly shuffled ranks* — achieved a mean Sharpe
of around **0.8**. A bootstrap will certify that as significantly greater than
zero, and it is. It is just not evidence of skill.

The correct null is **"the signal carries no cross-sectional information"**, and
it can be constructed directly. Shuffle the factor ranks among names *within each
date* and re-run the whole pipeline. That preserves:

- the number of names selected on each date,
- the cross-sectional distribution of ranks,
- the market environment of every date,
- every element of construction, friction and execution,

and destroys only the mapping from name to score.

Two details matter:

- **Shuffle within a date, not across time.** Shuffling across time would break
  the market environment too, so a rejection could be explained by either. Within
  a date isolates the one thing under test.
- **NaNs stay put.** A name with no signal must not become tradable under the
  null, or the null portfolio would have a larger opportunity set than the real
  one and the comparison would be rigged in the strategy's favour.

The p-value uses the `(1 + count) / (1 + n)` estimator, not `count / n`. The
naive form can return exactly zero, which claims infinite evidence from a finite
number of draws. The corrected form bottoms out at `1/(n+1)` — an honest floor,
which the report prints whenever `n` is small enough for it to bind.

### What it found

The test earned its place. On the real run, all four sleeves had bootstrap
confidence intervals excluding zero — every one would have been reported as
significant under the usual test. Against the permutation null, momentum
(*p* = 0.106) and low volatility (*p* = 0.289) could not be distinguished from a
shuffled signal. Only value cleared, and only on the contaminated version of the
fundamentals; on genuinely-known filings it fell to *p* = 0.058.

Had the project stopped at the bootstrap, it would have reported four
significant factors. The correct answer was zero.

---

## 7. Why HAC standard errors in the attribution

OLS standard errors assume homoskedastic, serially uncorrelated residuals.
Strategy residuals are neither. The resulting t-statistics are inflated, often by
30–50%, which is exactly enough to turn a null result into a "significant" one.
Every regression uses Newey–West standard errors with the conventional
`4·(n/100)^(2/9)` bandwidth.

---

## 8. Known limitations, ranked by how much they matter

1. **Survivorship bias.** A static present-day universe. Acquired and delisted
   names are absent, which biases every result upwards by an amount this study
   cannot measure. Several declared tickers already fail to download for exactly
   this reason.
2. **Fundamentals are restated, not point-in-time.** Filing *timing* is modelled
   with a conservative lag, so the value sleeve is not trading on unpublished
   numbers. But the *values* are the vendor's latest restatements, and history
   before the earliest available filing is covered by a flagged carry-back. The
   value sleeve is therefore the weakest leg and the report quantifies the
   contaminated fraction.
3. **Long-only.** Inherits the equity risk premium, which is why the permutation
   test rather than the bootstrap is the honest bar.
4. **One country, one universe, one sample.** No cross-country or cross-asset
   replication, which is the strongest available evidence against data mining.
5. **Costs are modelled, not measured.** A calibrated square-root law, not fills
   from a broker.
6. **Researcher degrees of freedom.** Lookback windows, decile cut and rebalance
   frequency were chosen from convention rather than optimised — but they were
   still chosen. `notebooks/03` runs a sensitivity table across them; a
   conclusion that survives only one configuration is a conclusion about that
   configuration.
