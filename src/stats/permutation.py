"""Permutation test: is this Sharpe achievable by a signal with no information?

THE QUESTION THE BOOTSTRAP CANNOT ANSWER
----------------------------------------
A bootstrap confidence interval asks "given this return series, how uncertain is
its Sharpe?"  It takes the strategy's returns as given.  But a long-only decile
portfolio of US equities will produce a respectable Sharpe from *any* ranking
signal, including a random one, because it inherits the equity risk premium.
Over 2011-2025 a coin-flip portfolio of large-cap US names had a perfectly
attractive-looking Sharpe.  The bootstrap will happily certify that Sharpe as
significantly greater than zero, and it is - it is just not evidence of skill.

The right null hypothesis is therefore not "returns are zero" but "the signal
carries no cross-sectional information".  We construct it directly: shuffle the
factor ranks across names within each date, destroying any relationship between
the signal and future returns while preserving

* the number of names selected each date,
* the cross-sectional distribution of ranks,
* the market environment of each date,
* the entire portfolio construction, friction and execution machinery,

and re-run the whole backtest.  Several hundred repetitions give the
distribution of Sharpe ratios reachable by pure noise dressed in this strategy's
clothing.  If the real strategy does not clear that distribution, the signal is
not doing the work - and that conclusion is worth far more than a headline
Sharpe.

WHY SHUFFLE WITHIN A DATE, NOT ACROSS TIME
------------------------------------------
Shuffling ranks across time would break the market environment as well as the
signal, so a rejection could be explained by either.  Permuting strictly within
each date's cross-section isolates the one thing under test: the mapping from
name to score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PermutationResult:
    """The null distribution, the observed statistic, and the resulting p-value."""

    observed: float
    null_distribution: np.ndarray
    statistic_name: str = "sharpe"
    n_failed: int = 0

    @property
    def p_value(self) -> float:
        """One-sided p-value: P(null statistic >= observed).

        Uses the ``(1 + count) / (1 + n)`` estimator rather than ``count / n``.
        The naive version can report exactly zero, which claims infinite evidence
        from a finite number of permutations; the corrected form has the right
        size and bottoms out at ``1 / (n + 1)``, an honest floor.
        """
        null = self.null_distribution[np.isfinite(self.null_distribution)]
        if null.size == 0:
            return np.nan
        return float((1 + np.sum(null >= self.observed)) / (1 + null.size))

    @property
    def n_valid(self) -> int:
        return int(np.isfinite(self.null_distribution).sum())

    @property
    def n_at_least_as_extreme(self) -> int:
        """How many null draws matched or beat the observed statistic."""
        null = self.null_distribution[np.isfinite(self.null_distribution)]
        return int(np.sum(null >= self.observed))

    @property
    def p_value_floor(self) -> float:
        """The smallest p-value this many permutations can resolve.

        Worth surfacing: with 50 draws the floor is 0.020, so a result can be
        above every single null draw and still not reach p < 0.01.  Reporting
        "not significant" without saying the test could not have detected it is
        a failure of the test, not of the strategy.
        """
        return 1.0 / (self.n_valid + 1) if self.n_valid else np.nan

    @property
    def percentile(self) -> float:
        """Where the observed statistic sits within the null, in percent."""
        null = self.null_distribution[np.isfinite(self.null_distribution)]
        if null.size == 0:
            return np.nan
        return float((null < self.observed).mean() * 100)

    @property
    def null_mean(self) -> float:
        return float(np.nanmean(self.null_distribution))

    @property
    def null_std(self) -> float:
        return float(np.nanstd(self.null_distribution, ddof=1))

    @property
    def z_score(self) -> float:
        """Standardised distance of the observed statistic from the null mean."""
        if self.null_std == 0:
            return np.nan
        return float((self.observed - self.null_mean) / self.null_std)

    def significant(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha

    def summary(self) -> dict:
        return {
            "statistic": self.statistic_name,
            "observed": self.observed,
            "null_mean": self.null_mean,
            "null_std": self.null_std,
            "null_p05": float(np.nanpercentile(self.null_distribution, 5)),
            "null_p95": float(np.nanpercentile(self.null_distribution, 95)),
            "percentile": self.percentile,
            "z_score": self.z_score,
            "p_value": self.p_value,
            "p_value_floor": self.p_value_floor,
            "n_at_least_as_extreme": self.n_at_least_as_extreme,
            "n_permutations": self.n_valid,
            "n_failed": self.n_failed,
        }


def shuffle_ranks_cross_sectionally(
    ranks: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Randomly reassign each date's rank values among that date's valid names.

    The set of ranks present on a date is unchanged; only which name holds which
    rank is randomised.  NaNs stay exactly where they were, so a name we had no
    signal for does not become tradable under the null - otherwise the null
    portfolio would have a different, larger opportunity set than the real one
    and the comparison would be rigged.
    """
    values = ranks.to_numpy(dtype="float64", copy=True)
    for row in range(values.shape[0]):
        valid = np.flatnonzero(np.isfinite(values[row]))
        if valid.size > 1:
            values[row, valid] = values[row, rng.permutation(valid)]
    return pd.DataFrame(values, index=ranks.index, columns=ranks.columns)


def permutation_test(
    ranks: pd.DataFrame,
    backtest_fn: Callable[[pd.DataFrame], float],
    observed: float,
    n_permutations: int = 500,
    seed: int | None = None,
    statistic_name: str = "sharpe",
    log_every: int = 50,
) -> PermutationResult:
    """Build the null distribution of ``backtest_fn`` under signal-free ranks.

    Parameters
    ----------
    ranks:
        The real rank panel (decision dates x tickers).
    backtest_fn:
        Takes a rank panel, returns the statistic.  It must run the *entire*
        downstream pipeline - selection, weighting, frictions, execution - or the
        null is easier than reality and the p-value is optimistic.
    observed:
        The real strategy's statistic, computed with the same function.
    """
    rng = np.random.default_rng(seed)
    null = np.full(n_permutations, np.nan)
    n_failed = 0

    for i in range(n_permutations):
        shuffled = shuffle_ranks_cross_sectionally(ranks, rng)
        try:
            null[i] = backtest_fn(shuffled)
        except Exception as exc:  # a degenerate draw must not kill the study
            n_failed += 1
            logger.debug("permutation %d failed: %s", i, exc)
        if log_every and (i + 1) % log_every == 0:
            done = np.isfinite(null[: i + 1])
            logger.info(
                "permutation %d/%d | null mean %.3f | observed %.3f",
                i + 1,
                n_permutations,
                float(null[: i + 1][done].mean()) if done.any() else float("nan"),
                observed,
            )

    if n_failed:
        logger.warning("%d/%d permutations failed and were dropped", n_failed, n_permutations)

    return PermutationResult(
        observed=observed,
        null_distribution=null,
        statistic_name=statistic_name,
        n_failed=n_failed,
    )


def random_portfolio_benchmark(
    eligible: pd.DataFrame, backtest_fn: Callable[[pd.DataFrame], float], n: int = 200, seed=None
) -> PermutationResult:
    """Null built from uniformly random scores rather than shuffled real ranks.

    A useful cross-check on the permutation test: it makes no use of the real
    rank panel at all, so it cannot inherit any structure from it.  Agreement
    between the two nulls is reassuring; disagreement points at something
    structural in the rank distribution itself.
    """
    rng = np.random.default_rng(seed)
    null = np.full(n, np.nan)
    mask = eligible.to_numpy()
    for i in range(n):
        draw = rng.random(mask.shape)
        panel = pd.DataFrame(
            np.where(mask, draw, np.nan), index=eligible.index, columns=eligible.columns
        )
        try:
            null[i] = backtest_fn(panel)
        except Exception:
            continue
    return PermutationResult(observed=np.nan, null_distribution=null, statistic_name="sharpe")
