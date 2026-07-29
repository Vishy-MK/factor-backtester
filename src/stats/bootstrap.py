"""Bootstrap confidence intervals for performance statistics.

WHY A BLOCK BOOTSTRAP
---------------------
The textbook standard error of a Sharpe ratio, ``sqrt((1 + S^2/2) / T)``, assumes
returns are i.i.d. normal.  Strategy returns are neither.  They are skewed, fat
tailed, and - most damagingly - autocorrelated, because volatility clusters and
because a monthly-rebalanced book holds the same names for weeks at a time.

An i.i.d. bootstrap that resamples single days destroys exactly the dependence
structure that makes the estimate uncertain, and therefore reports a confidence
interval that is far too narrow.  It will tell you a Sharpe of 0.9 is
significantly positive when an honest interval would straddle zero.

The fix is to resample contiguous *blocks* of returns, preserving dependence
within each block.  Two variants are implemented:

* **Circular block bootstrap** - fixed-length blocks, wrapping at the end of the
  sample so every observation has equal probability of selection.  Without the
  wrap, points near the start and end are systematically under-sampled.
* **Stationary bootstrap** (Politis & Romano) - geometrically distributed block
  lengths with mean ``block_size``.  Its resamples are strictly stationary, which
  removes the sensitivity to the arbitrary choice of a single block length.

Both are provided because agreeing is evidence the result is not an artefact of
the resampling scheme, and disagreeing is worth knowing about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from config import TRADING_DAYS


def sharpe_ratio(returns: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe of a return array (excess returns in, Sharpe out)."""
    returns = np.asarray(returns, dtype="float64")
    if returns.size < 2:
        return np.nan
    sd = returns.std(ddof=1)
    # A constant series does not reliably give sd == 0 exactly; floating point
    # leaves denormal noise, which would turn a degenerate input into a Sharpe
    # of 1e16 rather than the NaN it should be.  No real return series has a
    # standard deviation below 1e-15.
    if not np.isfinite(sd) or sd < 1e-15:
        return np.nan
    return float(returns.mean() / sd * np.sqrt(periods_per_year))


@dataclass
class BootstrapResult:
    """A bootstrap distribution plus the summary numbers worth quoting."""

    observed: float
    distribution: np.ndarray
    confidence: float
    method: str
    block_size: int

    @property
    def lower(self) -> float:
        return float(np.nanpercentile(self.distribution, (1 - self.confidence) / 2 * 100))

    @property
    def upper(self) -> float:
        return float(np.nanpercentile(self.distribution, (1 + self.confidence) / 2 * 100))

    @property
    def standard_error(self) -> float:
        return float(np.nanstd(self.distribution, ddof=1))

    @property
    def bias(self) -> float:
        """Bootstrap mean minus observed - large values mean a skewed estimator."""
        return float(np.nanmean(self.distribution) - self.observed)

    @property
    def prob_below_zero(self) -> float:
        """Share of resamples at or below zero: a one-sided bootstrap p-value."""
        return float(np.mean(self.distribution <= 0))

    @property
    def excludes_zero(self) -> bool:
        return self.lower > 0

    def summary(self) -> dict:
        return {
            "observed": self.observed,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "confidence": self.confidence,
            "standard_error": self.standard_error,
            "bias": self.bias,
            "prob_below_zero": self.prob_below_zero,
            "excludes_zero": self.excludes_zero,
            "method": self.method,
            "block_size": self.block_size,
            "n_resamples": int(len(self.distribution)),
        }


def _circular_block_indices(
    n: int, block_size: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """(n_resamples x n) index matrix of wrapped, fixed-length blocks."""
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_resamples, n_blocks))
    offsets = np.arange(block_size)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_resamples, -1)[:, :n]


def _stationary_block_indices(
    n: int, block_size: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices.

    Walk forward one step at a time; with probability ``1/block_size`` jump to a
    fresh uniform position instead.  That makes block lengths geometric with mean
    ``block_size`` and the resampled series strictly stationary.
    """
    p = 1.0 / max(block_size, 1)
    idx = np.empty((n_resamples, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_resamples)
    jumps = rng.random((n_resamples, n)) < p
    fresh = rng.integers(0, n, size=(n_resamples, n))
    for t in range(1, n):
        continued = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(jumps[:, t], fresh[:, t], continued)
    return idx


def block_bootstrap(
    returns: pd.Series | np.ndarray,
    statistic: Callable[[np.ndarray], float] = sharpe_ratio,
    block_size: int = 21,
    n_resamples: int = 5_000,
    confidence: float = 0.95,
    method: str = "circular",
    seed: int | None = None,
) -> BootstrapResult:
    """Bootstrap a confidence interval for ``statistic`` of a return series.

    Parameters
    ----------
    block_size:
        Length (circular) or mean length (stationary) of resampled blocks, in
        observations.  21 trading days ~ one month, long enough to carry the
        autocorrelation of a monthly-rebalanced book.
    """
    values = np.asarray(
        returns.to_numpy(dtype="float64") if isinstance(returns, pd.Series) else returns,
        dtype="float64",
    )
    values = values[np.isfinite(values)]
    n = values.size
    if n < max(block_size * 2, 20):
        raise ValueError(f"need at least {max(block_size * 2, 20)} observations, got {n}")

    rng = np.random.default_rng(seed)
    if method == "circular":
        idx = _circular_block_indices(n, block_size, n_resamples, rng)
    elif method == "stationary":
        idx = _stationary_block_indices(n, block_size, n_resamples, rng)
    else:
        raise ValueError(f"unknown bootstrap method: {method!r}")

    samples = values[idx]

    if statistic is sharpe_ratio:
        # Fast path: the Sharpe of every resample in two vectorised passes,
        # rather than 5,000 Python-level function calls.
        means = samples.mean(axis=1)
        sds = samples.std(axis=1, ddof=1)
        distribution = np.where(sds > 0, means / sds * np.sqrt(TRADING_DAYS), np.nan)
    else:
        distribution = np.array([statistic(row) for row in samples], dtype="float64")

    return BootstrapResult(
        observed=float(statistic(values)),
        distribution=distribution,
        confidence=confidence,
        method=method,
        block_size=block_size,
    )


def sharpe_confidence_interval(
    returns: pd.Series,
    block_size: int = 21,
    n_resamples: int = 5_000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> BootstrapResult:
    """Convenience wrapper: circular block bootstrap of the annualised Sharpe."""
    return block_bootstrap(
        returns,
        statistic=sharpe_ratio,
        block_size=block_size,
        n_resamples=n_resamples,
        confidence=confidence,
        method="circular",
        seed=seed,
    )


def analytic_sharpe_se(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Lo (2002) i.i.d. standard error, for comparison only.

    Reported alongside the bootstrap purely to show how much narrower the naive
    interval is.  It is the number a spreadsheet would give you, and the gap
    between the two is the point.
    """
    values = returns.to_numpy(dtype="float64")
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return np.nan
    sr = sharpe_ratio(values, periods_per_year)
    sr_per_period = sr / np.sqrt(periods_per_year)
    se_per_period = np.sqrt((1 + 0.5 * sr_per_period**2) / n)
    return float(se_per_period * np.sqrt(periods_per_year))
