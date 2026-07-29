"""End-to-end integration on fully synthetic data.

The point of running the whole chain on data we generated ourselves is that we
know the answer in advance.  Two cases matter:

* a universe with a **planted** cross-sectional signal - the pipeline must find
  it and the permutation test must reject the null;
* a universe of **pure noise** - the pipeline must NOT find anything, and the
  permutation test must fail to reject.

The second is the one that catches a subtly leaky pipeline.  Any lookahead
anywhere in the chain shows up as a strategy that beats its own null on data
that contains no signal at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_backtest
from backtest.portfolio import build_weights, eligibility_mask, rebalance_dates
from config import FrictionConfig, PortfolioConfig
from factors.momentum import momentum
from factors.ranking import cross_sectional_rank
from stats.bootstrap import sharpe_ratio
from stats.permutation import permutation_test

FREE = FrictionConfig(commission_bps=0.0, spread_bps=0.0, use_impact=False)
PORTFOLIO = PortfolioConfig(top_quantile=0.80, min_names=10, max_weight=1.0)


def _make_universe(n_names: int, n_days: int, seed: int, persistence: float) -> pd.DataFrame:
    """Prices whose drift is a persistent per-name effect of size ``persistence``.

    ``persistence = 0`` gives pure noise with no cross-sectional structure.
    Positive values give names a stable expected-return ranking, which a momentum
    factor should be able to detect.
    """
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-01", periods=n_days)
    quality = rng.normal(0, 1, n_names)  # each name's persistent edge
    drift = persistence * quality
    shocks = rng.normal(0, 0.015, (n_days, n_names)) + drift
    prices = 100.0 * np.cumprod(1.0 + shocks, axis=0)
    return pd.DataFrame(prices, index=index, columns=[f"T{i:03d}" for i in range(n_names)])


def _run(close: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    signal = momentum(close, lookback=252, skip=21)
    ranks = cross_sectional_rank(signal, min_names=PORTFOLIO.min_names)
    decisions = rebalance_dates(close.index, "ME")
    eligible = eligibility_mask(close, None, signal)

    weights = build_weights(
        ranks.reindex(decisions), eligible.reindex(decisions), PORTFOLIO
    )
    weights = weights[weights.sum(axis=1) > 0]
    result = run_backtest(weights, close, close, FREE)
    return result.net_returns, ranks, eligible, decisions


class TestPlantedSignal:
    def test_pipeline_recovers_a_planted_momentum_effect(self):
        close = _make_universe(n_names=60, n_days=1500, seed=1, persistence=0.0012)
        returns, _, _, _ = _run(close)

        equal_weight = close.pct_change(fill_method=None).mean(axis=1).reindex(returns.index)
        assert sharpe_ratio(returns.to_numpy()) > sharpe_ratio(equal_weight.fillna(0).to_numpy())

    def test_permutation_test_rejects_on_a_planted_signal(self):
        close = _make_universe(n_names=60, n_days=1500, seed=1, persistence=0.0012)
        returns, ranks, eligible, decisions = _run(close)
        observed = sharpe_ratio(returns.to_numpy())

        def backtest_fn(panel: pd.DataFrame) -> float:
            weights = build_weights(
                panel.reindex(decisions), eligible.reindex(decisions), PORTFOLIO
            )
            weights = weights[weights.sum(axis=1) > 0]
            if weights.empty:
                return float("nan")
            return sharpe_ratio(run_backtest(weights, close, close, FREE).net_returns.to_numpy())

        result = permutation_test(
            ranks.reindex(decisions),
            backtest_fn=backtest_fn,
            observed=observed,
            n_permutations=60,
            seed=7,
            log_every=0,
        )
        assert result.p_value < 0.05
        assert result.observed > result.null_mean


class TestNoSignal:
    def test_pure_noise_does_not_beat_its_own_null(self):
        """The leak detector.

        No cross-sectional structure exists in this data, so the strategy must be
        statistically indistinguishable from its shuffled counterpart.  A
        significant result here means something upstream is peeking.
        """
        close = _make_universe(n_names=60, n_days=1500, seed=99, persistence=0.0)
        returns, ranks, eligible, decisions = _run(close)
        observed = sharpe_ratio(returns.to_numpy())

        def backtest_fn(panel: pd.DataFrame) -> float:
            weights = build_weights(
                panel.reindex(decisions), eligible.reindex(decisions), PORTFOLIO
            )
            weights = weights[weights.sum(axis=1) > 0]
            if weights.empty:
                return float("nan")
            return sharpe_ratio(run_backtest(weights, close, close, FREE).net_returns.to_numpy())

        result = permutation_test(
            ranks.reindex(decisions),
            backtest_fn=backtest_fn,
            observed=observed,
            n_permutations=60,
            seed=8,
            log_every=0,
        )
        assert result.p_value > 0.05, (
            f"a signal-free universe produced a significant result (p={result.p_value:.3f}); "
            "this is the signature of lookahead somewhere in the pipeline"
        )


class TestCostsAlwaysHurt:
    def test_adding_frictions_never_improves_the_result(self):
        close = _make_universe(n_names=60, n_days=1200, seed=3, persistence=0.0010)
        signal = momentum(close, lookback=252, skip=21)
        ranks = cross_sectional_rank(signal, min_names=PORTFOLIO.min_names)
        decisions = rebalance_dates(close.index, "ME")
        eligible = eligibility_mask(close, None, signal)
        weights = build_weights(ranks.reindex(decisions), eligible.reindex(decisions), PORTFOLIO)
        weights = weights[weights.sum(axis=1) > 0]

        free = run_backtest(weights, close, close, FREE)
        costly = run_backtest(
            weights,
            close,
            close,
            FrictionConfig(commission_bps=2.0, spread_bps=10.0, use_impact=False),
        )

        assert costly.net_returns.sum() < free.net_returns.sum()
        assert costly.stats["net_sharpe"] < costly.stats["gross_sharpe"]
        # Gross returns must be identical - costs change net, never gross.
        pd.testing.assert_series_equal(free.gross_returns, costly.gross_returns)


class TestDeterminism:
    def test_the_same_config_reproduces_the_same_result(self):
        close = _make_universe(n_names=40, n_days=900, seed=5, persistence=0.0008)
        first, _, _, _ = _run(close)
        second, _, _, _ = _run(close)
        pd.testing.assert_series_equal(first, second)
