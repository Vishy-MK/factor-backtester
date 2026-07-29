"""Bootstrap, permutation and attribution implementations.

Tested against series whose answers are known analytically, plus the properties
that make the tests worth running at all: the bootstrap must be wider than the
i.i.d. formula on autocorrelated data, and the permutation test must reject a
planted signal and fail to reject pure noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stats.attribution import correlation_matrix, decompose_return, factor_regression, market_attribution
from stats.bootstrap import (
    analytic_sharpe_se,
    block_bootstrap,
    sharpe_confidence_interval,
    sharpe_ratio,
)
from stats.permutation import (
    PermutationResult,
    permutation_test,
    random_portfolio_benchmark,
    shuffle_ranks_cross_sectionally,
)


class TestSharpeRatio:
    def test_recovers_a_constructed_sharpe(self, known_sharpe_returns):
        assert sharpe_ratio(known_sharpe_returns.to_numpy()) == pytest.approx(1.0, rel=1e-6)

    def test_zero_variance_returns_nan_rather_than_infinity(self):
        assert np.isnan(sharpe_ratio(np.full(100, 0.001)))

    def test_scaling_returns_leaves_sharpe_unchanged(self, known_sharpe_returns):
        """Sharpe is scale-free: 2x leverage does not double it."""
        base = sharpe_ratio(known_sharpe_returns.to_numpy())
        levered = sharpe_ratio(known_sharpe_returns.to_numpy() * 2)
        assert levered == pytest.approx(base, rel=1e-9)


class TestBlockBootstrap:
    def test_interval_brackets_the_observed_statistic(self, known_sharpe_returns):
        result = sharpe_confidence_interval(known_sharpe_returns, n_resamples=2000, seed=1)
        assert result.lower < result.observed < result.upper
        assert result.observed == pytest.approx(1.0, rel=1e-6)

    def test_resample_count_is_respected(self, known_sharpe_returns):
        result = sharpe_confidence_interval(known_sharpe_returns, n_resamples=777, seed=1)
        assert len(result.distribution) == 777

    def test_is_reproducible_under_a_seed(self, known_sharpe_returns):
        a = sharpe_confidence_interval(known_sharpe_returns, n_resamples=500, seed=42)
        b = sharpe_confidence_interval(known_sharpe_returns, n_resamples=500, seed=42)
        np.testing.assert_allclose(a.distribution, b.distribution)

    def test_different_seeds_give_different_draws(self, known_sharpe_returns):
        a = sharpe_confidence_interval(known_sharpe_returns, n_resamples=500, seed=1)
        b = sharpe_confidence_interval(known_sharpe_returns, n_resamples=500, seed=2)
        assert not np.allclose(a.distribution, b.distribution)

    def test_wider_confidence_gives_a_wider_interval(self, known_sharpe_returns):
        narrow = sharpe_confidence_interval(
            known_sharpe_returns, n_resamples=2000, confidence=0.80, seed=3
        )
        wide = sharpe_confidence_interval(
            known_sharpe_returns, n_resamples=2000, confidence=0.99, seed=3
        )
        assert (wide.upper - wide.lower) > (narrow.upper - narrow.lower)

    def test_zero_mean_noise_yields_an_interval_containing_zero(self):
        rng = np.random.default_rng(5)
        noise = pd.Series(
            rng.normal(0, 0.01, 2520), index=pd.bdate_range("2014-01-01", periods=2520)
        )
        result = sharpe_confidence_interval(noise, n_resamples=2000, seed=5)
        assert result.lower < 0 < result.upper
        assert not result.excludes_zero

    def test_block_bootstrap_is_wider_than_the_iid_formula_on_correlated_data(self):
        """The reason the whole module exists.

        On a strongly autocorrelated series the i.i.d. standard error understates
        uncertainty; the block bootstrap must be visibly wider.
        """
        rng = np.random.default_rng(9)
        n = 2520
        shocks = rng.normal(0, 0.01, n)
        values = np.zeros(n)
        for t in range(1, n):
            values[t] = 0.6 * values[t - 1] + shocks[t]  # AR(1), rho = 0.6
        series = pd.Series(values + 0.0006, index=pd.bdate_range("2014-01-01", periods=n))

        boot = sharpe_confidence_interval(series, block_size=42, n_resamples=3000, seed=9)
        assert boot.standard_error > analytic_sharpe_se(series) * 1.2

    def test_stationary_and_circular_broadly_agree(self, known_sharpe_returns):
        circular = block_bootstrap(
            known_sharpe_returns, n_resamples=1500, method="circular", seed=4
        )
        stationary = block_bootstrap(
            known_sharpe_returns, n_resamples=1500, method="stationary", seed=4
        )
        assert stationary.standard_error == pytest.approx(circular.standard_error, rel=0.35)

    def test_rejects_an_unknown_method(self, known_sharpe_returns):
        with pytest.raises(ValueError):
            block_bootstrap(known_sharpe_returns, method="jackknife")

    def test_rejects_a_series_too_short_to_block(self):
        with pytest.raises(ValueError):
            block_bootstrap(pd.Series([0.01, 0.02, -0.01]), block_size=21)

    def test_custom_statistic_is_supported(self, known_sharpe_returns):
        result = block_bootstrap(
            known_sharpe_returns, statistic=np.mean, n_resamples=300, seed=6
        )
        assert result.observed == pytest.approx(known_sharpe_returns.mean())
        assert len(result.distribution) == 300


class TestShuffleRanks:
    def test_shuffle_preserves_the_multiset_of_ranks_per_date(self):
        rng = np.random.default_rng(1)
        panel = pd.DataFrame(
            np.arange(20, dtype="float64").reshape(4, 5) / 20,
            index=pd.bdate_range("2024-01-01", periods=4),
            columns=list("ABCDE"),
        )
        shuffled = shuffle_ranks_cross_sectionally(panel, rng)
        for date in panel.index:
            assert sorted(shuffled.loc[date]) == sorted(panel.loc[date])

    def test_shuffle_keeps_nans_in_place(self):
        """Under the null the opportunity set must be identical, or the test is rigged."""
        rng = np.random.default_rng(2)
        panel = pd.DataFrame(
            [[0.1, np.nan, 0.5, 0.9]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABCD"),
        )
        shuffled = shuffle_ranks_cross_sectionally(panel, rng)
        assert pd.isna(shuffled.iloc[0]["B"])
        assert shuffled.iloc[0].notna().sum() == 3

    def test_shuffle_actually_moves_values(self):
        rng = np.random.default_rng(3)
        panel = pd.DataFrame(
            np.tile(np.linspace(0, 1, 40), (30, 1)),
            index=pd.bdate_range("2024-01-01", periods=30),
            columns=[f"T{i}" for i in range(40)],
        )
        shuffled = shuffle_ranks_cross_sectionally(panel, rng)
        assert not shuffled.equals(panel)


class TestPermutationTest:
    @pytest.fixture
    def ranks(self) -> pd.DataFrame:
        rng = np.random.default_rng(17)
        return pd.DataFrame(
            rng.random((60, 30)),
            index=pd.bdate_range("2020-01-01", periods=60, freq="C"),
            columns=[f"T{i:02d}" for i in range(30)],
        )

    def test_p_value_uses_the_plus_one_estimator(self):
        """Never report p = 0 from a finite number of permutations."""
        result = PermutationResult(observed=10.0, null_distribution=np.zeros(99))
        assert result.p_value == pytest.approx(1 / 100)
        assert result.p_value > 0

    def test_p_value_floor_is_reported(self):
        result = PermutationResult(observed=10.0, null_distribution=np.zeros(49))
        assert result.p_value_floor == pytest.approx(1 / 50)

    def test_observed_inside_the_null_is_not_significant(self):
        rng = np.random.default_rng(1)
        null = rng.normal(0, 1, 999)
        result = PermutationResult(observed=0.0, null_distribution=null)
        assert result.p_value > 0.05
        assert not result.significant()

    def test_counts_are_consistent_with_the_p_value(self):
        null = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        result = PermutationResult(observed=2.5, null_distribution=null)
        assert result.n_at_least_as_extreme == 2
        assert result.p_value == pytest.approx(3 / 6)

    def test_detects_a_planted_signal(self, ranks):
        """A statistic that genuinely depends on the rank ordering must reject.

        The fake 'backtest' scores the correlation between rank and a fixed
        target vector, so the real panel scores high and any shuffle destroys it.
        """
        target = np.linspace(-1, 1, ranks.shape[1])

        def backtest_fn(panel: pd.DataFrame) -> float:
            centred = panel.to_numpy() - panel.to_numpy().mean(axis=1, keepdims=True)
            return float((centred * target).sum(axis=1).mean())

        planted = pd.DataFrame(
            np.tile(target, (len(ranks), 1)), index=ranks.index, columns=ranks.columns
        )
        result = permutation_test(
            planted,
            backtest_fn=backtest_fn,
            observed=backtest_fn(planted),
            n_permutations=200,
            seed=1,
            log_every=0,
        )
        assert result.p_value < 0.05
        assert result.z_score > 3

    def test_does_not_reject_a_statistic_blind_to_the_signal(self, ranks):
        """A statistic that ignores the ranks must produce a uniform p-value.

        This is the guard against a permutation test that always rejects, which
        would be worse than useless.
        """

        def backtest_fn(panel: pd.DataFrame) -> float:
            return 0.5  # constant: identical under every permutation

        result = permutation_test(
            ranks,
            backtest_fn=backtest_fn,
            observed=0.5,
            n_permutations=100,
            seed=2,
            log_every=0,
        )
        assert result.p_value == pytest.approx(1.0)
        assert not result.significant()

    def test_failed_permutations_are_counted_not_swallowed(self, ranks):
        calls = {"n": 0}

        def flaky(panel: pd.DataFrame) -> float:
            calls["n"] += 1
            if calls["n"] % 2 == 0:
                raise RuntimeError("degenerate draw")
            return 0.1

        result = permutation_test(
            ranks, backtest_fn=flaky, observed=0.5, n_permutations=20, seed=3, log_every=0
        )
        assert result.n_failed == 10
        assert result.n_valid == 10


class TestRandomPortfolioBenchmark:
    def test_builds_a_null_from_uniform_scores_without_touching_real_ranks(self):
        """A cross-check on the permutation null that uses no real signal at all."""
        eligible = pd.DataFrame(
            True,
            index=pd.bdate_range("2024-01-01", periods=10),
            columns=[f"T{i}" for i in range(20)],
        )

        seen: list[pd.DataFrame] = []

        def backtest_fn(panel: pd.DataFrame) -> float:
            seen.append(panel)
            return float(panel.iloc[0, 0])

        result = random_portfolio_benchmark(eligible, backtest_fn, n=25, seed=1)

        assert np.isfinite(result.null_distribution).sum() == 25
        assert np.isnan(result.observed), "there is no observed statistic for this null"
        # Scores must be drawn fresh each time, not reused.
        assert not seen[0].equals(seen[1])

    def test_ineligible_names_receive_no_score(self):
        eligible = pd.DataFrame(
            [[True, False, True]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABC"),
        )
        captured: list[pd.DataFrame] = []
        random_portfolio_benchmark(eligible, lambda p: captured.append(p) or 0.0, n=3, seed=2)
        for panel in captured:
            assert pd.isna(panel.iloc[0]["B"])
            assert panel.iloc[0][["A", "C"]].notna().all()


class TestAttribution:
    @pytest.fixture
    def market(self) -> pd.Series:
        rng = np.random.default_rng(21)
        index = pd.bdate_range("2015-01-01", periods=1500)
        return pd.Series(rng.normal(0.0004, 0.01, 1500), index=index, name="market")

    def test_recovers_a_known_beta_and_alpha(self, market):
        daily_alpha = 0.0002
        strategy = 1.5 * market + daily_alpha

        result = market_attribution(strategy, market)
        assert float(result.betas.iloc[0]) == pytest.approx(1.5, rel=1e-6)
        assert result.alpha_annualised == pytest.approx(daily_alpha * 252, rel=1e-6)
        assert result.r_squared == pytest.approx(1.0, abs=1e-9)

    def test_pure_market_exposure_shows_no_alpha(self, market):
        result = market_attribution(market * 1.0, market)
        assert result.alpha_annualised == pytest.approx(0.0, abs=1e-9)
        # The t-statistic of a perfect fit is a ratio of two quantities that are
        # both floating-point noise, so it is not meaningfully zero; what must
        # hold is that the alpha is not significant.
        assert result.alpha_pvalue > 0.05

    def test_hac_lags_are_reported_and_positive(self, market):
        rng = np.random.default_rng(22)
        strategy = 0.8 * market + rng.normal(0, 0.005, len(market))
        result = market_attribution(strategy, market)
        assert result.hac_lags >= 1
        assert result.n_obs == len(market)

    def test_decomposition_splits_return_into_beta_and_alpha(self, market):
        strategy = 1.2 * market + 0.0003
        decomposition = decompose_return(strategy, market)
        total = decomposition["total_return_annualised"]
        rebuilt = (
            decomposition["beta_component"]
            + decomposition["alpha_component"]
            + decomposition["residual"]
        )
        assert rebuilt == pytest.approx(total, rel=1e-9)
        assert decomposition["beta"] == pytest.approx(1.2, rel=1e-6)

    def test_multi_factor_regression_recovers_both_loadings(self, market):
        rng = np.random.default_rng(23)
        other = pd.Series(rng.normal(0, 0.008, len(market)), index=market.index, name="other")
        strategy = 0.6 * market + 0.3 * other
        result = factor_regression(strategy, pd.DataFrame({"market": market, "other": other}))
        assert float(result.betas["market"]) == pytest.approx(0.6, rel=1e-6)
        assert float(result.betas["other"]) == pytest.approx(0.3, rel=1e-6)

    def test_rejects_insufficient_overlap(self, market):
        short = market.iloc[:10]
        with pytest.raises(ValueError):
            market_attribution(short, market)

    def test_correlation_matrix_is_symmetric_with_unit_diagonal(self, market):
        rng = np.random.default_rng(24)
        other = pd.Series(rng.normal(0, 0.01, len(market)), index=market.index)
        matrix = correlation_matrix({"a": market, "b": other})
        assert matrix.shape == (2, 2)
        assert np.allclose(np.diag(matrix), 1.0)
        assert matrix.loc["a", "b"] == pytest.approx(matrix.loc["b", "a"])
