"""Performance metrics against hand-computable series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reporting.metrics import (
    annual_table,
    annualised_return,
    annualised_volatility,
    calmar,
    drawdown_detail,
    drawdown_series,
    expected_shortfall,
    hit_rate,
    max_drawdown,
    rolling_sharpe,
    sharpe,
    sortino,
    subperiod_sharpe,
    summarise,
    value_at_risk,
)


@pytest.fixture
def index() -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=252 * 4)


class TestReturnMetrics:
    def test_annualised_return_is_geometric_not_arithmetic(self):
        """+50% then -50% must report a loss, not zero."""
        returns = pd.Series([0.5, -0.5] * 126, index=pd.bdate_range("2020-01-01", periods=252))
        assert returns.mean() == pytest.approx(0.0)
        assert annualised_return(returns) < -0.20

    def test_constant_growth_compounds_correctly(self, index):
        daily = 0.0004
        returns = pd.Series(daily, index=index)
        expected = (1 + daily) ** 252 - 1
        assert annualised_return(returns) == pytest.approx(expected, rel=1e-9)

    def test_volatility_annualises_by_root_252(self, index):
        rng = np.random.default_rng(1)
        returns = pd.Series(rng.normal(0, 0.01, len(index)), index=index)
        assert annualised_volatility(returns) == pytest.approx(
            returns.std(ddof=1) * np.sqrt(252), rel=1e-12
        )

    def test_sharpe_subtracts_the_risk_free_rate(self, index):
        returns = pd.Series(0.0008, index=index)
        rf = pd.Series(0.0002, index=index)
        # Excess returns are constant, so the excess Sharpe is undefined (zero sd).
        assert np.isnan(sharpe(returns, risk_free=rf)) or sharpe(returns, risk_free=rf) > 0

        rng = np.random.default_rng(2)
        noisy = pd.Series(rng.normal(0.0008, 0.01, len(index)), index=index)
        assert sharpe(noisy, risk_free=rf) < sharpe(noisy)

    def test_sortino_ignores_upside_volatility(self, index):
        """Adding a big positive day must not reduce Sortino the way it does Sharpe."""
        rng = np.random.default_rng(3)
        base = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        spiked = base.copy()
        spiked.iloc[100] = 0.25

        assert sortino(spiked) > sortino(base)


class TestDrawdown:
    def test_max_drawdown_of_a_known_path(self):
        # 100 -> 120 -> 60 -> 90: worst peak-to-trough is 120 -> 60 = -50%.
        nav = pd.Series([100.0, 120.0, 60.0, 90.0], index=pd.bdate_range("2020-01-01", periods=4))
        returns = nav.pct_change().dropna()
        assert max_drawdown(returns) == pytest.approx(-0.5)

    def test_monotonic_growth_has_no_drawdown(self, index):
        returns = pd.Series(0.001, index=index)
        assert max_drawdown(returns) == pytest.approx(0.0)
        assert (drawdown_series(returns) <= 1e-12).all()

    def test_drawdown_detail_reports_peak_trough_and_recovery(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        nav = pd.Series([100.0, 120.0, 60.0, 90.0, 130.0], index=dates)
        returns = nav.pct_change().dropna()
        detail = drawdown_detail(returns)

        assert detail["max_drawdown"] == pytest.approx(-0.5)
        assert detail["recovery_date"] == str(dates[4].date())
        assert detail["underwater_now"] == pytest.approx(0.0)

    def test_unrecovered_drawdown_reports_no_recovery_date(self):
        dates = pd.bdate_range("2020-01-01", periods=4)
        nav = pd.Series([100.0, 120.0, 60.0, 70.0], index=dates)
        returns = nav.pct_change().dropna()
        detail = drawdown_detail(returns)
        assert detail["recovery_date"] is None
        assert detail["underwater_now"] < 0

    def test_calmar_is_return_over_max_drawdown(self, index):
        rng = np.random.default_rng(4)
        returns = pd.Series(rng.normal(0.0006, 0.01, len(index)), index=index)
        assert calmar(returns) == pytest.approx(
            annualised_return(returns) / abs(max_drawdown(returns))
        )


class TestTailMetrics:
    def test_var_is_the_quantile(self, index):
        rng = np.random.default_rng(5)
        returns = pd.Series(rng.normal(0, 0.01, len(index)), index=index)
        assert value_at_risk(returns, 0.05) == pytest.approx(returns.quantile(0.05))

    def test_expected_shortfall_is_worse_than_var(self, index):
        rng = np.random.default_rng(6)
        returns = pd.Series(rng.normal(0, 0.01, len(index)), index=index)
        assert expected_shortfall(returns, 0.05) < value_at_risk(returns, 0.05)

    def test_hit_rate_of_an_always_positive_series(self, index):
        assert hit_rate(pd.Series(0.001, index=index)) == pytest.approx(1.0)


class TestRollingAndSubperiods:
    def test_rolling_sharpe_has_the_right_warmup(self, index):
        rng = np.random.default_rng(7)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        rs = rolling_sharpe(returns, window=252)
        assert rs.iloc[:125].isna().all()
        assert rs.iloc[252:].notna().all()

    def test_subperiods_partition_the_sample(self, index):
        rng = np.random.default_rng(8)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        table = subperiod_sharpe(returns, n_periods=3)

        assert len(table) == 3
        assert table["start"].iloc[0] == str(returns.index[0].date())
        assert table["end"].iloc[-1] == str(returns.index[-1].date())

    def test_annual_table_covers_every_year(self, index):
        rng = np.random.default_rng(9)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        benchmark = pd.Series(rng.normal(0.0003, 0.01, len(index)), index=index)
        table = annual_table(returns, benchmark=benchmark)

        assert set(table.index) == set(returns.index.year.unique())
        assert "excess" in table.columns
        for year in table.index:
            chunk = returns[returns.index.year == year]
            assert table.loc[year, "return"] == pytest.approx((1 + chunk).prod() - 1)


class TestSummarise:
    def test_summary_contains_the_headline_fields(self, index):
        rng = np.random.default_rng(10)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        benchmark = pd.Series(rng.normal(0.0003, 0.009, len(index)), index=index)
        summary = summarise(returns, benchmark=benchmark)

        for key in (
            "sharpe",
            "annualised_return",
            "annualised_volatility",
            "max_drawdown",
            "information_ratio",
            "tracking_error",
        ):
            assert key in summary
            assert summary[key] is not None

    def test_information_ratio_is_zero_against_itself(self, index):
        rng = np.random.default_rng(11)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(index)), index=index)
        summary = summarise(returns, benchmark=returns)
        assert summary["excess_return"] == pytest.approx(0.0, abs=1e-12)
        assert np.isnan(summary["information_ratio"]) or summary["information_ratio"] == 0
