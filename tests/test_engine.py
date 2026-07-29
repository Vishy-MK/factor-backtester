"""Backtest engine: execution timing, weight drift, and cost accounting.

The single most valuable test in this file is
``test_signal_on_the_decision_date_cannot_be_traded_the_same_day``.  It plants a
price jump that is only exploitable by a backtest that trades at the close of the
decision date, and asserts the engine does not collect it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import _period_bounds, run_backtest
from config import FrictionConfig

FREE = FrictionConfig(commission_bps=0.0, spread_bps=0.0, use_impact=False)


def _panel(values: dict[str, list[float]], index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(values, index=index).astype("float64")


@pytest.fixture
def days() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=40)


class TestExecutionTiming:
    def test_signal_on_the_decision_date_cannot_be_traded_the_same_day(self, days):
        """The lookahead trap, planted deliberately.

        AAA gaps up 50% overnight between the decision date's close and the next
        open.  A backtest that executes at the decision close would capture the
        entire gap.  Ours buys at the open *after* the gap, so it must capture
        none of it.
        """
        n = len(days)
        close = np.full(n, 100.0)
        open_ = np.full(n, 100.0)

        decision_idx = 10
        # Everything from the open after the decision onwards is 50% higher.
        open_[decision_idx + 1 :] = 150.0
        close[decision_idx + 1 :] = 150.0

        close_panel = _panel({"AAA": close.tolist(), "CASH": [100.0] * n}, days)
        open_panel = _panel({"AAA": open_.tolist(), "CASH": [100.0] * n}, days)

        weights = pd.DataFrame(
            [[1.0, 0.0]], index=[days[decision_idx]], columns=["AAA", "CASH"]
        )
        result = run_backtest(weights, close_panel, open_panel, FREE)

        total = float((1 + result.net_returns).prod() - 1)
        assert total == pytest.approx(0.0, abs=1e-12), (
            "engine captured an overnight gap it could not have traded on"
        )

    def test_overnight_gap_accrues_to_the_previously_held_book(self, days):
        """The other half of the same discipline.

        A name already held must earn the overnight move, because the position
        existed before the open.  Skipping that segment would quietly hand the
        strategy free money on names it had not yet bought.
        """
        n = len(days)
        close = np.full(n, 100.0)
        open_ = np.full(n, 100.0)

        first, second = 5, 15
        open_[second:] = 120.0
        close[second:] = 120.0

        close_panel = _panel({"AAA": close.tolist()}, days)
        open_panel = _panel({"AAA": open_.tolist()}, days)

        weights = pd.DataFrame([[1.0], [1.0]], index=[days[first], days[second]], columns=["AAA"])
        result = run_backtest(weights, close_panel, open_panel, FREE)

        total = float((1 + result.net_returns).prod() - 1)
        assert total == pytest.approx(0.20, rel=1e-9)

    def test_returns_start_the_day_after_the_first_decision(self, days):
        close_panel = _panel({"AAA": [100.0] * len(days)}, days)
        weights = pd.DataFrame([[1.0]], index=[days[10]], columns=["AAA"])
        result = run_backtest(weights, close_panel, close_panel, FREE)
        assert result.net_returns.index[0] == days[11]

    def test_a_final_decision_with_no_next_day_is_dropped(self, days):
        close_panel = _panel({"AAA": [100.0] * len(days)}, days)
        weights = pd.DataFrame(
            [[1.0], [1.0]], index=[days[10], days[-1]], columns=["AAA"]
        )
        result = run_backtest(weights, close_panel, close_panel, FREE)
        assert len(result.cost_log) == 1, "cannot execute a decision made on the last bar"

    def test_period_bounds_are_contiguous_and_non_overlapping(self, days):
        bounds = _period_bounds(days, pd.DatetimeIndex([days[5], days[15], days[25]]))
        assert bounds == [(6, 16), (16, 26), (26, 40)]


class TestReturnAccounting:
    def test_buy_and_hold_matches_the_underlying(self, days):
        n = len(days)
        prices = 100.0 * np.cumprod(np.full(n, 1.01))
        close_panel = _panel({"AAA": prices.tolist()}, days)

        weights = pd.DataFrame([[1.0]], index=[days[0]], columns=["AAA"])
        result = run_backtest(weights, close_panel, close_panel, FREE)

        expected = prices[-1] / prices[1] - 1.0  # bought at the open of day 1
        assert float((1 + result.net_returns).prod() - 1) == pytest.approx(expected, rel=1e-9)

    def test_equal_weight_two_assets_averages_their_returns(self, days):
        n = len(days)
        a = 100.0 * np.cumprod(np.full(n, 1.02))
        b = 100.0 * np.cumprod(np.full(n, 0.99))
        close_panel = _panel({"A": a.tolist(), "B": b.tolist()}, days)

        weights = pd.DataFrame([[0.5, 0.5]], index=[days[0]], columns=["A", "B"])
        result = run_backtest(weights, close_panel, close_panel, FREE)

        # Buy and hold: the book is 0.5 of each asset's cumulative growth.
        expected = 0.5 * (a[-1] / a[1]) + 0.5 * (b[-1] / b[1]) - 1.0
        assert float((1 + result.net_returns).prod() - 1) == pytest.approx(expected, rel=1e-9)

    def test_weights_drift_rather_than_silently_rebalancing(self, days):
        """Between rebalances the book must NOT be re-equalised each day.

        A daily re-equalisation would earn a spurious short-term reversal profit;
        with one asset compounding at +2% and another at -1%, buy-and-hold and
        daily-rebalanced paths differ measurably, and we assert we are on the
        buy-and-hold path.
        """
        n = len(days)
        a = 100.0 * np.cumprod(np.full(n, 1.02))
        b = 100.0 * np.cumprod(np.full(n, 0.99))
        close_panel = _panel({"A": a.tolist(), "B": b.tolist()}, days)

        weights = pd.DataFrame([[0.5, 0.5]], index=[days[0]], columns=["A", "B"])
        result = run_backtest(weights, close_panel, close_panel, FREE)

        buy_and_hold = 0.5 * (a[-1] / a[1]) + 0.5 * (b[-1] / b[1]) - 1.0
        daily_rebalanced = float(np.prod(1 + 0.5 * 0.02 + 0.5 * -0.01) ** (n - 2) - 1)

        realised = float((1 + result.net_returns).prod() - 1)
        assert realised == pytest.approx(buy_and_hold, rel=1e-9)
        assert realised != pytest.approx(daily_rebalanced, rel=1e-4)

    def test_gross_and_net_are_identical_without_costs(self, days):
        n = len(days)
        prices = 100.0 * np.cumprod(np.full(n, 1.005))
        close_panel = _panel({"AAA": prices.tolist()}, days)
        weights = pd.DataFrame(
            [[1.0], [1.0]], index=[days[5], days[20]], columns=["AAA"]
        )
        result = run_backtest(weights, close_panel, close_panel, FREE)
        pd.testing.assert_series_equal(
            result.gross_returns, result.net_returns, check_names=False
        )

    def test_a_name_that_stops_printing_is_held_flat_not_dropped(self, days):
        """Mid-period delisting is liquidated at the last price, not deleted."""
        n = len(days)
        a = np.full(n, 100.0)
        a[20:] = np.nan  # stops trading
        b = 100.0 * np.cumprod(np.full(n, 1.01))
        close_panel = _panel({"A": a.tolist(), "B": b.tolist()}, days)
        open_panel = close_panel.copy()

        weights = pd.DataFrame([[0.5, 0.5]], index=[days[0]], columns=["A", "B"])
        result = run_backtest(weights, close_panel, open_panel, FREE)

        assert np.isfinite(result.net_returns).all(), "NaN prices leaked into the return series"
        expected = 0.5 * 1.0 + 0.5 * (b[-1] / b[1]) - 1.0
        assert float((1 + result.net_returns).prod() - 1) == pytest.approx(expected, rel=1e-9)


class TestCostAccounting:
    def test_cost_is_charged_on_the_execution_day(self, days):
        n = len(days)
        close_panel = _panel({"AAA": [100.0] * n}, days)
        cfg = FrictionConfig(commission_bps=0.0, spread_bps=50.0, use_impact=False)

        weights = pd.DataFrame([[1.0]], index=[days[10]], columns=["AAA"])
        result = run_backtest(weights, close_panel, close_panel, cfg)

        execution_day = days[11]
        # Traded notional is 1.0 (0% -> 100%), at 50bps.
        assert result.net_returns.loc[execution_day] == pytest.approx(-50 / 1e4, rel=1e-9)
        assert result.net_returns.drop(execution_day).abs().max() == pytest.approx(0.0)

    def test_costs_reduce_net_below_gross(self, days):
        n = len(days)
        a = 100.0 * np.cumprod(np.full(n, 1.01))
        b = 100.0 * np.cumprod(np.full(n, 1.00))
        close_panel = _panel({"A": a.tolist(), "B": b.tolist()}, days)
        cfg = FrictionConfig(commission_bps=2.0, spread_bps=8.0, use_impact=False)

        weights = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            index=[days[5], days[15], days[25]],
            columns=["A", "B"],
        )
        result = run_backtest(weights, close_panel, close_panel, cfg)

        assert float((1 + result.net_returns).prod()) < float((1 + result.gross_returns).prod())
        assert result.stats["net_sharpe"] < result.stats["gross_sharpe"]

    def test_turnover_is_logged_per_rebalance(self, days):
        n = len(days)
        close_panel = _panel({"A": [100.0] * n, "B": [100.0] * n}, days)
        weights = pd.DataFrame(
            [[1.0, 0.0], [0.0, 1.0]], index=[days[5], days[15]], columns=["A", "B"]
        )
        result = run_backtest(weights, close_panel, close_panel, FREE)

        assert len(result.cost_log) == 2
        # First trade: 0 -> 100% of A is 1.0 traded. Second: full switch is 2.0.
        assert result.cost_log["traded_notional"].iloc[0] == pytest.approx(1.0)
        assert result.cost_log["traded_notional"].iloc[1] == pytest.approx(2.0)
        assert result.cost_log["one_way_turnover"].iloc[1] == pytest.approx(1.0)

    def test_holding_the_same_book_incurs_no_turnover(self, days):
        n = len(days)
        close_panel = _panel({"A": [100.0] * n}, days)
        weights = pd.DataFrame(
            [[1.0], [1.0]], index=[days[5], days[15]], columns=["A"]
        )
        result = run_backtest(weights, close_panel, close_panel, FREE)
        assert result.cost_log["traded_notional"].iloc[1] == pytest.approx(0.0)


class TestValidation:
    def test_no_executable_period_raises(self, days):
        close_panel = _panel({"AAA": [100.0] * len(days)}, days)
        weights = pd.DataFrame([[1.0]], index=[days[-1]], columns=["AAA"])
        with pytest.raises(ValueError, match="no executable rebalance"):
            run_backtest(weights, close_panel, close_panel, FREE)

    def test_result_stats_are_populated(self, days):
        n = len(days)
        prices = 100.0 * np.cumprod(np.full(n, 1.003))
        close_panel = _panel({"AAA": prices.tolist()}, days)
        weights = pd.DataFrame([[1.0]], index=[days[3]], columns=["AAA"])
        result = run_backtest(weights, close_panel, close_panel, FREE)

        assert result.stats["n_rebalances"] == 1
        assert result.stats["start"] == str(days[4].date())
        assert np.isfinite(result.nav.iloc[-1])
