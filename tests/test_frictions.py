"""Transaction-cost, turnover and portfolio-construction maths.

The cost model is where a sign error or a factor-of-two silently rewrites the
conclusion, so the arithmetic is pinned to hand-computed values throughout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.frictions import (
    average_daily_volume,
    compute_trade_cost,
    cost_summary,
    liquidity_mask,
)
from backtest.portfolio import (
    _apply_weight_cap,
    build_weights,
    portfolio_stats,
    rebalance_dates,
    select_top_quantile,
    turnover,
)
from config import FrictionConfig, PortfolioConfig


@pytest.fixture
def no_impact_cfg() -> FrictionConfig:
    return FrictionConfig(commission_bps=1.0, spread_bps=4.0, use_impact=False)


class TestTradeCostArithmetic:
    def test_traded_notional_is_two_way(self, no_impact_cfg):
        """Selling 10% of A to buy 10% of B is 0.20 of traded notional, not 0.10."""
        current = np.array([0.5, 0.5, 0.0])
        target = np.array([0.4, 0.6, 0.0])
        cost = compute_trade_cost(target, current, None, no_impact_cfg)
        assert cost.traded_notional == pytest.approx(0.20)
        assert cost.one_way_turnover == pytest.approx(0.10)

    def test_cost_equals_traded_notional_times_bps(self, no_impact_cfg):
        current = np.array([0.0, 0.0])
        target = np.array([0.5, 0.5])
        cost = compute_trade_cost(target, current, None, no_impact_cfg)

        assert cost.traded_notional == pytest.approx(1.0)
        assert cost.commission == pytest.approx(1.0 * 1.0 / 1e4)
        assert cost.spread == pytest.approx(1.0 * 4.0 / 1e4)
        assert cost.total == pytest.approx(5.0 / 1e4)
        assert cost.total_bps == pytest.approx(5.0)

    def test_no_trade_costs_nothing(self, no_impact_cfg):
        weights = np.array([0.3, 0.7])
        cost = compute_trade_cost(weights, weights, None, no_impact_cfg)
        assert cost.total == 0.0
        assert cost.total_bps == 0.0

    def test_cost_is_direction_agnostic(self, no_impact_cfg):
        """Buying and selling the same notional must cost the same."""
        buy = compute_trade_cost(np.array([0.5]), np.array([0.0]), None, no_impact_cfg)
        sell = compute_trade_cost(np.array([0.0]), np.array([0.5]), None, no_impact_cfg)
        assert buy.total == pytest.approx(sell.total)

    def test_nan_weights_are_treated_as_no_holding(self, no_impact_cfg):
        cost = compute_trade_cost(
            np.array([0.5, np.nan]), np.array([np.nan, 0.5]), None, no_impact_cfg
        )
        assert cost.traded_notional == pytest.approx(1.0)

    def test_cost_scales_linearly_with_bps(self):
        current, target = np.array([0.0]), np.array([1.0])
        cheap = compute_trade_cost(
            target, current, None, FrictionConfig(commission_bps=1, spread_bps=4, use_impact=False)
        )
        dear = compute_trade_cost(
            target, current, None, FrictionConfig(commission_bps=2, spread_bps=8, use_impact=False)
        )
        assert dear.total == pytest.approx(2 * cheap.total)


class TestMarketImpact:
    def test_impact_follows_the_square_root_law(self):
        """Quadrupling participation must roughly double the impact per unit."""
        cfg = FrictionConfig(
            commission_bps=0, spread_bps=0, use_impact=True, impact_coefficient=10.0, aum=1e6
        )
        small = compute_trade_cost(np.array([1.0]), np.array([0.0]), np.array([1e8]), cfg)
        large = compute_trade_cost(np.array([1.0]), np.array([0.0]), np.array([0.25e8]), cfg)
        assert large.impact == pytest.approx(2 * small.impact, rel=1e-9)

    def test_impact_matches_the_closed_form(self):
        cfg = FrictionConfig(
            commission_bps=0, spread_bps=0, use_impact=True, impact_coefficient=10.0, aum=1e7
        )
        adv = np.array([1e8])
        cost = compute_trade_cost(np.array([1.0]), np.array([0.0]), adv, cfg)
        # participation = 1.0 * 1e7 / 1e8 = 0.10 -> 10 * sqrt(0.10) bps
        expected_bps = 10.0 * np.sqrt(0.10)
        assert cost.impact == pytest.approx(1.0 * expected_bps / 1e4)

    def test_impact_grows_with_aum_making_capacity_finite(self):
        adv = np.array([1e8])
        small_fund = FrictionConfig(commission_bps=0, spread_bps=0, aum=1e7)
        big_fund = FrictionConfig(commission_bps=0, spread_bps=0, aum=1e10)
        small = compute_trade_cost(np.array([1.0]), np.array([0.0]), adv, small_fund)
        big = compute_trade_cost(np.array([1.0]), np.array([0.0]), adv, big_fund)
        assert big.impact > 10 * small.impact

    def test_missing_adv_disables_impact_rather_than_guessing(self):
        cfg = FrictionConfig(commission_bps=0, spread_bps=0, use_impact=True)
        cost = compute_trade_cost(
            np.array([1.0]), np.array([0.0]), np.array([np.nan]), cfg
        )
        assert cost.impact == 0.0

    def test_impact_can_be_switched_off(self):
        on = FrictionConfig(commission_bps=0, spread_bps=0, use_impact=True, aum=1e9)
        off = FrictionConfig(commission_bps=0, spread_bps=0, use_impact=False, aum=1e9)
        adv = np.array([1e7])
        assert compute_trade_cost(np.array([1.0]), np.array([0.0]), adv, on).impact > 0
        assert compute_trade_cost(np.array([1.0]), np.array([0.0]), adv, off).impact == 0.0


class TestTurnoverAndLiquidity:
    def test_turnover_helper_matches_trade_cost(self):
        prev = pd.Series({"A": 0.5, "B": 0.5})
        target = pd.Series({"A": 0.25, "C": 0.75})
        # |0.25-0.5| + |0-0.5| + |0.75-0| = 0.25 + 0.5 + 0.75
        assert turnover(prev, target) == pytest.approx(1.5)

    def test_average_daily_volume_is_backward_looking(self):
        index = pd.bdate_range("2024-01-01", periods=10)
        dv = pd.DataFrame({"A": np.arange(1, 11, dtype="float64")}, index=index)
        adv = average_daily_volume(dv, window=4)
        # The value at position 9 must average positions 6..9 only.
        assert adv["A"].iloc[9] == pytest.approx(np.mean([7, 8, 9, 10]))

    def test_liquidity_mask_screens_thin_names(self):
        index = pd.bdate_range("2024-01-01", periods=20)
        dv = pd.DataFrame(
            {"LIQUID": np.full(20, 1e8), "THIN": np.full(20, 1e5)}, index=index
        )
        mask = liquidity_mask(dv, min_dollar_volume=5e6, window=5)
        assert mask["LIQUID"].iloc[-1]
        assert not mask["THIN"].iloc[-1]

    def test_cost_summary_annualises_consistently(self):
        log = pd.DataFrame(
            {
                "holding_days": [21] * 12,
                "one_way_turnover": [0.25] * 12,
                "traded_notional": [0.5] * 12,
                "commission": [1e-5] * 12,
                "spread": [2e-5] * 12,
                "impact": [1e-5] * 12,
                "total": [4e-5] * 12,
            }
        )
        summary = cost_summary(log)
        assert summary["avg_one_way_turnover"] == pytest.approx(0.25)
        assert summary["annualised_turnover"] == pytest.approx(0.25 * 12)
        assert summary["avg_cost_bps_of_traded"] == pytest.approx(4e-5 / 0.5 * 1e4)
        assert summary["spread_share"] == pytest.approx(0.5)


class TestPortfolioConstruction:
    @pytest.fixture
    def ranks(self) -> pd.DataFrame:
        # 20 names, ranks 0.05 .. 1.00 on a single date.
        values = np.linspace(0.05, 1.0, 20)
        return pd.DataFrame(
            [values], index=pd.to_datetime(["2024-01-31"]), columns=[f"T{i:02d}" for i in range(20)]
        )

    def test_top_decile_selects_the_top_tenth(self, ranks):
        eligible = pd.DataFrame(True, index=ranks.index, columns=ranks.columns)
        selected = select_top_quantile(ranks, eligible, top_quantile=0.90, min_names=5)
        assert selected.sum(axis=1).iloc[0] == 2  # 10% of 20 names
        assert selected.iloc[0][["T18", "T19"]].all()

    def test_ineligible_names_are_excluded_and_ranks_recomputed(self, ranks):
        """Screening out the top names must promote the next ones, not shrink the book."""
        eligible = pd.DataFrame(True, index=ranks.index, columns=ranks.columns)
        eligible.loc[:, ["T18", "T19"]] = False
        selected = select_top_quantile(ranks, eligible, top_quantile=0.90, min_names=5)
        assert selected.sum(axis=1).iloc[0] == 2
        assert selected.iloc[0][["T16", "T17"]].all()

    def test_equal_weights_sum_to_one(self, ranks):
        eligible = pd.DataFrame(True, index=ranks.index, columns=ranks.columns)
        cfg = PortfolioConfig(top_quantile=0.5, min_names=5, max_weight=1.0)
        weights = build_weights(ranks, eligible, cfg)
        assert weights.sum(axis=1).iloc[0] == pytest.approx(1.0)
        held = weights.iloc[0][weights.iloc[0] > 0]
        assert held.nunique() == 1, "equal weighting must give identical weights"

    def test_inverse_vol_weights_favour_calm_names(self, ranks):
        eligible = pd.DataFrame(True, index=ranks.index, columns=ranks.columns)
        vol = pd.DataFrame(
            [np.linspace(0.1, 0.5, 20)], index=ranks.index, columns=ranks.columns
        )
        cfg = PortfolioConfig(
            top_quantile=0.5, min_names=5, max_weight=1.0, weighting="inverse_vol"
        )
        weights = build_weights(ranks, eligible, cfg, volatility=vol).iloc[0]
        held = weights[weights > 0]
        # Within the selected set, lower vol (lower index) must carry more weight.
        assert held.iloc[0] > held.iloc[-1]
        assert weights.sum() == pytest.approx(1.0)

    def test_weight_cap_is_respected_and_book_stays_fully_invested(self):
        weights = pd.DataFrame(
            [[0.5, 0.3, 0.2]], index=pd.to_datetime(["2024-01-31"]), columns=list("ABC")
        )
        capped = _apply_weight_cap(weights, max_weight=0.4)
        assert capped.iloc[0].max() <= 0.4 + 1e-12
        assert capped.sum(axis=1).iloc[0] == pytest.approx(1.0)

    def test_weight_cap_cannot_be_breached_by_redistribution(self):
        weights = pd.DataFrame(
            [[0.7, 0.29, 0.01]], index=pd.to_datetime(["2024-01-31"]), columns=list("ABC")
        )
        capped = _apply_weight_cap(weights, max_weight=0.4)
        assert capped.iloc[0].max() <= 0.4 + 1e-9

    def test_thin_cross_section_produces_no_portfolio(self):
        ranks = pd.DataFrame(
            [[0.5, 1.0]], index=pd.to_datetime(["2024-01-31"]), columns=list("AB")
        )
        eligible = pd.DataFrame(True, index=ranks.index, columns=ranks.columns)
        cfg = PortfolioConfig(min_names=15)
        weights = build_weights(ranks, eligible, cfg)
        assert weights.sum(axis=1).iloc[0] == 0.0

    def test_portfolio_stats_effective_n(self):
        weights = pd.DataFrame(
            [[0.25] * 4], index=pd.to_datetime(["2024-01-31"]), columns=list("ABCD")
        )
        stats = portfolio_stats(weights)
        assert stats["n_positions"].iloc[0] == 4
        assert stats["effective_n"].iloc[0] == pytest.approx(4.0)


class TestRebalanceDates:
    def test_snaps_to_real_trading_days(self):
        """Month-end must be the last *trading* day, never a weekend."""
        days = pd.bdate_range("2024-01-01", "2024-06-30")
        rebals = rebalance_dates(days, "ME")
        assert all(d in set(days) for d in rebals)
        assert rebals[0] == pd.Timestamp("2024-01-31")
        # 2024-03-31 was a Sunday; the last trading day was Friday the 29th.
        assert pd.Timestamp("2024-03-29") in set(rebals)

    def test_quarterly_frequency_is_supported(self):
        days = pd.bdate_range("2024-01-01", "2024-12-31")
        assert len(rebalance_dates(days, "QE")) == 4
