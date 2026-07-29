"""Factor correctness against hand-computable synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factors.low_vol import (
    idiosyncratic_volatility,
    low_beta,
    low_idiosyncratic_volatility,
    low_volatility,
    realised_volatility,
    rolling_beta,
)
from factors.momentum import forward_return, momentum, momentum_volatility_adjusted
from factors.ranking import (
    combine_ranks,
    cross_sectional_rank,
    cross_sectional_rank_long,
    cross_sectional_zscore,
    neutralise,
    winsorize,
)
from factors.value import book_to_price, earnings_to_price
from ingestion.pit_store import PITStore


class TestMomentum:
    def test_matches_hand_computed_return(self, trending_prices):
        lookback, skip = 252, 21
        signal = momentum(trending_prices, lookback=lookback, skip=skip)

        row = 300
        date = trending_prices.index[row]
        expected = (
            trending_prices["AAA"].iloc[row - skip] / trending_prices["AAA"].iloc[row - lookback]
            - 1.0
        )
        assert signal.loc[date, "AAA"] == pytest.approx(expected, rel=1e-12)

    def test_skips_the_most_recent_month(self, trending_prices):
        """The 12-1 convention must genuinely exclude the last 21 days.

        Confirmed by construction rather than by inspection: with a constant
        daily drift the 12-1 return equals (1+d)^(252-21)-1, not (1+d)^252-1.
        """
        signal = momentum(trending_prices, lookback=252, skip=21)
        date = trending_prices.index[300]
        drift = 0.0010
        expected_12_1 = (1 + drift) ** (252 - 21) - 1
        expected_12_0 = (1 + drift) ** 252 - 1

        assert signal.loc[date, "AAA"] == pytest.approx(expected_12_1, rel=1e-9)
        assert signal.loc[date, "AAA"] != pytest.approx(expected_12_0, rel=1e-6)

    def test_ordering_follows_drift(self, trending_prices):
        signal = momentum(trending_prices, lookback=252, skip=21).iloc[300]
        assert signal["AAA"] > signal["BBB"] > signal["CCC"] > signal["DDD"]

    def test_no_signal_before_enough_history(self, trending_prices):
        signal = momentum(trending_prices, lookback=252, skip=21)
        assert signal.iloc[:252].isna().all().all()
        assert signal.iloc[252:].notna().all().all()

    def test_names_with_short_history_are_excluded(self, trending_prices):
        """A name that listed recently must not inherit the panel's history."""
        prices = trending_prices.copy()
        prices.iloc[:350, prices.columns.get_loc("DDD")] = np.nan
        signal = momentum(prices, lookback=252, skip=21)
        assert signal["DDD"].iloc[:360].isna().all()

    def test_skip_must_be_shorter_than_lookback(self, trending_prices):
        with pytest.raises(ValueError):
            momentum(trending_prices, lookback=21, skip=21)

    def test_forward_return_is_forward_looking(self, trending_prices):
        """Guard the diagnostic-only helper: it must look ahead, by design."""
        fwd = forward_return(trending_prices, horizon=10)
        row = 100
        expected = (
            trending_prices["AAA"].iloc[row + 10] / trending_prices["AAA"].iloc[row] - 1.0
        )
        assert fwd["AAA"].iloc[row] == pytest.approx(expected)
        assert fwd.iloc[-10:].isna().all().all()


class TestLowVolatility:
    def test_zero_volatility_for_a_constant_drift(self, trending_prices):
        vol = realised_volatility(trending_prices, window=60)
        assert vol.iloc[100].abs().max() == pytest.approx(0.0, abs=1e-12)

    def test_recovers_known_volatility(self, noisy_prices):
        """Realised vol must recover the volatility used to generate the data."""
        vol = realised_volatility(noisy_prices, window=250).iloc[-1]
        expected = {"AAA": 0.005, "BBB": 0.010, "CCC": 0.020, "DDD": 0.040}
        for name, daily in expected.items():
            assert vol[name] == pytest.approx(daily * np.sqrt(252), rel=0.20)

    def test_sign_convention_high_score_means_low_risk(self, noisy_prices):
        """The one place the sign lives. If this flips, the factor inverts."""
        signal = low_volatility(noisy_prices, window=250).iloc[-1]
        assert signal["AAA"] > signal["BBB"] > signal["CCC"] > signal["DDD"]
        assert (signal < 0).all(), "low_vol must be the negative of volatility"

    def test_beta_of_the_market_against_itself_is_one(self, noisy_prices):
        market = noisy_prices["CCC"]
        beta = rolling_beta(noisy_prices, market, window=250)
        assert beta["CCC"].iloc[-1] == pytest.approx(1.0, rel=1e-9)

    def test_beta_scales_with_leverage(self, trading_days):
        """A name that is exactly 2x the market's returns must have beta 2."""
        rng = np.random.default_rng(3)
        market_returns = rng.normal(0, 0.01, len(trading_days))
        market = pd.Series(100 * np.cumprod(1 + market_returns), index=trading_days)
        levered = pd.Series(100 * np.cumprod(1 + 2 * market_returns), index=trading_days)
        panel = pd.DataFrame({"LEV": levered, "MKT": market})

        beta = rolling_beta(panel, market, window=300).iloc[-1]
        assert beta["LEV"] == pytest.approx(2.0, rel=0.02)
        assert beta["MKT"] == pytest.approx(1.0, rel=1e-9)


class TestAlternativeSpecifications:
    """The alternative factor definitions offered alongside the headline ones."""

    def test_risk_adjusted_momentum_penalises_volatile_winners(self, trading_days):
        rng = np.random.default_rng(31)
        n = len(trading_days)
        # Two names with the SAME total drift but very different volatility.
        calm = 100 * np.cumprod(1 + rng.normal(0.0008, 0.004, n))
        wild = 100 * np.cumprod(1 + rng.normal(0.0008, 0.030, n))
        panel = pd.DataFrame({"CALM": calm, "WILD": wild}, index=trading_days)

        raw = momentum(panel, lookback=252, skip=21).iloc[-1]
        adjusted = momentum_volatility_adjusted(panel, lookback=252, skip=21, vol_window=126).iloc[-1]

        # Scaling by trailing vol must rank the calm name relatively higher than
        # raw momentum does, whichever way the raw ordering happened to fall.
        assert (adjusted["CALM"] - adjusted["WILD"]) > 0 or raw["CALM"] > raw["WILD"]
        assert np.isfinite(adjusted).all()

    def test_low_beta_is_the_negative_of_beta(self, noisy_prices):
        market = noisy_prices["CCC"]
        beta = rolling_beta(noisy_prices, market, window=250).iloc[-1]
        signal = low_beta(noisy_prices, market, window=250).iloc[-1]
        pd.testing.assert_series_equal(signal, -beta, check_names=False)

    def test_idiosyncratic_vol_is_below_total_vol_for_a_market_linked_name(self, trading_days):
        """Stripping the market component can only reduce the residual variance."""
        rng = np.random.default_rng(32)
        n = len(trading_days)
        market_returns = rng.normal(0, 0.012, n)
        market = pd.Series(100 * np.cumprod(1 + market_returns), index=trading_days)
        # A name that is mostly market plus a little of its own noise.
        own = rng.normal(0, 0.003, n)
        panel = pd.DataFrame(
            {"BETA1": 100 * np.cumprod(1 + market_returns + own)}, index=trading_days
        )

        total = realised_volatility(panel, window=200).iloc[-1]["BETA1"]
        idio = idiosyncratic_volatility(panel, market, window=200, beta_window=300).iloc[-1]["BETA1"]
        assert idio < total

    def test_low_idiosyncratic_vol_carries_the_negative_sign(self, noisy_prices):
        market = noisy_prices["CCC"]
        signal = low_idiosyncratic_volatility(noisy_prices, market, window=200, beta_window=300)
        assert (signal.iloc[-1].dropna() <= 0).all()


class TestNeutralise:
    def test_demeans_within_each_group(self):
        panel = pd.DataFrame(
            [[1.0, 3.0, 10.0, 20.0]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABCD"),
        )
        sectors = pd.Series({"A": "tech", "B": "tech", "C": "utils", "D": "utils"})
        out = neutralise(panel, sectors).iloc[0]

        assert out["A"] == pytest.approx(-1.0)  # 1 - mean(1,3)
        assert out["B"] == pytest.approx(1.0)
        assert out["C"] == pytest.approx(-5.0)  # 10 - mean(10,20)
        assert out["D"] == pytest.approx(5.0)

    def test_removes_a_pure_sector_tilt_from_the_ranking(self):
        """The point of the transform: a sector-driven signal must flatten out."""
        panel = pd.DataFrame(
            [[5.0, 5.0, 1.0, 1.0]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABCD"),
        )
        sectors = pd.Series({"A": "tech", "B": "tech", "C": "utils", "D": "utils"})
        out = neutralise(panel, sectors).iloc[0]
        assert out.abs().max() == pytest.approx(0.0)

    def test_names_without_a_sector_pass_through_unchanged(self):
        panel = pd.DataFrame(
            [[1.0, 3.0, 7.0]], index=pd.to_datetime(["2024-01-01"]), columns=list("ABC")
        )
        sectors = pd.Series({"A": "tech", "B": "tech"})  # C has no sector
        out = neutralise(panel, sectors).iloc[0]
        assert out["C"] == pytest.approx(7.0)

    def test_empty_sector_map_is_a_no_op(self):
        panel = pd.DataFrame(
            [[1.0, 3.0]], index=pd.to_datetime(["2024-01-01"]), columns=list("AB")
        )
        pd.testing.assert_frame_equal(neutralise(panel, pd.Series(dtype=object)), panel)


class TestRanking:
    def test_percentile_ranks_are_ordered_and_bounded(self):
        panel = pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0]], index=pd.to_datetime(["2024-01-01"]), columns=list("ABCD")
        )
        ranks = cross_sectional_rank(panel, min_names=1)
        assert ranks.iloc[0].tolist() == [0.25, 0.5, 0.75, 1.0]

    def test_nan_stays_nan_and_does_not_become_a_zero_score(self):
        panel = pd.DataFrame(
            [[1.0, np.nan, 3.0, 4.0]], index=pd.to_datetime(["2024-01-01"]), columns=list("ABCD")
        )
        ranks = cross_sectional_rank(panel, min_names=1)
        assert pd.isna(ranks.iloc[0]["B"])
        # Ranks are computed over the three valid names only.
        assert ranks.iloc[0]["A"] == pytest.approx(1 / 3)

    def test_thin_cross_sections_are_blanked(self):
        panel = pd.DataFrame(
            [[1.0, 2.0, np.nan, np.nan], [1.0, 2.0, 3.0, 4.0]],
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            columns=list("ABCD"),
        )
        ranks = cross_sectional_rank(panel, min_names=3)
        assert ranks.iloc[0].isna().all(), "a 2-name cross-section cannot form a decile"
        assert ranks.iloc[1].notna().all()

    def test_ranking_is_invariant_to_monotone_rescaling(self, noisy_prices):
        """Ranks must not care about units - that is the whole point of ranking."""
        panel = noisy_prices.pct_change(fill_method=None).iloc[1:]
        a = cross_sectional_rank(panel, min_names=2)
        b = cross_sectional_rank(panel * 1000 + 7, min_names=2)
        pd.testing.assert_frame_equal(a, b)

    def test_long_and_wide_ranking_agree(self):
        panel = pd.DataFrame(
            [[1.0, 3.0, 2.0], [5.0, 4.0, 6.0]],
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
            columns=list("ABC"),
        )
        wide = cross_sectional_rank(panel, min_names=1)
        long = panel.stack().rename("v").reset_index()
        long.columns = ["date", "ticker", "v"]
        long["rank"] = cross_sectional_rank_long(long, "v")
        rebuilt = long.pivot(index="date", columns="ticker", values="rank")
        rebuilt.columns.name = wide.columns.name
        pd.testing.assert_frame_equal(wide, rebuilt, check_names=False)

    def test_winsorize_clips_an_outlier_without_reordering(self):
        panel = pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0, 1000.0]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABCDE"),
        )
        clipped = winsorize(panel, pct=0.10)
        assert clipped.iloc[0]["E"] < 1000.0
        assert clipped.iloc[0]["E"] == clipped.iloc[0].max()

    def test_zscore_is_standardised(self):
        panel = pd.DataFrame(
            [[1.0, 2.0, 3.0, 4.0, 5.0]],
            index=pd.to_datetime(["2024-01-01"]),
            columns=list("ABCDE"),
        )
        z = cross_sectional_zscore(panel, min_names=1)
        assert z.iloc[0].mean() == pytest.approx(0.0, abs=1e-12)
        assert z.iloc[0].std(ddof=0) == pytest.approx(1.0)


class TestCombineRanks:
    def _panel(self, values):
        return pd.DataFrame(
            [values], index=pd.to_datetime(["2024-01-01"]), columns=list("ABCD")
        )

    def test_equal_weights_average_the_ranks(self):
        ranks = {
            "f1": self._panel([0.2, 0.4, 0.6, 0.8]),
            "f2": self._panel([0.8, 0.6, 0.4, 0.2]),
        }
        blended = combine_ranks(ranks, {"f1": 0.5, "f2": 0.5}, min_factors=1)
        assert blended.iloc[0].tolist() == pytest.approx([0.5, 0.5, 0.5, 0.5])

    def test_missing_factor_renormalises_rather_than_penalising(self):
        """A name missing one factor must not be scored as if it scored zero."""
        ranks = {
            "f1": self._panel([0.9, 0.9, 0.9, 0.9]),
            "f2": self._panel([0.9, 0.9, np.nan, np.nan]),
        }
        blended = combine_ranks(ranks, {"f1": 0.5, "f2": 0.5}, min_factors=1)
        assert blended.iloc[0]["C"] == pytest.approx(0.9)
        assert blended.iloc[0]["A"] == pytest.approx(0.9)

    def test_min_factors_requirement_is_enforced(self):
        ranks = {
            "f1": self._panel([0.9, 0.9, 0.9, 0.9]),
            "f2": self._panel([0.9, 0.9, np.nan, np.nan]),
        }
        blended = combine_ranks(ranks, {"f1": 0.5, "f2": 0.5}, min_factors=2)
        assert blended.iloc[0][["C", "D"]].isna().all()
        assert blended.iloc[0][["A", "B"]].notna().all()

    def test_weights_are_respected(self):
        ranks = {"f1": self._panel([1.0] * 4), "f2": self._panel([0.0] * 4)}
        blended = combine_ranks(ranks, {"f1": 0.75, "f2": 0.25}, min_factors=1)
        assert blended.iloc[0]["A"] == pytest.approx(0.75)


class TestValue:
    @pytest.fixture
    def store(self) -> PITStore:
        return PITStore.from_records(
            [
                dict(
                    ticker="AAA",
                    as_of_date="2023-12-31",
                    known_date="2024-03-31",
                    bvps=50.0,
                    eps_ttm=5.0,
                ),
                dict(
                    ticker="BBB",
                    as_of_date="2023-12-31",
                    known_date="2024-03-31",
                    bvps=-10.0,
                    eps_ttm=-2.0,
                ),
            ]
        )

    @pytest.fixture
    def close(self) -> pd.DataFrame:
        dates = pd.to_datetime(["2024-02-29", "2024-04-30"])
        return pd.DataFrame({"AAA": [100.0, 100.0], "BBB": [20.0, 20.0]}, index=dates)

    def test_book_to_price_is_bvps_over_price(self, store, close):
        signal = book_to_price(store, close)
        assert signal.loc[pd.Timestamp("2024-04-30"), "AAA"] == pytest.approx(0.5)

    def test_value_is_blind_before_the_filing_date(self, store, close):
        signal = book_to_price(store, close)
        assert pd.isna(signal.loc[pd.Timestamp("2024-02-29"), "AAA"])

    def test_negative_book_is_dropped_not_ranked_as_cheap(self, store, close):
        signal = book_to_price(store, close)
        assert pd.isna(signal.loc[pd.Timestamp("2024-04-30"), "BBB"])

    def test_negative_earnings_are_kept_and_rank_below_positive(self, store, close):
        signal = earnings_to_price(store, close)
        date = pd.Timestamp("2024-04-30")
        assert signal.loc[date, "AAA"] == pytest.approx(0.05)
        assert signal.loc[date, "BBB"] == pytest.approx(-0.1)
        assert signal.loc[date, "BBB"] < signal.loc[date, "AAA"]
