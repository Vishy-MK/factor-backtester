"""Lookahead-bias regression tests.

If someone "optimises" pit_store.py by joining on as_of_date, these tests must
fail loudly.  They are deliberately the first tests in the suite.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ingestion.pit_store import LookaheadError, PITStore, assert_no_lookahead


def _late_reporter() -> PITStore:
    """One ticker whose FY2023 book value is not public until 2024-02-22."""
    return PITStore.from_records(
        [
            # period ending          published                value
            dict(ticker="AAA", as_of_date="2022-12-31", known_date="2023-02-20", bvps=10.0),
            dict(ticker="AAA", as_of_date="2023-12-31", known_date="2024-02-22", bvps=99.0),
        ]
    )


class TestLeakage:
    def test_late_report_is_invisible_before_publication(self):
        store = _late_reporter()
        # The period has ended, the number exists in the world, but nobody knows it.
        snap = store.snapshot("2024-01-15")
        assert snap.loc["AAA", "bvps"] == 10.0, "backtest saw a value before it was public"
        assert snap.loc["AAA", "as_of_date"] == pd.Timestamp("2022-12-31")

    def test_value_becomes_visible_on_publication_date(self):
        store = _late_reporter()
        assert store.snapshot("2024-02-21").loc["AAA", "bvps"] == 10.0
        # Exact-match on the publication date counts as knowable.
        assert store.snapshot("2024-02-22").loc["AAA", "bvps"] == 99.0
        assert store.snapshot("2024-06-30").loc["AAA", "bvps"] == 99.0

    def test_nothing_known_yet_returns_empty_not_zero(self):
        store = _late_reporter()
        snap = store.snapshot("2020-01-01")
        assert snap.empty, "unknown data must be absent, never zero-filled"

    def test_asof_panel_never_leaks_across_the_full_grid(self):
        store = _late_reporter()
        dates = pd.date_range("2023-01-01", "2024-12-31", freq="ME")
        panel = store.asof_panel(dates, tickers=["AAA"])

        # The blunt invariant: no joined row may carry a known_date in its future.
        assert_no_lookahead(panel, store)

        before = panel[panel["date"] < pd.Timestamp("2024-02-22")]["bvps"].dropna()
        assert (before == 10.0).all()
        after = panel[panel["date"] >= pd.Timestamp("2024-02-29")]["bvps"]
        assert (after == 99.0).all()

    def test_assert_no_lookahead_catches_a_deliberately_corrupted_join(self):
        store = _late_reporter()
        dates = pd.date_range("2023-01-01", "2024-12-31", freq="ME")
        panel = store.asof_panel(dates, tickers=["AAA"])

        # Simulate the classic bug: join on as_of_date instead of known_date.
        corrupted = panel.copy()
        corrupted.loc[corrupted.index[0], "known_date"] = pd.Timestamp("2030-01-01")
        with pytest.raises(LookaheadError):
            assert_no_lookahead(corrupted, store)


class TestVintageSemantics:
    def test_restatement_of_an_older_period_does_not_supersede_a_newer_one(self):
        store = PITStore.from_records(
            [
                dict(ticker="AAA", as_of_date="2023-06-30", known_date="2023-08-15", bvps=20.0),
                dict(ticker="AAA", as_of_date="2023-09-30", known_date="2023-11-15", bvps=30.0),
                # A correction to Q2 arriving after Q3 is already out.
                dict(ticker="AAA", as_of_date="2023-06-30", known_date="2023-12-01", bvps=21.0),
            ]
        )
        snap = store.snapshot("2024-01-01")
        assert snap.loc["AAA", "bvps"] == 30.0
        assert snap.loc["AAA", "as_of_date"] == pd.Timestamp("2023-09-30")

    def test_restatement_of_the_latest_period_does_supersede(self):
        store = PITStore.from_records(
            [
                dict(ticker="AAA", as_of_date="2023-09-30", known_date="2023-11-15", bvps=30.0),
                dict(ticker="AAA", as_of_date="2023-09-30", known_date="2023-12-01", bvps=31.5),
            ]
        )
        assert store.snapshot("2023-11-30").loc["AAA", "bvps"] == 30.0
        assert store.snapshot("2023-12-31").loc["AAA", "bvps"] == 31.5

    def test_tickers_are_independent(self):
        store = PITStore.from_records(
            [
                dict(ticker="AAA", as_of_date="2023-12-31", known_date="2024-02-01", bvps=1.0),
                dict(ticker="BBB", as_of_date="2023-12-31", known_date="2024-04-01", bvps=2.0),
            ]
        )
        snap = store.snapshot("2024-03-01")
        assert list(snap.index) == ["AAA"], "BBB had not filed yet"


class TestInvariants:
    def test_known_before_as_of_is_rejected(self):
        with pytest.raises(LookaheadError):
            PITStore.from_records(
                [dict(ticker="AAA", as_of_date="2024-03-31", known_date="2024-01-01", bvps=1.0)]
            )

    def test_null_keys_are_rejected(self):
        with pytest.raises(LookaheadError):
            PITStore.from_records(
                [dict(ticker="AAA", as_of_date=None, known_date="2024-01-01", bvps=1.0)]
            )

    def test_roundtrip_through_parquet_preserves_semantics(self, tmp_path):
        store = _late_reporter()
        path = store.to_parquet(tmp_path / "pit.parquet")
        reloaded = PITStore.from_parquet(path)
        pd.testing.assert_frame_equal(store.frame, reloaded.frame)
        assert reloaded.snapshot("2024-01-15").loc["AAA", "bvps"] == 10.0


class TestWidePanel:
    def test_wide_panel_shape_and_alignment(self):
        store = PITStore.from_records(
            [
                dict(ticker="AAA", as_of_date="2023-12-31", known_date="2024-02-01", bvps=1.0),
                dict(ticker="BBB", as_of_date="2023-12-31", known_date="2024-04-01", bvps=2.0),
            ]
        )
        dates = pd.to_datetime(["2024-03-01", "2024-05-01"])
        wide = store.wide(dates, "bvps", tickers=["AAA", "BBB"])
        assert wide.shape == (2, 2)
        assert pd.isna(wide.loc[pd.Timestamp("2024-03-01"), "BBB"])
        assert wide.loc[pd.Timestamp("2024-05-01"), "BBB"] == 2.0
