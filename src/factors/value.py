"""Value factor: book-to-price and earnings-to-price from the PIT store.

Both ratios put the fundamental in the numerator and price in the denominator
(B/P, E/P) rather than the more familiar P/B and P/E.  That is deliberate:
P/B explodes towards infinity as book value approaches zero and is undefined
for negative book, so its cross-sectional ranking is dominated by an arithmetic
artefact.  B/P is well behaved, monotone in cheapness, and ranks sensibly.

The fundamental leg comes exclusively from :class:`~ingestion.pit_store.PITStore`
via a ``known_date``-based as-of join, so a filing is invisible until it was
actually published.  The price leg is the close on the decision date.  The
resulting signal therefore updates daily through price while the fundamental
steps only when a filing lands - which is exactly how it behaves in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ingestion.pit_store import PITStore, assert_no_lookahead


def _pit_wide(
    store: PITStore, dates, tickers, column: str, check: bool = True
) -> pd.DataFrame:
    panel = store.asof_panel(dates, tickers=tickers, value_columns=[column])
    if check:
        assert_no_lookahead(panel, store)
    wide = panel.pivot(index="date", columns="ticker", values=column)
    return wide.astype("float64")


def book_to_price(
    store: PITStore, close: pd.DataFrame, dates=None, check_lookahead: bool = True
) -> pd.DataFrame:
    """B/P = point-in-time book value per share / current price.

    Negative book values are dropped rather than ranked: a company with negative
    equity is not "infinitely cheap", it is a different animal, and leaving it in
    puts distressed balance sheets at the top of the value decile.
    """
    dates = close.index if dates is None else pd.DatetimeIndex(dates)
    bvps = _pit_wide(store, dates, list(close.columns), "bvps", check=check_lookahead)
    bvps = bvps.reindex(index=dates, columns=close.columns)
    price = close.reindex(index=dates)

    signal = bvps / price.where(price > 0)
    signal = signal.where(bvps > 0)
    return signal.replace([np.inf, -np.inf], np.nan)


def earnings_to_price(
    store: PITStore, close: pd.DataFrame, dates=None, check_lookahead: bool = True
) -> pd.DataFrame:
    """E/P = point-in-time trailing-twelve-month EPS / current price.

    Unlike book, negative earnings are kept.  A loss-making company genuinely is
    less attractive on this metric and E/P orders that correctly (a negative
    yield ranks below every positive one), whereas P/E would rank it as
    spuriously cheap.
    """
    dates = close.index if dates is None else pd.DatetimeIndex(dates)
    eps = _pit_wide(store, dates, list(close.columns), "eps_ttm", check=check_lookahead)
    eps = eps.reindex(index=dates, columns=close.columns)
    price = close.reindex(index=dates)

    signal = eps / price.where(price > 0)
    return signal.replace([np.inf, -np.inf], np.nan)


def composite_value(
    store: PITStore, close: pd.DataFrame, dates=None, check_lookahead: bool = True
) -> pd.DataFrame:
    """Blend of B/P and E/P ranks - the standard multi-metric value composite.

    Single-metric value is fragile: B/P systematically penalises asset-light
    businesses whose value sits in intangibles, while E/P is noisy for cyclicals
    at the trough of an earnings cycle.  Averaging their cross-sectional ranks is
    the cheap, well-established fix.
    """
    from factors.ranking import combine_ranks, cross_sectional_rank

    bp = book_to_price(store, close, dates=dates, check_lookahead=check_lookahead)
    ep = earnings_to_price(store, close, dates=dates, check_lookahead=check_lookahead)

    ranks = {
        "book_to_price": cross_sectional_rank(bp),
        "earnings_to_price": cross_sectional_rank(ep),
    }
    return combine_ranks(ranks, {"book_to_price": 0.5, "earnings_to_price": 0.5}, min_factors=1)


def backfilled_mask(store: PITStore, close: pd.DataFrame, dates=None) -> pd.DataFrame:
    """Which (date, ticker) value scores rest on a cold-start carry-back.

    Surfaced so the report can quantify the contaminated share of the value
    sample instead of the reader having to take our word for it.
    """
    dates = close.index if dates is None else pd.DatetimeIndex(dates)
    mask = _pit_wide(store, dates, list(close.columns), "is_backfilled", check=False)
    return mask.reindex(index=dates, columns=close.columns).fillna(0.0).astype(bool)
