"""Data ingestion and the point-in-time store.

``pit_store`` is the correctness core of the project: it is what stops a signal
from being computed on data that was not public at the time. Everything else in
this package feeds it.
"""

from ingestion.fundamentals_loader import (
    backfill_fraction,
    build_pit_fundamentals,
    fetch_fundamentals,
)
from ingestion.pit_store import LookaheadError, PITStore, assert_no_lookahead
from ingestion.price_loader import PriceData, adjusted_panels, daily_returns, load_prices
from ingestion.universe import AUXILIARY, UNIVERSE, get_universe

__all__ = [
    "AUXILIARY",
    "UNIVERSE",
    "LookaheadError",
    "PITStore",
    "PriceData",
    "adjusted_panels",
    "assert_no_lookahead",
    "backfill_fraction",
    "build_pit_fundamentals",
    "daily_returns",
    "fetch_fundamentals",
    "get_universe",
    "load_prices",
]
