"""Populate the raw data cache: prices for the universe, then fundamentals.

Split out from the pipeline so that the slow, network-bound step is idempotent
and can be re-run on its own after a partial failure.

    python scripts/fetch_data.py [--refresh]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import BacktestConfig  # noqa: E402
from ingestion.fundamentals_loader import build_pit_fundamentals, fetch_fundamentals  # noqa: E402
from ingestion.price_loader import load_prices  # noqa: E402
from ingestion.universe import AUXILIARY, get_universe  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="ignore the on-disk cache")
    parser.add_argument("--start", default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s"
    )
    log = logging.getLogger("fetch")

    cfg = BacktestConfig()
    start = args.start or cfg.data.start
    tickers = get_universe(cfg.data.universe_size) + AUXILIARY

    log.info("fetching prices for %d symbols from %s", len(tickers), start)
    prices = load_prices(tickers, start=start, end=cfg.data.end, refresh=args.refresh)
    log.info("prices: %s", prices.summary())
    if prices.failed:
        log.warning("failed symbols: %s", ", ".join(prices.failed))

    log.info("fetching fundamentals for %d symbols", len(prices.loaded))
    statements, profiles = fetch_fundamentals(
        [t for t in prices.loaded if t not in AUXILIARY], refresh=args.refresh
    )
    log.info("statements=%d profiles=%d", len(statements), len(profiles))

    store = build_pit_fundamentals(
        statements,
        profiles,
        start=start,
        annual_lag_days=cfg.data.annual_reporting_lag_days,
        quarterly_lag_days=cfg.data.quarterly_reporting_lag_days,
        prehistory=cfg.data.value_prehistory,
    )
    log.info("PIT store: %s", store)
    log.info("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
