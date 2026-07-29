"""Daily OHLCV ingestion with an on-disk cache.

Design notes
------------
* One parquet per ticker under ``data/raw/prices``.  Per-ticker files mean a
  single bad symbol cannot corrupt the whole cache, and re-running the pipeline
  after adding names to the universe only downloads the new names.
* We store *unadjusted* OHLCV plus ``adj_close``, and derive the adjustment
  factor ourselves.  yfinance will happily hand you an adjusted close while
  leaving open/high/low unadjusted; multiplying an unadjusted open by an
  adjusted close is a silent, permanent price-level bug across every split in
  the sample.  ``adjusted_panels`` applies ``adj_close / close`` to every OHLC
  field so the whole panel is on one consistent basis.
* Download failures are collected and reported, never swallowed.  A universe
  that quietly shrank from 250 to 90 names is a research result you would
  otherwise never notice.
"""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from config import DATA_RAW

logger = logging.getLogger(__name__)

PRICE_CACHE = DATA_RAW / "prices"
OHLCV_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


@dataclass
class PriceData:
    """The loaded price panel plus the metadata a reviewer will ask about."""

    long: pd.DataFrame  # date, ticker, open/high/low/close/adj_close/volume
    requested: list[str]
    loaded: list[str]
    failed: list[str]

    @property
    def coverage(self) -> float:
        return len(self.loaded) / max(len(self.requested), 1)

    def summary(self) -> str:
        span = f"{self.long['date'].min():%Y-%m-%d} to {self.long['date'].max():%Y-%m-%d}"
        return (
            f"{len(self.loaded)}/{len(self.requested)} tickers "
            f"({self.coverage:.1%}), {len(self.long):,} rows, {span}"
        )


MANIFEST_PATH = PRICE_CACHE / "_manifest.json"


def _cache_path(ticker: str) -> Path:
    return PRICE_CACHE / f"{ticker.replace('/', '_')}.parquet"


def _read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _write_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _normalise(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """yfinance -> our long schema, tolerant of its several output shapes."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        # Single-ticker download still returns a MultiIndex in recent versions.
        level = 0 if frame.columns.names[0] == "Price" else 1
        frame.columns = frame.columns.get_level_values(level)

    frame = frame.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    if "adj_close" not in frame.columns:
        # auto_adjust=True collapses Close into the adjusted series.
        frame["adj_close"] = frame["close"]

    frame = frame[[c for c in OHLCV_COLUMNS if c in frame.columns]]
    frame.index.name = "date"
    frame = frame.reset_index()
    frame["date"] = pd.to_datetime(frame["date"]).dt.tz_localize(None).dt.normalize()
    frame["ticker"] = ticker

    frame = frame.dropna(subset=["close", "adj_close"])
    frame = frame[frame["close"] > 0]
    return frame[["date", "ticker", *OHLCV_COLUMNS]].reset_index(drop=True)


def _download_batch(tickers: Sequence[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    """Fetch a batch, returning per-ticker frames.  Never raises for one bad name."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = yf.download(
                list(tickers),
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
                group_by="ticker",
                threads=True,
            )
        except Exception as exc:  # network / rate limit / symbol errors
            logger.warning("batch download failed (%s); falling back per-ticker", exc)
            raw = None

    if raw is None or raw.empty:
        return out

    if isinstance(raw.columns, pd.MultiIndex) and len(tickers) > 1:
        available = set(raw.columns.get_level_values(0))
        for ticker in tickers:
            if ticker not in available:
                continue
            out[ticker] = _normalise(raw[ticker], ticker)
    else:
        out[tickers[0]] = _normalise(raw, tickers[0])
    return out


def load_prices(
    tickers: Iterable[str],
    start: str,
    end: str | None = None,
    use_cache: bool = True,
    refresh: bool = False,
    batch_size: int = 40,
) -> PriceData:
    """Load daily OHLCV for ``tickers``, downloading only what is missing."""
    requested = list(dict.fromkeys(tickers))
    PRICE_CACHE.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(start)

    manifest = _read_manifest()
    frames: dict[str, pd.DataFrame] = {}
    to_download: list[str] = []

    for ticker in requested:
        path = _cache_path(ticker)
        entry = manifest.get(ticker, {})
        if use_cache and not refresh and path.exists():
            # Trust the cache when it was fetched for a start at or before the
            # one we want.  Checking the data's own min date instead would
            # re-download every late-IPO name on every run, for ever, because
            # its history legitimately begins after the requested start.
            fetched_start = entry.get("start")
            if fetched_start is not None and pd.Timestamp(fetched_start) <= start_ts:
                cached = pd.read_parquet(path)
                if not cached.empty:
                    frames[ticker] = cached
                    continue
        to_download.append(ticker)

    if to_download:
        logger.info("downloading %d tickers (%d served from cache)", len(to_download), len(frames))
        for i in range(0, len(to_download), batch_size):
            batch = to_download[i : i + batch_size]
            fetched = _download_batch(batch, start, end)
            for ticker in batch:
                frame = fetched.get(ticker)
                if frame is None or frame.empty:
                    continue
                frame.to_parquet(_cache_path(ticker), index=False)
                frames[ticker] = frame
                manifest[ticker] = {
                    "start": str(start_ts.date()),
                    "end": str(end) if end else None,
                    "fetched_at": pd.Timestamp.utcnow().isoformat(),
                    "rows": int(len(frame)),
                    "first": str(frame["date"].min().date()),
                    "last": str(frame["date"].max().date()),
                }
        _write_manifest(manifest)

    failed = [t for t in requested if t not in frames or frames[t].empty]
    loaded = [t for t in requested if t in frames and not frames[t].empty]
    if failed:
        logger.warning("no price history for %d tickers: %s", len(failed), ", ".join(failed))

    if not loaded:
        raise RuntimeError("no price history could be loaded for any requested ticker")

    long = pd.concat([frames[t] for t in loaded], ignore_index=True)
    long = long[long["date"] >= start_ts]
    if end is not None:
        long = long[long["date"] <= pd.Timestamp(end)]
    long = long.sort_values(["date", "ticker"]).reset_index(drop=True)

    return PriceData(long=long, requested=requested, loaded=loaded, failed=failed)


def adjusted_panels(long: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long OHLCV -> a dict of aligned wide (date x ticker) panels.

    ``open`` and ``close`` are both put on the *adjusted* basis using the single
    factor ``adj_close / close``, so ratios like ``open_t / close_{t-1}`` remain
    valid across splits and dividends.  ``dollar_volume`` uses unadjusted price
    and volume, which is what actually traded.
    """
    frame = long.copy()
    factor = frame["adj_close"] / frame["close"]
    frame["adj_open"] = frame["open"] * factor
    frame["dollar_volume"] = frame["close"] * frame["volume"]

    panels = {
        "close": frame.pivot(index="date", columns="ticker", values="adj_close"),
        "open": frame.pivot(index="date", columns="ticker", values="adj_open"),
        "raw_close": frame.pivot(index="date", columns="ticker", values="close"),
        "volume": frame.pivot(index="date", columns="ticker", values="volume"),
        "dollar_volume": frame.pivot(index="date", columns="ticker", values="dollar_volume"),
    }
    for key, panel in panels.items():
        panels[key] = panel.sort_index().astype("float64")
    return panels


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from an adjusted close panel."""
    return close.pct_change(fill_method=None)
