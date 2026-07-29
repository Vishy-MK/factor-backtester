"""Fundamentals ingestion -> point-in-time tagged book value and earnings.

SCOPE AND HONESTY
-----------------
This is the deliberately simplified corner of the project.  A real shop buys a
point-in-time fundamentals feed (Compustat PIT, Refinitiv) where every figure
carries the vintage it was first reported with, plus all subsequent restatements.
yfinance gives us roughly four annual and five quarterly statements of *latest
restated* figures, and nothing at all before that.

What we do about it, explicitly:

1.  Real statements are tagged with a genuine ``as_of_date`` (the fiscal period
    end) and a conservative ``known_date`` (period end + a filing lag: 90 days
    annual, 45 days quarterly).  Those rows are research-grade with respect to
    *timing*; they remain restated-value rows, which biases them mildly.
2.  For dates before a company's earliest available filing, the pipeline can
    carry the *earliest observed* figure backwards.  That is lookahead - we are
    using a number published in, say, 2021 to score 2012 - so every such row is
    flagged ``is_backfilled=True`` and the report prints exactly what fraction of
    the value sample is contaminated.  Setting ``DataConfig.value_prehistory =
    "nan"`` disables it and runs value only on clean data.
3.  Momentum and low-volatility are computed purely from prices and are
    unaffected by any of the above.  When the README says the value sleeve is
    the weakest leg of the study, this is why.
"""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import DATA_RAW
from ingestion.pit_store import PITStore

logger = logging.getLogger(__name__)

FUNDAMENTALS_CACHE = DATA_RAW / "fundamentals_statements.parquet"
PROFILE_CACHE = DATA_RAW / "fundamentals_profile.parquet"

# yfinance is inconsistent about statement row labels across tickers and
# versions, so we probe a list of aliases rather than assuming one spelling.
EQUITY_ALIASES = [
    "Stockholders Equity",
    "Total Stockholder Equity",
    "Common Stock Equity",
    "Total Equity Gross Minority Interest",
]
SHARES_ALIASES = ["Ordinary Shares Number", "Share Issued", "Common Stock Shares Outstanding"]
NET_INCOME_ALIASES = [
    "Net Income Common Stockholders",
    "Net Income",
    "Net Income From Continuing Operation Net Minority Interest",
    "Net Income Continuous Operations",
]


def _first_row(frame: pd.DataFrame | None, aliases: Iterable[str]) -> pd.Series | None:
    if frame is None or frame.empty:
        return None
    for alias in aliases:
        if alias in frame.index:
            row = frame.loc[alias]
            if isinstance(row, pd.DataFrame):  # duplicated label
                row = row.iloc[0]
            row = pd.to_numeric(row, errors="coerce").dropna()
            if not row.empty:
                return row
    return None


def _statements_for_ticker(ticker: str) -> pd.DataFrame:
    """Extract (period_end, freq, book_equity, shares, net_income) for one name."""
    import yfinance as yf

    records: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            handle = yf.Ticker(ticker)
            sources = [
                ("A", handle.balance_sheet, handle.income_stmt),
                ("Q", handle.quarterly_balance_sheet, handle.quarterly_income_stmt),
            ]
        except Exception as exc:
            logger.debug("statements unavailable for %s: %s", ticker, exc)
            return pd.DataFrame()

        for freq, balance, income in sources:
            try:
                equity = _first_row(balance, EQUITY_ALIASES)
                shares = _first_row(balance, SHARES_ALIASES)
                net_income = _first_row(income, NET_INCOME_ALIASES)
            except Exception:
                continue
            if equity is None:
                continue
            for period in equity.index:
                records.append(
                    dict(
                        ticker=ticker,
                        as_of_date=pd.Timestamp(period).tz_localize(None).normalize(),
                        freq=freq,
                        book_equity=float(equity[period]),
                        shares=float(shares[period]) if shares is not None and period in shares.index else np.nan,
                        net_income=float(net_income[period])
                        if net_income is not None and period in net_income.index
                        else np.nan,
                    )
                )
    return pd.DataFrame(records)


def _profile_for_ticker(ticker: str) -> dict:
    """Present-day descriptive snapshot: sector, shares outstanding, latest BVPS."""
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception as exc:
            logger.debug("profile unavailable for %s: %s", ticker, exc)
            return {"ticker": ticker}
    return {
        "ticker": ticker,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "book_value_per_share": info.get("bookValue"),
        "trailing_eps": info.get("trailingEps"),
        "market_cap": info.get("marketCap"),
    }


def fetch_fundamentals(
    tickers: Iterable[str], refresh: bool = False, max_workers: int = 8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (and cache) raw statements and descriptive profiles.

    A per-ticker thread pool rather than a vectorised call because yfinance
    exposes statements only one symbol at a time.  This runs once and is cached;
    it is not on the research hot path.
    """
    tickers = list(dict.fromkeys(tickers))
    FUNDAMENTALS_CACHE.parent.mkdir(parents=True, exist_ok=True)

    if not refresh and FUNDAMENTALS_CACHE.exists() and PROFILE_CACHE.exists():
        statements = pd.read_parquet(FUNDAMENTALS_CACHE)
        profiles = pd.read_parquet(PROFILE_CACHE)
        missing = sorted(set(tickers) - set(profiles["ticker"]))
        if not missing:
            return statements, profiles
        logger.info("fundamentals cache missing %d tickers; fetching those", len(missing))
        targets = missing
    else:
        statements = pd.DataFrame()
        profiles = pd.DataFrame()
        targets = tickers

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        new_statements = list(pool.map(_statements_for_ticker, targets))
        new_profiles = list(pool.map(_profile_for_ticker, targets))

    statements = pd.concat(
        [statements, *[s for s in new_statements if not s.empty]], ignore_index=True
    )
    profiles = pd.concat([profiles, pd.DataFrame(new_profiles)], ignore_index=True)

    if not statements.empty:
        statements = statements.drop_duplicates(subset=["ticker", "as_of_date", "freq"], keep="last")
        statements.to_parquet(FUNDAMENTALS_CACHE, index=False)
    profiles = profiles.drop_duplicates(subset=["ticker"], keep="last")
    profiles.to_parquet(PROFILE_CACHE, index=False)

    logger.info(
        "fundamentals: %d statement rows across %d tickers",
        len(statements),
        statements["ticker"].nunique() if not statements.empty else 0,
    )
    return statements, profiles


def _ttm_net_income(frame: pd.DataFrame) -> pd.Series:
    """Trailing-twelve-month earnings per statement row, without peeking forward.

    Annual rows are already TTM.  Quarterly rows are summed over a trailing
    4-quarter window; ``rolling`` is backward-looking by construction, which is
    exactly the property we need here.
    """
    ttm = pd.Series(np.nan, index=frame.index, dtype="float64")

    annual = frame["freq"] == "A"
    ttm.loc[annual] = frame.loc[annual, "net_income"]

    quarterly = frame["freq"] == "Q"
    if quarterly.any():
        rolled = (
            frame.loc[quarterly]
            .sort_values(["ticker", "as_of_date"])
            .groupby("ticker")["net_income"]
            .rolling(4, min_periods=4)
            .sum()
            .reset_index(level=0, drop=True)
        )
        ttm.loc[rolled.index] = rolled
    return ttm


def build_pit_fundamentals(
    statements: pd.DataFrame,
    profiles: pd.DataFrame,
    start: str,
    annual_lag_days: int = 90,
    quarterly_lag_days: int = 45,
    prehistory: str = "backfill_earliest",
) -> PITStore:
    """Turn raw statements into a point-in-time store of per-share fundamentals.

    Output value columns
    --------------------
    ``bvps``           book value per share at the period end
    ``eps_ttm``        trailing-twelve-month earnings per share
    ``is_backfilled``  True when the row is a cold-start carry-back (lookahead)
    """
    if statements.empty:
        raise ValueError("no fundamental statements available")

    frame = statements.copy()
    frame["as_of_date"] = pd.to_datetime(frame["as_of_date"])

    # Fall back to the descriptive share count when the balance sheet omits it.
    share_fallback = profiles.set_index("ticker")["shares_outstanding"].astype("float64")
    frame["shares"] = frame["shares"].fillna(frame["ticker"].map(share_fallback))
    frame = frame[(frame["shares"] > 0) & frame["book_equity"].notna()]

    frame = frame.reset_index(drop=True)
    frame["ttm_net_income"] = _ttm_net_income(frame)

    frame["bvps"] = frame["book_equity"] / frame["shares"]
    frame["eps_ttm"] = frame["ttm_net_income"] / frame["shares"]

    lag = np.where(frame["freq"].eq("A"), annual_lag_days, quarterly_lag_days)
    frame["known_date"] = frame["as_of_date"] + pd.to_timedelta(lag, unit="D")
    frame["is_backfilled"] = False

    pit = frame[["ticker", "as_of_date", "known_date", "bvps", "eps_ttm", "is_backfilled"]]
    pit = pit[pit["bvps"].notna() & np.isfinite(pit["bvps"]) & (pit["bvps"] != 0)]

    if prehistory == "backfill_earliest":
        pit = pd.concat([pit, _cold_start_rows(pit, start)], ignore_index=True)
    elif prehistory != "nan":
        raise ValueError(f"unknown value_prehistory mode: {prehistory!r}")

    store = PITStore(pit)
    n_backfilled = int(store.frame["is_backfilled"].sum())
    logger.info(
        "PIT fundamentals: %d rows (%d cold-start backfilled), %d tickers",
        len(store),
        n_backfilled,
        store.frame["ticker"].nunique(),
    )
    return store


def _cold_start_rows(pit: pd.DataFrame, start: str) -> pd.DataFrame:
    """Carry each ticker's earliest genuine filing back to the sample start.

    Flagged, quantified and reported rather than hidden.  Note we deliberately
    use the *earliest* observed filing rather than the latest: carrying today's
    book value back to 2012 would embed a decade of hindsight, whereas the
    earliest observation is at least the closest real figure to that era.
    """
    start_ts = pd.Timestamp(start)
    earliest = pit.sort_values("as_of_date").groupby("ticker", as_index=False).head(1).copy()
    earliest = earliest[earliest["known_date"] > start_ts]
    if earliest.empty:
        return pd.DataFrame(columns=pit.columns)

    backfill = earliest.copy()
    # One synthetic vintage, dated so it is knowable from the first bar onwards.
    backfill["as_of_date"] = start_ts - pd.Timedelta(days=1)
    backfill["known_date"] = start_ts - pd.Timedelta(days=1)
    backfill["is_backfilled"] = True
    return backfill


def backfill_fraction(store: PITStore, dates, tickers) -> float:
    """Share of (date, ticker) value observations that came from a carry-back."""
    panel = store.asof_panel(dates, tickers=tickers, value_columns=["bvps", "is_backfilled"])
    known = panel.dropna(subset=["bvps"])
    if known.empty:
        return 0.0
    return float(known["is_backfilled"].astype("boolean").fillna(False).mean())
