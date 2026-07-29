"""Factor construction layer.

``build_all_factors`` is the single entry point the backtest and the API both
call, so there is exactly one definition of "the momentum factor" in the system.
"""

from __future__ import annotations

import logging

import pandas as pd

from config import FactorConfig
from factors.low_vol import low_volatility, realised_volatility, rolling_beta
from factors.momentum import momentum
from factors.ranking import cross_sectional_rank, neutralise, winsorize
from factors.value import composite_value
from ingestion.pit_store import PITStore

logger = logging.getLogger(__name__)

FACTOR_NAMES = ("momentum", "value", "low_vol")


def build_all_factors(
    close: pd.DataFrame,
    store: PITStore | None,
    cfg: FactorConfig,
    dates: pd.DatetimeIndex | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute every raw factor panel on the given decision dates.

    Returns raw (un-ranked) panels; ranking is a separate step so that the
    permutation test can shuffle ranks without recomputing signals.
    """
    dates = close.index if dates is None else pd.DatetimeIndex(dates)

    factors: dict[str, pd.DataFrame] = {
        "momentum": momentum(
            close, lookback=cfg.momentum_lookback, skip=cfg.momentum_skip
        ).reindex(dates),
        "low_vol": low_volatility(close, window=cfg.vol_lookback).reindex(dates),
    }

    if store is not None:
        factors["value"] = composite_value(store, close, dates=dates)
    else:
        logger.warning("no fundamentals store supplied; value factor omitted")

    for name, panel in factors.items():
        coverage = panel.notna().sum(axis=1)
        logger.info(
            "factor %-9s median names/date=%d first usable=%s",
            name,
            int(coverage.median()),
            coverage[coverage > 0].index.min().date() if (coverage > 0).any() else "never",
        )
    return factors


def rank_factors(
    factors: dict[str, pd.DataFrame],
    cfg: FactorConfig,
    min_names: int = 15,
    sectors: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Winsorise, optionally sector-demean, then cross-sectionally rank.

    Order matters: neutralisation operates on the raw values, so it must happen
    after winsorisation (which protects the sector means from a single outlier)
    and before ranking (ranks are already scale-free, so demeaning them would
    achieve nothing).
    """
    if cfg.sector_neutral and sectors is None:
        logger.warning("sector_neutral requested but no sector map supplied; skipping")

    ranked: dict[str, pd.DataFrame] = {}
    for name, panel in factors.items():
        prepared = winsorize(panel, cfg.winsorize_pct)
        if cfg.sector_neutral and sectors is not None:
            prepared = neutralise(prepared, sectors)
        ranked[name] = cross_sectional_rank(prepared, min_names=min_names)
    return ranked


__all__ = [
    "FACTOR_NAMES",
    "build_all_factors",
    "rank_factors",
    "momentum",
    "low_volatility",
    "realised_volatility",
    "rolling_beta",
    "composite_value",
    "cross_sectional_rank",
    "neutralise",
    "winsorize",
]
