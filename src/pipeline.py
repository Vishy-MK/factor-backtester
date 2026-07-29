"""The end-to-end research pipeline.

One function, :func:`run_research`, takes a :class:`~config.BacktestConfig` and
returns everything the report and the API need.  It exists so that the notebooks,
the CLI and the FastAPI service all execute *the same code path* - if the
notebook and the service can disagree about what "the momentum strategy" means,
one of them is lying.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from backtest.engine import BacktestResult, run_backtest
from backtest.frictions import cost_summary, liquidity_mask
from backtest.portfolio import build_weights, eligibility_mask, rebalance_dates
from config import BacktestConfig
from factors import build_all_factors, rank_factors
from factors.momentum import forward_return
from factors.ranking import combine_ranks, information_coefficient
from ingestion.fundamentals_loader import (
    backfill_fraction,
    build_pit_fundamentals,
    fetch_fundamentals,
)
from ingestion.price_loader import adjusted_panels, load_prices
from ingestion.pit_store import PITStore
from ingestion.universe import AUXILIARY, get_universe
from reporting.metrics import annual_table, subperiod_sharpe, summarise
from reporting.report import ReportData, SleeveResult
from stats.attribution import correlation_matrix, decompose_return, factor_regression, market_attribution
from stats.bootstrap import sharpe_confidence_interval
from stats.permutation import permutation_test

logger = logging.getLogger(__name__)


@dataclass
class MarketData:
    """The aligned panels every downstream step consumes."""

    close: pd.DataFrame
    open: pd.DataFrame
    dollar_volume: pd.DataFrame
    market_close: pd.Series
    risk_free: pd.Series
    store: PITStore | None
    notes: dict
    sectors: pd.Series | None = None  # ticker -> GICS sector, for neutralisation


def load_market_data(cfg: BacktestConfig, refresh: bool = False) -> MarketData:
    tickers = get_universe(cfg.data.universe_size) + AUXILIARY
    prices = load_prices(tickers, start=cfg.data.start, end=cfg.data.end, refresh=refresh)
    logger.info("prices: %s", prices.summary())

    panels = adjusted_panels(prices.long)
    all_close = panels["close"]

    tradable = [c for c in all_close.columns if c not in AUXILIARY]
    close = all_close[tradable]
    open_ = panels["open"].reindex(columns=tradable)
    dollar_volume = panels["dollar_volume"].reindex(columns=tradable)

    market_close = all_close[cfg.data.market_proxy]
    if cfg.data.risk_free_proxy in all_close.columns:
        # BIL total return is a usable daily cash proxy; its price return alone
        # would understate the risk-free rate, so we use the adjusted series.
        risk_free = all_close[cfg.data.risk_free_proxy].pct_change(fill_method=None).fillna(0.0)
    else:
        logger.warning("no risk-free proxy available; using zero")
        risk_free = pd.Series(0.0, index=close.index)

    store = None
    sectors = None
    try:
        statements, profiles = fetch_fundamentals(tradable, refresh=refresh)
        if "sector" in profiles.columns:
            sectors = profiles.set_index("ticker")["sector"].dropna()
        store = build_pit_fundamentals(
            statements,
            profiles,
            start=cfg.data.start,
            annual_lag_days=cfg.data.annual_reporting_lag_days,
            quarterly_lag_days=cfg.data.quarterly_reporting_lag_days,
            prehistory=cfg.data.value_prehistory,
        )
    except Exception as exc:
        logger.warning("fundamentals unavailable, value factor will be skipped: %s", exc)

    notes = {
        "n_tickers": len(tradable),
        "n_requested": len(prices.requested),
        "failed_tickers": prices.failed,
        "start": str(close.index[0].date()),
        "end": str(close.index[-1].date()),
    }
    return MarketData(
        close=close,
        open=open_,
        dollar_volume=dollar_volume,
        market_close=market_close,
        risk_free=risk_free,
        store=store,
        notes=notes,
        sectors=sectors,
    )


def _sharpe_of(result: BacktestResult, risk_free: pd.Series) -> float:
    return result.sharpe(net=True, rf=risk_free)


def make_backtest_fn(
    data: MarketData,
    cfg: BacktestConfig,
    eligible: pd.DataFrame,
    decision_dates: pd.DatetimeIndex,
    volatility: pd.DataFrame | None,
) -> Callable[[pd.DataFrame], float]:
    """Close over the pipeline so a rank panel maps straight to a net Sharpe.

    The permutation test calls this several hundred times with shuffled ranks.
    It deliberately runs the *entire* downstream chain - selection, capping,
    frictions, next-open execution - because a null that skips any of that is
    easier than reality, and an easy null produces a flattering p-value.
    """

    def backtest_fn(ranks: pd.DataFrame) -> float:
        weights = build_weights(
            ranks.reindex(decision_dates),
            eligible.reindex(decision_dates),
            cfg.portfolio,
            volatility=volatility.reindex(decision_dates) if volatility is not None else None,
        )
        weights = weights[weights.sum(axis=1) > 0]
        if weights.empty:
            return float("nan")
        result = run_backtest(
            weights,
            data.close,
            data.open,
            cfg.frictions,
            dollar_volume=data.dollar_volume,
            adv_window=cfg.data.liquidity_lookback,
        )
        return _sharpe_of(result, data.risk_free)

    return backtest_fn


def run_research(
    cfg: BacktestConfig,
    data: MarketData | None = None,
    run_permutation: bool = True,
    run_bootstrap: bool = True,
    refresh: bool = False,
) -> ReportData:
    """Execute the full study and return everything needed to render a report."""
    if data is None:
        data = load_market_data(cfg, refresh=refresh)

    close = data.close
    decision_dates = rebalance_dates(close.index, cfg.portfolio.rebalance_freq)
    logger.info("%d rebalance dates from %s", len(decision_dates), cfg.portfolio.rebalance_freq)

    raw_factors = build_all_factors(close, data.store, cfg.factors, dates=close.index)
    ranks = rank_factors(
        raw_factors, cfg.factors, min_names=cfg.portfolio.min_names, sectors=data.sectors
    )

    if len(ranks) > 1:
        weights_cfg = {k: v for k, v in cfg.factors.blend_weights.items() if k in ranks}
        ranks["multi_factor"] = combine_ranks(ranks, weights_cfg, min_factors=2)

    liquidity = liquidity_mask(
        data.dollar_volume, cfg.data.min_dollar_volume, cfg.data.liquidity_lookback
    )
    volatility = -raw_factors["low_vol"]  # low_vol is stored negated; undo for weighting

    sleeves: dict[str, SleeveResult] = {}
    net_returns: dict[str, pd.Series] = {}

    for name, rank_panel in ranks.items():
        eligible = eligibility_mask(close, liquidity, rank_panel)
        weights = build_weights(
            rank_panel.reindex(decision_dates),
            eligible.reindex(decision_dates),
            cfg.portfolio,
            volatility=volatility.reindex(decision_dates),
        )
        weights = weights[weights.sum(axis=1) > 0]
        if weights.empty:
            logger.warning("sleeve %s produced no investable dates; skipping", name)
            continue

        result = run_backtest(
            weights,
            close,
            data.open,
            cfg.frictions,
            dollar_volume=data.dollar_volume,
            adv_window=cfg.data.liquidity_lookback,
        )
        net_returns[name] = result.net_returns

        benchmark = data.market_close.pct_change(fill_method=None).reindex(
            result.net_returns.index
        ).fillna(0.0)
        rf = data.risk_free.reindex(result.net_returns.index).fillna(0.0)

        sleeve = SleeveResult(
            name=name,
            net_returns=result.net_returns,
            gross_returns=result.gross_returns,
            metrics=summarise(result.net_returns, benchmark=benchmark, risk_free=rf),
            cost_summary=cost_summary(result.cost_log),
            cost_log=result.cost_log,
        )

        if run_bootstrap:
            sleeve.bootstrap = sharpe_confidence_interval(
                result.net_returns - rf,
                block_size=cfg.stats.block_size,
                n_resamples=cfg.stats.n_bootstrap,
                confidence=cfg.stats.confidence,
                seed=cfg.stats.seed,
            )

        try:
            sleeve.attribution = market_attribution(result.net_returns, benchmark, risk_free=rf)
            sleeve.decomposition = decompose_return(result.net_returns, benchmark, risk_free=rf)
        except Exception as exc:
            logger.warning("attribution failed for %s: %s", name, exc)

        if run_permutation:
            logger.info("permutation test for %s (%d draws)", name, cfg.stats.n_permutations)
            backtest_fn = make_backtest_fn(data, cfg, eligible, decision_dates, volatility)
            sleeve.permutation = permutation_test(
                rank_panel.reindex(decision_dates),
                backtest_fn=backtest_fn,
                observed=_sharpe_of(result, data.risk_free),
                n_permutations=cfg.stats.n_permutations,
                seed=cfg.stats.seed,
            )
            logger.info(
                "%s: observed %.3f | null mean %.3f | p = %.4f",
                name,
                sleeve.permutation.observed,
                sleeve.permutation.null_mean,
                sleeve.permutation.p_value,
            )

        sleeves[name] = sleeve

    if not sleeves:
        raise RuntimeError("no sleeve produced an investable backtest")

    headline = "multi_factor" if "multi_factor" in sleeves else next(iter(sleeves))
    reference_index = sleeves[headline].net_returns.index
    benchmark = (
        data.market_close.pct_change(fill_method=None).reindex(reference_index).fillna(0.0)
    )
    rf = data.risk_free.reindex(reference_index).fillna(0.0)

    # Information coefficients: rank IC against the following month's return.
    monthly_forward = forward_return(close, horizon=21).reindex(decision_dates)
    ics = {
        name: information_coefficient(panel.reindex(decision_dates), monthly_forward)
        for name, panel in ranks.items()
    }

    correlations = (
        correlation_matrix(net_returns) if len(net_returns) > 1 else None
    )

    notes = dict(data.notes)
    failed = notes.get("failed_tickers") or []
    notes["failed_note"] = (
        f"{len(failed)} symbols in the declared universe no longer return data at all "
        f"({', '.join(failed[:8])}) because they were acquired or delisted — a live "
        f"demonstration of the very bias being described."
        if failed
        else ""
    )
    if data.store is not None:
        fraction = backfill_fraction(data.store, decision_dates, list(close.columns))
        notes["backfill_fraction"] = fraction
        notes["value_note"] = (
            f"Fundamentals come from a restated, non-point-in-time vendor snapshot covering "
            f"only recent years. Filing dates are modelled with a conservative reporting lag, "
            f"but {fraction:.0%} of value observations rest on a cold-start carry-back of the "
            f"earliest observed filing, which embeds hindsight. Momentum and low-volatility "
            f"are price-derived and unaffected."
        )
    else:
        notes["value_note"] = "No fundamentals available; the value sleeve was not run."

    return ReportData(
        sleeves=sleeves,
        headline=headline,
        benchmark=benchmark,
        benchmark_metrics=summarise(benchmark, risk_free=rf),
        config=cfg.to_dict(),
        data_notes=notes,
        annual_table=annual_table(sleeves[headline].net_returns, benchmark=benchmark),
        correlations=correlations,
        ics=ics,
        subperiods=subperiod_sharpe(sleeves[headline].net_returns, n_periods=3),
    )


def cross_sleeve_regression(report: ReportData) -> pd.DataFrame:
    """Does the blend add anything beyond its own single-factor sleeves?

    Regressing the multi-factor sleeve on the single-factor ones answers the
    question a portfolio committee actually asks: is this a new source of return,
    or a repackaging of things we already own?
    """
    if "multi_factor" not in report.sleeves:
        return pd.DataFrame()
    singles = {
        name: sleeve.net_returns
        for name, sleeve in report.sleeves.items()
        if name != "multi_factor"
    }
    if not singles:
        return pd.DataFrame()
    regression = factor_regression(
        report.sleeves["multi_factor"].net_returns, pd.DataFrame(singles)
    )
    rows = [
        {"term": "alpha (ann.)", "estimate": regression.alpha_annualised, "t": regression.alpha_tstat}
    ]
    for name in regression.betas.index:
        rows.append(
            {"term": f"beta {name}", "estimate": float(regression.betas[name]), "t": float(regression.tstats[name])}
        )
    rows.append({"term": "R^2", "estimate": regression.r_squared, "t": np.nan})
    return pd.DataFrame(rows).set_index("term")
