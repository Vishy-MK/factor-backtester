"""FastAPI wrapper: strategy configuration in, backtest results out.

Turns the research code into something callable rather than notebook-only.

    uvicorn api.main:app --reload
    open http://127.0.0.1:8000/docs

DESIGN NOTES
------------
* Market data is loaded once at startup and cached in module state.  A cold load
  is ~15 seconds of parquet reads and panel construction; doing it per request
  would dominate the response time and make the service useless for the sweeps
  it exists to serve.
* The permutation test is opt-in and capped.  A 500-draw null takes minutes,
  which is fine in a research script and unacceptable inside an HTTP request;
  the endpoint therefore defaults to a small number and documents the trade-off
  rather than silently running something slow.
* The request body mirrors :class:`~config.BacktestConfig` exactly, so a
  configuration that reproduces an API result also reproduces a CLI result.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from backtest.engine import run_backtest  # noqa: E402
from backtest.frictions import cost_summary, liquidity_mask  # noqa: E402
from backtest.portfolio import build_weights, eligibility_mask, rebalance_dates  # noqa: E402
from config import BacktestConfig  # noqa: E402
from factors import build_all_factors, rank_factors  # noqa: E402
from factors.ranking import combine_ranks  # noqa: E402
from pipeline import MarketData, load_market_data, make_backtest_fn  # noqa: E402
from reporting.metrics import annual_table, summarise  # noqa: E402
from stats.attribution import decompose_return  # noqa: E402
from stats.bootstrap import sharpe_confidence_interval  # noqa: E402
from stats.permutation import permutation_test  # noqa: E402

logger = logging.getLogger("api")

_state: dict[str, Any] = {"data": None, "loaded_at": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    logger.info("loading market data ...")
    started = time.time()
    try:
        _state["data"] = load_market_data(BacktestConfig())
        _state["loaded_at"] = time.time()
        logger.info("market data ready in %.1fs", time.time() - started)
    except Exception as exc:
        # Start anyway so /health can report the problem instead of the process
        # dying silently behind a supervisor that just restarts it.
        logger.error("market data failed to load: %s", exc)
        _state["error"] = str(exc)
    yield
    _state.clear()


app = FastAPI(
    title="Factor Backtester",
    version="0.1.0",
    description=(
        "Systematic factor research engine with point-in-time discipline, "
        "friction-aware simulation and permutation-based significance testing."
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class StrategyRequest(BaseModel):
    """A complete, reproducible strategy specification."""

    factors: dict[str, float] = Field(
        default={"momentum": 1 / 3, "value": 1 / 3, "low_vol": 1 / 3},
        description="Factor name -> blend weight. Weights are renormalised per name "
        "over the factors actually available, so a missing value score does not "
        "penalise the name.",
    )
    rebalance_freq: Literal["ME", "QE", "2ME", "W-FRI"] = "ME"
    top_quantile: float = Field(0.90, ge=0.5, lt=1.0)
    weighting: Literal["equal", "inverse_vol"] = "equal"
    max_weight: float = Field(0.05, gt=0.0, le=1.0)
    min_names: int = Field(15, ge=2, le=200)

    commission_bps: float = Field(1.0, ge=0.0, le=100.0)
    spread_bps: float = Field(4.0, ge=0.0, le=200.0)
    use_impact: bool = True
    aum: float = Field(50_000_000.0, gt=0.0, description="Drives the market-impact term")

    min_dollar_volume: float = Field(5e6, ge=0.0)
    start: str | None = Field(None, description="ISO date; defaults to the full sample")

    run_bootstrap: bool = True
    n_bootstrap: int = Field(2000, ge=100, le=20000)
    run_permutation: bool = False
    n_permutations: int = Field(
        50,
        ge=10,
        le=500,
        description="Each draw re-runs the full backtest. 500 draws takes minutes; "
        "the p-value floor is 1/(n+1), so a small n cannot resolve a small p.",
    )
    seed: int = 20240101


class SleeveResponse(BaseModel):
    metrics: dict
    costs: dict
    bootstrap: dict | None = None
    permutation: dict | None = None
    attribution: dict | None = None


class BacktestResponse(BaseModel):
    config: dict
    universe: dict
    sleeve: SleeveResponse
    annual: list[dict]
    equity_curve: dict[str, list] | None = None
    elapsed_seconds: float


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _require_data() -> MarketData:
    data = _state.get("data")
    if data is None:
        raise HTTPException(
            status_code=503,
            detail=f"market data unavailable: {_state.get('error', 'still loading')}",
        )
    return data


def _config_from(request: StrategyRequest) -> BacktestConfig:
    cfg = BacktestConfig()
    if request.start:
        cfg.data.start = request.start
    cfg.data.min_dollar_volume = request.min_dollar_volume
    cfg.factors.blend_weights = dict(request.factors)
    cfg.portfolio.rebalance_freq = request.rebalance_freq
    cfg.portfolio.top_quantile = request.top_quantile
    cfg.portfolio.weighting = request.weighting
    cfg.portfolio.max_weight = request.max_weight
    cfg.portfolio.min_names = request.min_names
    cfg.frictions.commission_bps = request.commission_bps
    cfg.frictions.spread_bps = request.spread_bps
    cfg.frictions.use_impact = request.use_impact
    cfg.frictions.aum = request.aum
    cfg.stats.n_bootstrap = request.n_bootstrap
    cfg.stats.n_permutations = request.n_permutations
    cfg.stats.seed = request.seed
    return cfg


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    data = _state.get("data")
    return {
        "status": "ok" if data is not None else "degraded",
        "data_loaded": data is not None,
        "error": _state.get("error"),
        "universe_size": len(data.close.columns) if data is not None else 0,
        "sample": (
            {"start": str(data.close.index[0].date()), "end": str(data.close.index[-1].date())}
            if data is not None
            else None
        ),
    }


@app.get("/factors")
def available_factors() -> dict:
    """Which factors this deployment can actually build, and what they mean."""
    data = _require_data()
    return {
        "momentum": {
            "description": "12-1 month total return, skipping the most recent month "
            "to avoid short-term reversal contamination.",
            "source": "prices only",
            "available": True,
        },
        "low_vol": {
            "description": "Negative trailing 60-day realised volatility. Higher score "
            "means lower risk, per the low-volatility anomaly.",
            "source": "prices only",
            "available": True,
        },
        "value": {
            "description": "Composite of book-to-price and trailing earnings-to-price, "
            "joined point-in-time on publication date.",
            "source": "fundamentals (simplified, see README caveats)",
            "available": data.store is not None,
        },
    }


@app.post("/backtest", response_model=BacktestResponse)
def backtest(
    request: StrategyRequest,
    include_curve: bool = Query(False, description="Return the daily net equity curve"),
) -> BacktestResponse:
    """Run one strategy configuration and return its results."""
    started = time.time()
    data = _require_data()
    cfg = _config_from(request)

    close = data.close
    if request.start:
        import pandas as pd

        mask = close.index >= pd.Timestamp(request.start)
        if mask.sum() < 300:
            raise HTTPException(400, "start date leaves too little history to form signals")

    raw_factors = build_all_factors(close, data.store, cfg.factors, dates=close.index)
    unknown = set(request.factors) - set(raw_factors)
    if unknown:
        raise HTTPException(
            400, f"unknown or unavailable factors: {sorted(unknown)}. See GET /factors."
        )

    ranks = rank_factors(
        raw_factors, cfg.factors, min_names=cfg.portfolio.min_names, sectors=data.sectors
    )
    selected = {name: ranks[name] for name in request.factors}
    if len(selected) == 1:
        composite = next(iter(selected.values()))
    else:
        composite = combine_ranks(selected, request.factors, min_factors=1)

    decisions = rebalance_dates(close.index, cfg.portfolio.rebalance_freq)
    if request.start:
        import pandas as pd

        decisions = decisions[decisions >= pd.Timestamp(request.start)]

    liquidity = liquidity_mask(
        data.dollar_volume, cfg.data.min_dollar_volume, cfg.data.liquidity_lookback
    )
    eligible = eligibility_mask(close, liquidity, composite)
    volatility = -raw_factors["low_vol"]

    weights = build_weights(
        composite.reindex(decisions),
        eligible.reindex(decisions),
        cfg.portfolio,
        volatility=volatility.reindex(decisions),
    )
    weights = weights[weights.sum(axis=1) > 0]
    if weights.empty:
        raise HTTPException(400, "configuration produced no investable dates")

    result = run_backtest(
        weights,
        close,
        data.open,
        cfg.frictions,
        dollar_volume=data.dollar_volume,
        adv_window=cfg.data.liquidity_lookback,
    )

    index = result.net_returns.index
    benchmark = (
        data.market_close.pct_change(fill_method=None).reindex(index).fillna(0.0)
    )
    rf = data.risk_free.reindex(index).fillna(0.0)

    sleeve = SleeveResponse(
        metrics=summarise(result.net_returns, benchmark=benchmark, risk_free=rf),
        costs=cost_summary(result.cost_log),
    )

    if request.run_bootstrap:
        boot = sharpe_confidence_interval(
            result.net_returns - rf,
            block_size=cfg.stats.block_size,
            n_resamples=request.n_bootstrap,
            confidence=cfg.stats.confidence,
            seed=request.seed,
        )
        sleeve.bootstrap = boot.summary()

    try:
        sleeve.attribution = decompose_return(result.net_returns, benchmark, risk_free=rf)
    except Exception as exc:
        logger.warning("attribution failed: %s", exc)

    if request.run_permutation:
        backtest_fn = make_backtest_fn(data, cfg, eligible, decisions, volatility)
        perm = permutation_test(
            composite.reindex(decisions),
            backtest_fn=backtest_fn,
            observed=result.sharpe(net=True, rf=data.risk_free),
            n_permutations=request.n_permutations,
            seed=request.seed,
            log_every=0,
        )
        sleeve.permutation = perm.summary()

    curve = None
    if include_curve:
        nav = result.nav
        curve = {
            "dates": [str(d.date()) for d in nav.index],
            "nav": [round(float(v), 6) for v in nav.to_numpy()],
        }

    table = annual_table(result.net_returns, benchmark=benchmark).reset_index()
    return BacktestResponse(
        config=cfg.to_dict(),
        universe={
            "n_names": len(close.columns),
            "start": str(index[0].date()),
            "end": str(index[-1].date()),
            "n_rebalances": len(result.cost_log),
        },
        sleeve=sleeve,
        annual=table.to_dict(orient="records"),
        equity_curve=curve,
        elapsed_seconds=round(time.time() - started, 3),
    )


@app.post("/compare")
def compare(requests: list[StrategyRequest]) -> dict:
    """Run several configurations and return a comparison table.

    Exists because the interesting question is almost never "what is this
    strategy's Sharpe" but "how does it move when I change one assumption" -
    doubling the spread, halving the rebalance frequency, capping weights harder.
    """
    if len(requests) > 8:
        raise HTTPException(400, "at most 8 configurations per comparison")

    rows = []
    for i, request in enumerate(requests):
        response = backtest(request, include_curve=False)
        rows.append(
            {
                "index": i,
                "factors": request.factors,
                "rebalance_freq": request.rebalance_freq,
                "weighting": request.weighting,
                "spread_bps": request.spread_bps,
                "sharpe": response.sleeve.metrics["sharpe"],
                "annualised_return": response.sleeve.metrics["annualised_return"],
                "max_drawdown": response.sleeve.metrics["max_drawdown"],
                "annualised_turnover": response.sleeve.costs.get("annualised_turnover"),
                "cost_drag": response.sleeve.costs.get("annualised_cost_drag"),
            }
        )
    return {"results": rows}
