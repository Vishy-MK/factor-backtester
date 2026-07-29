"""Central configuration for the factor backtesting engine.

Every knob that changes a research result lives here so that a run is fully
described by a single serialisable object.  The FastAPI wrapper in ``api/``
accepts exactly this schema, which is why it is a plain dataclass rather than
a pile of module-level constants.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class DataConfig:
    """Where the data comes from and what slice of it we use."""

    start: str = "2010-01-01"
    end: str | None = None  # None -> today
    universe_size: int = 250
    market_proxy: str = "SPY"
    risk_free_proxy: str = "BIL"  # 1-3m T-bill ETF; used for excess returns

    # Liquidity screen applied at each rebalance using *trailing* data only.
    min_dollar_volume: float = 5e6
    liquidity_lookback: int = 60

    # Fundamentals are a simplified source (see README).  ``value_prehistory``
    # controls what happens before the first genuinely-known filing:
    #   "nan"               -> no value score (research-clean, shorter sample)
    #   "backfill_earliest" -> carry the *earliest observed* filing backwards
    value_prehistory: str = "backfill_earliest"
    annual_reporting_lag_days: int = 90
    quarterly_reporting_lag_days: int = 45


@dataclass
class FactorConfig:
    momentum_lookback: int = 252  # 12 months of trading days
    momentum_skip: int = 21  # skip most recent month (12-1 convention)
    vol_lookback: int = 60  # trailing realised vol window
    beta_lookback: int = 252
    winsorize_pct: float = 0.01  # cross-sectional winsorisation before ranking

    # Demean each factor within GICS sector before ranking.  Off by default so
    # the headline result is the plain factor; turning it on answers "is this an
    # effect, or a sector tilt?" -- a low-volatility book, in particular, is
    # largely a bet on utilities and staples unless neutralised.
    sector_neutral: bool = False

    # Weights used for the blended multi-factor sleeve.  Keys must be factor
    # names produced by ``factors.build_all_factors``.
    blend_weights: dict[str, float] = field(
        default_factory=lambda: {"momentum": 1 / 3, "value": 1 / 3, "low_vol": 1 / 3}
    )


@dataclass
class PortfolioConfig:
    rebalance_freq: str = "ME"  # pandas offset alias: month end
    top_quantile: float = 0.90  # top decile
    min_names: int = 15
    max_weight: float = 0.05  # concentration cap per name
    weighting: str = "equal"  # "equal" | "inverse_vol"


@dataclass
class FrictionConfig:
    commission_bps: float = 1.0  # broker commission, per unit notional traded
    spread_bps: float = 4.0  # half-spread paid crossing, per unit traded
    impact_coefficient: float = 10.0  # bps at 100% of ADV, sqrt-law
    use_impact: bool = True
    aum: float = 50_000_000.0  # strategy notional, drives participation rate


@dataclass
class StatsConfig:
    block_size: int = 21  # ~1 month blocks, preserves autocorrelation
    n_bootstrap: int = 5_000
    n_permutations: int = 500
    confidence: float = 0.95
    seed: int = 20240101


@dataclass
class BacktestConfig:
    data: DataConfig = field(default_factory=DataConfig)
    factors: FactorConfig = field(default_factory=FactorConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    frictions: FrictionConfig = field(default_factory=FrictionConfig)
    stats: StatsConfig = field(default_factory=StatsConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BacktestConfig":
        return cls(
            data=DataConfig(**payload.get("data", {})),
            factors=FactorConfig(**payload.get("factors", {})),
            portfolio=PortfolioConfig(**payload.get("portfolio", {})),
            frictions=FrictionConfig(**payload.get("frictions", {})),
            stats=StatsConfig(**payload.get("stats", {})),
        )


TRADING_DAYS = 252
