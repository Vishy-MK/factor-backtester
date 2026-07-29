"""Transaction cost and slippage model.

CONVENTIONS (stated explicitly because they are the usual source of confusion)
-----------------------------------------------------------------------------
``traded_notional``  = sum of |w_new - w_old| across names, in units of NAV.
                       Buying 10% and selling 10% is 0.20 of traded notional.
``one_way_turnover`` = traded_notional / 2, the figure normally quoted as
                       "the strategy turns over 40% a month".

Costs are charged on ``traded_notional``, because every dollar that changes
hands pays commission and crosses a spread regardless of direction.  Quoting
turnover one-way and charging costs two-way is the standard convention, and
mixing the two up halves or doubles your cost estimate.

The model has three layers:

1.  Commission - a flat per-notional fee.
2.  Half-spread - what you pay to cross the bid/ask.  A market order to buy
    executes at the ask, so on average you give up half the quoted spread.
3.  Market impact - your own order moving the price against you.  Modelled with
    the square-root law, impact_bps = k * sqrt(participation), which is the
    standard empirical form: impact grows with order size but sub-linearly.
    Participation is your order as a fraction of average daily volume, so this
    term is what makes the strategy's capacity finite - the same signal that
    looks fine at $50m may be uninvestable at $5bn, and layers 1 and 2 alone
    would never tell you that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import FrictionConfig


@dataclass
class TradeCost:
    """Decomposed cost of a single rebalance, all figures in units of NAV."""

    traded_notional: float
    commission: float
    spread: float
    impact: float

    @property
    def total(self) -> float:
        return self.commission + self.spread + self.impact

    @property
    def one_way_turnover(self) -> float:
        return self.traded_notional / 2.0

    @property
    def total_bps(self) -> float:
        """Realised all-in cost per unit of notional traded, in basis points."""
        if self.traded_notional <= 0:
            return 0.0
        return self.total / self.traded_notional * 1e4


def compute_trade_cost(
    target_weights: np.ndarray,
    current_weights: np.ndarray,
    adv: np.ndarray | None,
    cfg: FrictionConfig,
) -> TradeCost:
    """Cost of moving from ``current_weights`` to ``target_weights``.

    Parameters
    ----------
    target_weights, current_weights:
        Aligned weight vectors in units of NAV.  NaNs are treated as zero
        holdings, which is the correct reading of "we hold none of this".
    adv:
        Average daily dollar volume per name, aligned to the weight vectors.
        ``None`` (or non-finite entries) disables the impact term for those
        names rather than guessing a volume.
    """
    target = np.nan_to_num(np.asarray(target_weights, dtype="float64"))
    current = np.nan_to_num(np.asarray(current_weights, dtype="float64"))
    delta = np.abs(target - current)
    traded = float(delta.sum())

    if traded <= 0:
        return TradeCost(0.0, 0.0, 0.0, 0.0)

    commission = traded * cfg.commission_bps / 1e4
    spread = traded * cfg.spread_bps / 1e4

    impact = 0.0
    if cfg.use_impact and adv is not None:
        adv_arr = np.asarray(adv, dtype="float64")
        usable = np.isfinite(adv_arr) & (adv_arr > 0) & (delta > 0)
        if usable.any():
            participation = (delta[usable] * cfg.aum) / adv_arr[usable]
            impact_bps = cfg.impact_coefficient * np.sqrt(participation)
            impact = float((delta[usable] * impact_bps / 1e4).sum())

    return TradeCost(traded_notional=traded, commission=commission, spread=spread, impact=impact)


def average_daily_volume(dollar_volume: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Trailing average daily dollar volume - the denominator of participation.

    Backward-looking by construction: at a decision made on the close of ``t`` we
    know volume through ``t`` and nothing after it.
    """
    # min_periods must never exceed the window, which it would for short windows
    # under a bare `max(window // 4, 5)`.
    min_periods = min(window, max(window // 4, 5))
    return dollar_volume.rolling(window, min_periods=min_periods).mean()


def liquidity_mask(
    dollar_volume: pd.DataFrame, min_dollar_volume: float, window: int = 60
) -> pd.DataFrame:
    """Boolean panel: is this name liquid enough to hold on this date?

    Applied at portfolio construction, using only trailing volume.  Without a
    screen like this a backtest happily allocates 5% of NAV to a name that trades
    $200k a day, books the paper return, and never confronts the fact that the
    position could not be built or exited.
    """
    adv = average_daily_volume(dollar_volume, window=window)
    return (adv >= min_dollar_volume).fillna(False)


def cost_summary(costs: pd.DataFrame) -> dict[str, float]:
    """Aggregate a per-rebalance cost log into the numbers worth quoting."""
    if costs.empty:
        return {}
    rebalances_per_year = 252 / max(costs["holding_days"].mean(), 1)
    return {
        "n_rebalances": float(len(costs)),
        "avg_one_way_turnover": float(costs["one_way_turnover"].mean()),
        "annualised_turnover": float(costs["one_way_turnover"].mean() * rebalances_per_year),
        "avg_cost_bps_of_traded": float(
            costs["total"].sum() / max(costs["traded_notional"].sum(), 1e-12) * 1e4
        ),
        "total_cost_drag": float(costs["total"].sum()),
        "annualised_cost_drag": float(costs["total"].mean() * rebalances_per_year),
        "commission_share": float(costs["commission"].sum() / max(costs["total"].sum(), 1e-12)),
        "spread_share": float(costs["spread"].sum() / max(costs["total"].sum(), 1e-12)),
        "impact_share": float(costs["impact"].sum() / max(costs["total"].sum(), 1e-12)),
    }
