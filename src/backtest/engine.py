"""The simulation loop.

EXECUTION TIMING - the thing most naive backtests get wrong
-----------------------------------------------------------
A signal computed from the close of day ``t`` cannot be executed at the close of
day ``t``.  You would need the closing price to compute the signal and the same
closing price to trade on it.  Backtests that do this earn a large, entirely
fictitious return, and the bug is invisible because nothing errors.

This engine enforces:

    decide on the close of t  ->  trade at the OPEN of t+1

and it models the resulting overnight gap explicitly.  Day ``t+1`` is split in
two: from the close of ``t`` to the open of ``t+1`` the portfolio still holds
*yesterday's* book, and only from the open onwards does it hold the new one.
Skipping that split hands the strategy the overnight gap on names it had not yet
bought, which is a small but real free lunch.

WEIGHT DRIFT
------------
Between rebalances, positions are left alone and their weights drift with
relative performance.  Silently re-normalising to equal weight every day is an
implicit daily rebalance: it manufactures a free short-term-reversal profit and
understates turnover by an order of magnitude.  We track the drifted book and
compute turnover against it.

DELISTING WITHIN A HOLDING PERIOD
---------------------------------
If a name stops printing prices mid-period, its price is held flat from the last
observation for the remainder of the period, which is economically "liquidated at
the last available price, proceeds held as cash".  Crucially, eligibility is
assessed on *raw* (never forward-filled) prices, so a dead name cannot be
re-selected at the next rebalance.

PERFORMANCE
-----------
The loop runs once per rebalance (~200 iterations), not once per day.  Within a
holding period the whole (days x names) block is evaluated with one numpy
expression.  This matters because the permutation test re-runs the entire
backtest several hundred times.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.frictions import TradeCost, average_daily_volume, compute_trade_cost
from config import TRADING_DAYS, FrictionConfig

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Everything the reporting and statistics layers need, and nothing hidden."""

    net_returns: pd.Series
    gross_returns: pd.Series
    cost_log: pd.DataFrame
    weights: pd.DataFrame
    stats: dict = field(default_factory=dict)

    @property
    def nav(self) -> pd.Series:
        return (1.0 + self.net_returns).cumprod().rename("nav")

    @property
    def gross_nav(self) -> pd.Series:
        return (1.0 + self.gross_returns).cumprod().rename("gross_nav")

    def sharpe(self, net: bool = True, rf: pd.Series | None = None) -> float:
        returns = self.net_returns if net else self.gross_returns
        if rf is not None:
            returns = returns - rf.reindex(returns.index).fillna(0.0)
        if returns.std(ddof=1) == 0 or returns.empty:
            return float("nan")
        return float(returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def _period_bounds(
    trading_days: pd.DatetimeIndex, decision_dates: pd.DatetimeIndex
) -> list[tuple[int, int]]:
    """Map decision dates to (execution index, end-of-holding index) pairs.

    Execution is the first trading day strictly after the decision date; the
    holding period runs to the day before the next execution.  A decision date
    with no subsequent trading day (the final month of the sample) is dropped
    rather than executed at an imaginary price.
    """
    positions = trading_days.searchsorted(decision_dates, side="right")
    exec_indices = sorted({int(p) for p in positions if 0 < p < len(trading_days)})

    bounds: list[tuple[int, int]] = []
    for i, start in enumerate(exec_indices):
        end = exec_indices[i + 1] if i + 1 < len(exec_indices) else len(trading_days)
        if end > start:
            bounds.append((start, end))
    return bounds


def run_backtest(
    target_weights: pd.DataFrame,
    close: pd.DataFrame,
    open_: pd.DataFrame,
    frictions: FrictionConfig,
    dollar_volume: pd.DataFrame | None = None,
    adv_window: int = 60,
) -> BacktestResult:
    """Simulate the strategy day by day.

    Parameters
    ----------
    target_weights:
        Rows indexed by *decision* date (the close whose data produced the
        signal), columns aligned to ``close``.  Execution happens the next day.
    close, open_:
        Adjusted price panels on a common (date x ticker) grid.
    """
    close = close.sort_index()
    open_ = open_.reindex(index=close.index, columns=close.columns)
    target_weights = target_weights.reindex(columns=close.columns).fillna(0.0)

    trading_days = close.index
    bounds = _period_bounds(trading_days, pd.DatetimeIndex(target_weights.index))
    if not bounds:
        raise ValueError("no executable rebalance periods; check date alignment")

    close_values = close.to_numpy(dtype="float64")
    open_values = open_.to_numpy(dtype="float64")

    # Decision date for each execution index, so we can look up the right weights.
    decision_for_exec: dict[int, pd.Timestamp] = {}
    for decision in target_weights.index:
        pos = int(trading_days.searchsorted(decision, side="right"))
        if 0 < pos < len(trading_days):
            # Later decisions win if two map to the same execution day.
            decision_for_exec[pos] = decision

    adv_values = None
    if dollar_volume is not None and frictions.use_impact:
        adv = average_daily_volume(
            dollar_volume.reindex(index=close.index, columns=close.columns), window=adv_window
        )
        adv_values = adv.to_numpy(dtype="float64")

    n_names = close_values.shape[1]
    gross_daily = np.full(len(trading_days), np.nan)
    cost_daily = np.zeros(len(trading_days))

    current_weights = np.zeros(n_names)
    executed_weights: dict[pd.Timestamp, np.ndarray] = {}
    cost_records: list[dict] = []

    for exec_idx, end_idx in bounds:
        decision = decision_for_exec.get(exec_idx)
        if decision is None:
            continue
        target = target_weights.loc[decision].to_numpy(dtype="float64")

        prev_close = close_values[exec_idx - 1]
        exec_open = open_values[exec_idx]
        # A missing open is a data gap, not a trading halt; fall back to the last
        # close, i.e. assume no overnight move rather than inventing one.
        exec_open = np.where(np.isfinite(exec_open), exec_open, prev_close)

        # --- Segment 1: close(t) -> open(t+1), still holding yesterday's book.
        overnight = np.divide(
            exec_open,
            prev_close,
            out=np.ones(n_names),
            where=np.isfinite(prev_close) & (prev_close > 0) & np.isfinite(exec_open),
        )
        held = current_weights != 0
        pre_open_return = float((current_weights[held] * (overnight[held] - 1.0)).sum())

        # Weights as they stand at the open, after the overnight move.
        drifted = current_weights * overnight
        denom = 1.0 + pre_open_return
        weights_at_open = drifted / denom if denom > 0 else drifted

        # --- Trade. Names with no valid execution price keep their old weight:
        # you cannot trade what is not printing, and pretending you can is the
        # same class of error as trading at an unknowable price.
        tradable = np.isfinite(open_values[exec_idx]) & np.isfinite(prev_close)
        final_target = np.where(tradable, target, weights_at_open)
        total = final_target.sum()
        if total > 0:
            final_target = final_target / total

        adv_slice = adv_values[exec_idx] if adv_values is not None else None
        cost: TradeCost = compute_trade_cost(final_target, weights_at_open, adv_slice, frictions)

        # --- Segment 2: open(t+1) -> close of each day until the next execution.
        block = close.iloc[exec_idx:end_idx]
        # Forward-fill inside the period only: a name that stops printing is held
        # at its last price (liquidated to cash), and cannot leak across periods.
        block_filled = block.ffill()
        growth = block_filled.to_numpy(dtype="float64") / exec_open

        active = final_target != 0
        growth_active = growth[:, active]
        # A name with no price at all during the period contributes flat.
        growth_active = np.where(np.isfinite(growth_active), growth_active, 1.0)

        path = growth_active @ final_target[active] if active.any() else np.ones(end_idx - exec_idx)
        path = np.where(path > 0, path, 1e-12)

        # Day of execution combines the overnight segment with the intraday one.
        intraday = np.empty_like(path)
        intraday[0] = path[0] - 1.0
        intraday[1:] = path[1:] / path[:-1] - 1.0

        gross_daily[exec_idx] = (1.0 + pre_open_return) * (1.0 + intraday[0]) - 1.0
        gross_daily[exec_idx + 1 : end_idx] = intraday[1:]
        cost_daily[exec_idx] = cost.total

        # Carry the drifted book into the next period.
        end_growth = growth_active[-1]
        current_weights = np.zeros(n_names)
        current_weights[active] = final_target[active] * end_growth / path[-1]

        executed_weights[trading_days[exec_idx]] = final_target.copy()
        cost_records.append(
            dict(
                decision_date=decision,
                execution_date=trading_days[exec_idx],
                holding_days=end_idx - exec_idx,
                n_positions=int((final_target > 1e-8).sum()),
                traded_notional=cost.traded_notional,
                one_way_turnover=cost.one_way_turnover,
                commission=cost.commission,
                spread=cost.spread,
                impact=cost.impact,
                total=cost.total,
                realised_cost_bps=cost.total_bps,
            )
        )

    first, last = bounds[0][0], bounds[-1][1]
    index = trading_days[first:last]
    gross = pd.Series(gross_daily[first:last], index=index, name="gross_return").fillna(0.0)
    costs = pd.Series(cost_daily[first:last], index=index, name="cost")
    net = ((1.0 + gross) * (1.0 - costs) - 1.0).rename("net_return")

    cost_log = pd.DataFrame(cost_records)
    weights_frame = pd.DataFrame.from_dict(
        executed_weights, orient="index", columns=close.columns
    ).sort_index()

    result = BacktestResult(
        net_returns=net, gross_returns=gross, cost_log=cost_log, weights=weights_frame
    )
    result.stats = {
        "start": str(index[0].date()),
        "end": str(index[-1].date()),
        "n_days": len(index),
        "n_rebalances": len(cost_log),
        "gross_sharpe": result.sharpe(net=False),
        "net_sharpe": result.sharpe(net=True),
    }
    logger.info(
        "backtest %s..%s | %d rebalances | gross Sharpe %.2f -> net %.2f",
        result.stats["start"],
        result.stats["end"],
        result.stats["n_rebalances"],
        result.stats["gross_sharpe"],
        result.stats["net_sharpe"],
    )
    return result


def benchmark_returns(close: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Buy-and-hold daily returns of a single series, aligned to the backtest."""
    returns = close.pct_change(fill_method=None).reindex(index)
    return returns.fillna(0.0).rename("benchmark")
