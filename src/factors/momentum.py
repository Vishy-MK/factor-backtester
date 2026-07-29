"""Cross-sectional price momentum (12-1).

The convention is trailing twelve-month return *skipping the most recent month*.
The skip is not cosmetic: at the one-month horizon equities exhibit short-term
reversal, which is a distinct and opposite-signed effect from medium-term
momentum.  Including the last month blends the two and materially weakens the
signal - so much so that a 12-0 momentum backtest is a reliable tell that the
author copied a formula without knowing why it has the shape it does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(
    close: pd.DataFrame, lookback: int = 252, skip: int = 21, min_periods: int | None = None
) -> pd.DataFrame:
    """Total return from ``t - lookback`` to ``t - skip``, per name per date.

    Parameters
    ----------
    close:
        Adjusted close panel, index=date, columns=ticker.
    lookback:
        Formation window in trading days (252 ~ 12 months).
    skip:
        Trading days to skip at the recent end (21 ~ 1 month).

    Every value at row ``t`` uses only prices at or before ``t``, so the panel
    can be consumed directly at a rebalance decision made on the close of ``t``.
    """
    if skip >= lookback:
        raise ValueError("skip must be shorter than lookback")

    min_periods = lookback if min_periods is None else min_periods

    # A name must have a genuine price at both ends of the window.  We shift
    # rather than reindex so the operation stays a single vectorised call.
    start_price = close.shift(lookback)
    end_price = close.shift(skip)

    signal = end_price / start_price - 1.0

    # Suppress names whose history is too short: shift() happily produces a
    # value the moment `lookback` rows exist in the *panel*, even if that name
    # only listed last week and its early rows are NaN-padded.
    observations = close.notna().rolling(lookback + 1, min_periods=1).sum()
    signal = signal.where(observations >= min_periods)

    return signal.replace([np.inf, -np.inf], np.nan)


def momentum_volatility_adjusted(
    close: pd.DataFrame, lookback: int = 252, skip: int = 21, vol_window: int = 126
) -> pd.DataFrame:
    """Momentum scaled by trailing volatility ("risk-adjusted momentum").

    Raw momentum systematically over-selects high-beta names, so a chunk of its
    return is just an equity-risk premium in disguise.  Dividing by trailing vol
    keeps the ordering idea and strips much of that tilt.  Offered as an
    alternative specification for the report rather than the headline.
    """
    raw = momentum(close, lookback=lookback, skip=skip)
    returns = close.pct_change(fill_method=None)
    vol = returns.shift(skip).rolling(vol_window, min_periods=vol_window // 2).std()
    return raw / vol.where(vol > 0)


def forward_return(close: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Realised return over the NEXT ``horizon`` days.

    Only ever used for diagnostics (information coefficients), never as an input
    to portfolio construction - it is forward-looking by definition.  It lives
    here, clearly labelled, rather than in the backtest package precisely so
    that nobody wires it into the engine by accident.
    """
    return close.shift(-horizon) / close - 1.0
