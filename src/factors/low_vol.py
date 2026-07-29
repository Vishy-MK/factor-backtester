"""Low-volatility / low-beta factor.

The empirical claim is that low-risk equities have historically earned higher
risk-adjusted returns than high-risk equities - the opposite of what CAPM
predicts.  The factor is conventionally expressed so that HIGH signal = MORE
attractive, which for a low-vol factor means we negate volatility before
ranking.  Getting that sign backwards produces a beautifully constructed
short-volatility portfolio labelled as its opposite, so the negation happens in
exactly one place, here, and is unit tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def realised_volatility(
    close: pd.DataFrame, window: int = 60, annualise: bool = True
) -> pd.DataFrame:
    """Trailing realised volatility of daily returns.

    Row ``t`` uses returns up to and including ``t``, so it is safe to consume at
    a decision made on the close of ``t``.
    """
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window, min_periods=max(window // 2, 5)).std()
    if annualise:
        vol = vol * np.sqrt(252)
    return vol.replace([np.inf, -np.inf], np.nan)


def low_volatility(close: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Low-vol factor: the NEGATIVE of trailing volatility.

    Higher score = lower realised risk = more attractive under the low-vol
    hypothesis.  See the module docstring on why the sign lives in one place.
    """
    return -realised_volatility(close, window=window)


def rolling_beta(
    close: pd.DataFrame, market_close: pd.Series, window: int = 252
) -> pd.DataFrame:
    """Trailing OLS beta of each name against the market proxy.

    Computed as ``cov(r_i, r_m) / var(r_m)`` with pandas' rolling covariance,
    which is a single vectorised pass over the panel rather than one regression
    per name per date.
    """
    returns = close.pct_change(fill_method=None)
    market_returns = market_close.pct_change(fill_method=None).reindex(returns.index)

    min_periods = max(window // 2, 20)
    covariance = returns.rolling(window, min_periods=min_periods).cov(market_returns)
    market_variance = market_returns.rolling(window, min_periods=min_periods).var()

    beta = covariance.div(market_variance.where(market_variance > 0), axis=0)
    return beta.replace([np.inf, -np.inf], np.nan)


def low_beta(close: pd.DataFrame, market_close: pd.Series, window: int = 252) -> pd.DataFrame:
    """Low-beta factor: the NEGATIVE of trailing market beta."""
    return -rolling_beta(close, market_close, window=window)


def idiosyncratic_volatility(
    close: pd.DataFrame, market_close: pd.Series, window: int = 60, beta_window: int = 252
) -> pd.DataFrame:
    """Volatility of returns after stripping out the market component.

    Total volatility conflates "this name swings because the market swings" with
    "this name swings for its own reasons".  Idiosyncratic vol isolates the
    second, and is the specification most of the low-risk literature settles on.
    """
    returns = close.pct_change(fill_method=None)
    market_returns = market_close.pct_change(fill_method=None).reindex(returns.index)
    beta = rolling_beta(close, market_close, window=beta_window)

    # Residuals use the beta known at t, applied to the return at t.
    residual = returns - beta.shift(1).mul(market_returns, axis=0)
    resid_vol = residual.rolling(window, min_periods=max(window // 2, 5)).std() * np.sqrt(252)
    return resid_vol.replace([np.inf, -np.inf], np.nan)


def low_idiosyncratic_volatility(
    close: pd.DataFrame, market_close: pd.Series, window: int = 60, beta_window: int = 252
) -> pd.DataFrame:
    """Low idiosyncratic-volatility factor (negated, high = attractive)."""
    return -idiosyncratic_volatility(
        close, market_close, window=window, beta_window=beta_window
    )
