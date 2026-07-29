"""Shared synthetic fixtures.

Every fixture here is hand-constructable: the point of testing on synthetic data
is that you know the right answer independently of the code under test.  Testing
factor maths against downloaded market data only tells you the code is
self-consistent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def trading_days() -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=400)


@pytest.fixture
def flat_prices(trading_days) -> pd.DataFrame:
    """Four names, all at a constant price of 100."""
    return pd.DataFrame(100.0, index=trading_days, columns=["AAA", "BBB", "CCC", "DDD"])


@pytest.fixture
def trending_prices(trading_days) -> pd.DataFrame:
    """Four names with known, distinct, constant daily drifts.

    Ordering by any sensible momentum measure must be AAA > BBB > CCC > DDD, and
    because the drifts are deterministic the realised volatility is zero, which
    makes the low-vol factor's behaviour on degenerate input testable too.
    """
    drifts = {"AAA": 0.0010, "BBB": 0.0005, "CCC": 0.0000, "DDD": -0.0005}
    data = {
        name: 100.0 * np.cumprod(np.full(len(trading_days), 1.0 + drift))
        for name, drift in drifts.items()
    }
    return pd.DataFrame(data, index=trading_days)


@pytest.fixture
def noisy_prices(trading_days) -> pd.DataFrame:
    """Random-walk prices with per-name volatility that is known by construction."""
    rng = np.random.default_rng(7)
    vols = {"AAA": 0.005, "BBB": 0.010, "CCC": 0.020, "DDD": 0.040}
    data = {}
    for name, vol in vols.items():
        shocks = rng.normal(0.0, vol, len(trading_days))
        data[name] = 100.0 * np.cumprod(1.0 + shocks)
    return pd.DataFrame(data, index=trading_days)


@pytest.fixture
def known_sharpe_returns() -> pd.Series:
    """A return series with an analytically known Sharpe ratio.

    Constructed by drawing normals then standardising, so the sample mean and
    sample standard deviation are exactly what we asked for and the annualised
    Sharpe is exactly ``target``.  Any bootstrap that cannot recover this is
    broken.
    """
    target = 1.0
    n = 2520  # ten years of daily observations
    rng = np.random.default_rng(11)
    raw = rng.normal(size=n)
    standardised = (raw - raw.mean()) / raw.std(ddof=1)
    daily_vol = 0.01
    values = standardised * daily_vol + target * daily_vol * np.sqrt(252) / 252
    index = pd.bdate_range("2014-01-01", periods=n)
    return pd.Series(values, index=index, name="returns")
