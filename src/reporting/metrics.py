"""Performance metrics.

Deliberately reports *paths* as well as point estimates.  A single full-sample
Sharpe ratio is the least informative honest number you can quote about a
strategy: it says nothing about whether the edge was concentrated in one regime,
whether it has decayed, or how long you would have had to sit in a drawdown to
collect it.  Every function returning a scalar here has a rolling counterpart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TRADING_DAYS


def to_nav(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def annualised_return(returns: pd.Series) -> float:
    """Geometric (CAGR), not arithmetic.

    The arithmetic mean of daily returns overstates what you actually compounded
    whenever returns are volatile - a +50%/-50% pair averages zero and leaves you
    down 25%.
    """
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    years = len(returns) / TRADING_DAYS
    total = float((1.0 + returns).prod())
    if total <= 0 or years <= 0:
        return np.nan
    return float(total ** (1 / years) - 1)


def annualised_volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, risk_free: pd.Series | None = None) -> float:
    excess = returns.dropna()
    if risk_free is not None:
        excess = excess - risk_free.reindex(excess.index).fillna(0.0)
    sd = excess.std(ddof=1)
    if sd == 0 or excess.empty:
        return np.nan
    return float(excess.mean() / sd * np.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, target: float = 0.0) -> float:
    """Sharpe with only downside deviation in the denominator.

    Penalising upside volatility, as Sharpe does, is the wrong risk model for an
    asymmetric strategy.  Reported alongside rather than instead of Sharpe.
    """
    excess = returns.dropna() - target
    downside = excess[excess < 0]
    if downside.empty:
        return np.nan
    dd = np.sqrt((downside**2).mean())
    if dd == 0:
        return np.nan
    return float(excess.mean() / dd * np.sqrt(TRADING_DAYS))


def drawdown_series(returns: pd.Series) -> pd.Series:
    nav = to_nav(returns)
    return (nav / nav.cummax() - 1.0).rename("drawdown")


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown_series(returns).min())


def drawdown_detail(returns: pd.Series) -> dict:
    """Depth, dates and recovery time of the worst peak-to-trough episode.

    "Max drawdown 32%" is only half the story; "and it took 4.5 years to get
    back" is the half that determines whether anyone could actually hold it.
    """
    nav = to_nav(returns)
    peak = nav.cummax()
    dd = nav / peak - 1.0
    if dd.empty:
        return {}

    trough_date = dd.idxmin()
    peak_date = nav.loc[:trough_date].idxmax()
    after = nav.loc[trough_date:]
    recovered = after[after >= nav.loc[peak_date]]
    recovery_date = recovered.index[0] if not recovered.empty else None

    return {
        "max_drawdown": float(dd.min()),
        "peak_date": str(peak_date.date()),
        "trough_date": str(trough_date.date()),
        "recovery_date": str(recovery_date.date()) if recovery_date is not None else None,
        "drawdown_days": int((trough_date - peak_date).days),
        "recovery_days": (
            int((recovery_date - trough_date).days) if recovery_date is not None else None
        ),
        "underwater_now": float(dd.iloc[-1]),
    }


def calmar(returns: pd.Series) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0:
        return np.nan
    return float(annualised_return(returns) / mdd)


def hit_rate(returns: pd.Series, freq: str = "ME") -> float:
    """Share of periods with a positive return."""
    periodic = returns.resample(freq).apply(lambda r: (1 + r).prod() - 1)
    if periodic.empty:
        return np.nan
    return float((periodic > 0).mean())


def skew_kurtosis(returns: pd.Series) -> tuple[float, float]:
    return float(returns.skew()), float(returns.kurtosis())


def value_at_risk(returns: pd.Series, level: float = 0.05) -> float:
    return float(returns.quantile(level))


def expected_shortfall(returns: pd.Series, level: float = 0.05) -> float:
    """Mean loss conditional on being in the worst ``level`` tail."""
    var = value_at_risk(returns, level)
    tail = returns[returns <= var]
    return float(tail.mean()) if not tail.empty else np.nan


# --------------------------------------------------------------------------- #
# Rolling / sub-period views
# --------------------------------------------------------------------------- #
def rolling_sharpe(returns: pd.Series, window: int = TRADING_DAYS) -> pd.Series:
    mean = returns.rolling(window, min_periods=window // 2).mean()
    sd = returns.rolling(window, min_periods=window // 2).std(ddof=1)
    return (mean / sd.where(sd > 0) * np.sqrt(TRADING_DAYS)).rename(f"rolling_sharpe_{window}d")


def rolling_volatility(returns: pd.Series, window: int = 63) -> pd.Series:
    return (returns.rolling(window, min_periods=window // 2).std(ddof=1) * np.sqrt(TRADING_DAYS)).rename(
        f"rolling_vol_{window}d"
    )


def annual_table(returns: pd.Series, benchmark: pd.Series | None = None) -> pd.DataFrame:
    """Year-by-year return, volatility, Sharpe and drawdown.

    The table that reveals a strategy whose entire full-sample Sharpe came from
    two good years - which no full-sample statistic will ever show you.
    """
    rows = []
    for year, chunk in returns.groupby(returns.index.year):
        row = {
            "year": int(year),
            "return": float((1 + chunk).prod() - 1),
            "volatility": annualised_volatility(chunk),
            "sharpe": sharpe(chunk),
            "max_drawdown": max_drawdown(chunk),
            "n_days": len(chunk),
        }
        if benchmark is not None:
            bench_chunk = benchmark.reindex(chunk.index).fillna(0.0)
            row["benchmark_return"] = float((1 + bench_chunk).prod() - 1)
            row["excess"] = row["return"] - row["benchmark_return"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def subperiod_sharpe(returns: pd.Series, n_periods: int = 3) -> pd.DataFrame:
    """Sharpe over equal-length contiguous slices of the sample.

    A crude but effective stability check: an edge that is real should show up,
    with varying strength, in most slices.  One slice carrying everything is the
    signature of an in-sample artefact or a single regime.
    """
    clean = returns.dropna()
    # Split the positional index rather than the Series itself: np.array_split on
    # a Series routes through a deprecated pandas path.
    rows = []
    for i, positions in enumerate(np.array_split(np.arange(len(clean)), n_periods), start=1):
        chunk = clean.iloc[positions]
        if len(chunk) < 20:
            continue
        rows.append(
            {
                "period": i,
                "start": str(chunk.index[0].date()),
                "end": str(chunk.index[-1].date()),
                "return": annualised_return(chunk),
                "volatility": annualised_volatility(chunk),
                "sharpe": sharpe(chunk),
            }
        )
    return pd.DataFrame(rows).set_index("period")


def summarise(
    returns: pd.Series, benchmark: pd.Series | None = None, risk_free: pd.Series | None = None
) -> dict:
    """The full scalar summary, in one dict, for the report and the API."""
    detail = drawdown_detail(returns)
    skewness, kurt = skew_kurtosis(returns)
    summary = {
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "n_days": int(len(returns)),
        "years": float(len(returns) / TRADING_DAYS),
        "total_return": float((1 + returns).prod() - 1),
        "annualised_return": annualised_return(returns),
        "annualised_volatility": annualised_volatility(returns),
        "sharpe": sharpe(returns, risk_free),
        "sortino": sortino(returns),
        "calmar": calmar(returns),
        "max_drawdown": detail.get("max_drawdown"),
        "drawdown_recovery_days": detail.get("recovery_days"),
        "monthly_hit_rate": hit_rate(returns),
        "skew": skewness,
        "excess_kurtosis": kurt,
        "var_95": value_at_risk(returns),
        "expected_shortfall_95": expected_shortfall(returns),
    }
    if benchmark is not None:
        bench = benchmark.reindex(returns.index).fillna(0.0)
        active = returns - bench
        tracking_error = annualised_volatility(active)
        summary.update(
            {
                "benchmark_return": annualised_return(bench),
                "benchmark_sharpe": sharpe(bench),
                "excess_return": annualised_return(returns) - annualised_return(bench),
                "tracking_error": tracking_error,
                "information_ratio": (
                    float(active.mean() * TRADING_DAYS / tracking_error)
                    if tracking_error > 0
                    else np.nan
                ),
            }
        )
    return summary
