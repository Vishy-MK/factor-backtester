"""Factor attribution: is this alpha, or a market bet wearing a factor label?

A long-only decile portfolio of US equities is roughly 100% net long.  Most of
its return is therefore the equity risk premium, which nobody should pay a fee
for.  The question that matters is what is left after that exposure is priced
out - and whether the residual is distinct from the other factors we already run.

STANDARD ERRORS
---------------
Every regression here uses Newey-West (HAC) standard errors.  OLS standard
errors assume homoskedastic, serially uncorrelated residuals; strategy residuals
are neither, and the resulting t-statistics are inflated - often by 30-50%.
Reporting an OLS t-stat of 2.1 on a daily strategy return series and calling it
significant is a well-known way to publish noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class RegressionResult:
    """A single factor regression, reported the way a risk meeting wants it."""

    alpha_annualised: float
    alpha_tstat: float
    alpha_pvalue: float
    betas: pd.Series
    tstats: pd.Series
    r_squared: float
    n_obs: int
    hac_lags: int

    def summary(self) -> dict:
        return {
            "alpha_annualised": self.alpha_annualised,
            "alpha_tstat": self.alpha_tstat,
            "alpha_pvalue": self.alpha_pvalue,
            "betas": self.betas.to_dict(),
            "tstats": self.tstats.to_dict(),
            "r_squared": self.r_squared,
            "n_obs": self.n_obs,
            "hac_lags": self.hac_lags,
        }

    def __str__(self) -> str:
        lines = [
            f"alpha (ann.) {self.alpha_annualised:+.2%}  t={self.alpha_tstat:+.2f}  "
            f"p={self.alpha_pvalue:.3f}",
            f"R^2 {self.r_squared:.3f}  n={self.n_obs}  HAC lags={self.hac_lags}",
        ]
        for name in self.betas.index:
            lines.append(f"  beta {name:<16} {self.betas[name]:+.3f}  t={self.tstats[name]:+.2f}")
        return "\n".join(lines)


def _hac_lags(n: int) -> int:
    """Newey-West bandwidth via the usual 4*(n/100)^(2/9) rule of thumb."""
    return max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))


def factor_regression(
    strategy_returns: pd.Series,
    factor_returns: pd.DataFrame,
    risk_free: pd.Series | None = None,
    hac_lags: int | None = None,
) -> RegressionResult:
    """Regress strategy excess returns on a set of factor return series.

    ``factor_returns`` columns are whatever you want to control for: the market
    proxy, and in this project the other single-factor sleeves, so we can see
    whether a blended portfolio is anything more than the sum of its parts.
    """
    import statsmodels.api as sm

    aligned = pd.concat([strategy_returns.rename("strategy"), factor_returns], axis=1).dropna()
    if aligned.empty or len(aligned) < 30:
        raise ValueError(f"insufficient overlapping observations: {len(aligned)}")

    y = aligned["strategy"]
    if risk_free is not None:
        y = y - risk_free.reindex(y.index).fillna(0.0)
    X = sm.add_constant(aligned.drop(columns="strategy"))

    lags = hac_lags if hac_lags is not None else _hac_lags(len(aligned))
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    betas = model.params.drop("const")
    tstats = model.tvalues.drop("const")

    return RegressionResult(
        alpha_annualised=float(model.params["const"] * TRADING_DAYS),
        alpha_tstat=float(model.tvalues["const"]),
        alpha_pvalue=float(model.pvalues["const"]),
        betas=betas,
        tstats=tstats,
        r_squared=float(model.rsquared),
        n_obs=int(model.nobs),
        hac_lags=lags,
    )


def market_attribution(
    strategy_returns: pd.Series,
    market_returns: pd.Series,
    risk_free: pd.Series | None = None,
) -> RegressionResult:
    """The single most important regression in the report: CAPM alpha and beta."""
    market = market_returns.rename("market")
    if risk_free is not None:
        market = market - risk_free.reindex(market.index).fillna(0.0)
    return factor_regression(strategy_returns, market.to_frame(), risk_free=risk_free)


def correlation_matrix(returns: dict[str, pd.Series]) -> pd.DataFrame:
    """Pairwise correlation of the sleeves' daily returns.

    Three factors correlated at 0.9 are one factor with a diversification story
    attached; the blend's risk reduction would be illusory.
    """
    frame = pd.DataFrame(returns).dropna()
    return frame.corr()


def rolling_beta(
    strategy_returns: pd.Series, market_returns: pd.Series, window: int = 252
) -> pd.Series:
    """Trailing market beta over time.

    A full-sample beta of 0.9 can hide a book that ran at 1.3 through a drawdown
    and 0.5 through the recovery.  The path is the risk story; the average is not.
    """
    aligned = pd.concat(
        [strategy_returns.rename("s"), market_returns.rename("m")], axis=1
    ).dropna()
    covariance = aligned["s"].rolling(window, min_periods=window // 2).cov(aligned["m"])
    variance = aligned["m"].rolling(window, min_periods=window // 2).var()
    return (covariance / variance.where(variance > 0)).rename("rolling_beta")


def decompose_return(
    strategy_returns: pd.Series, market_returns: pd.Series, risk_free: pd.Series | None = None
) -> dict[str, float]:
    """Split annualised strategy return into beta-explained and residual parts.

    The headline number a reviewer wants: of the strategy's return, how much did
    you simply get for being long the market?
    """
    regression = market_attribution(strategy_returns, market_returns, risk_free)
    beta = float(regression.betas.iloc[0])

    total = float(strategy_returns.mean() * TRADING_DAYS)
    market_mean = float(market_returns.reindex(strategy_returns.index).fillna(0.0).mean())
    beta_component = beta * market_mean * TRADING_DAYS

    return {
        "total_return_annualised": total,
        "beta": beta,
        "beta_component": beta_component,
        "alpha_component": regression.alpha_annualised,
        "residual": total - beta_component - regression.alpha_annualised,
        "alpha_tstat": regression.alpha_tstat,
        "r_squared": regression.r_squared,
        "share_explained_by_market": (
            float(np.clip(beta_component / total, -5, 5)) if abs(total) > 1e-9 else np.nan
        ),
    }
