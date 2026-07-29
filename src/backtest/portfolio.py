"""Portfolio construction: rank panel -> target weights on rebalance dates.

Long-only, top-decile, as scoped.  The deliberate omission is the short leg: a
long-short factor portfolio is the cleaner research object because it isolates
the factor from the market, but modelling it honestly requires borrow fees, a
hard-to-borrow availability model, and recall risk.  Half-modelling that (assume
shorts are free and always available) produces a Sharpe ratio that is a fiction.
It is documented as a follow-up rather than faked - see the README.

Everything here is a pure function of (ranks, eligibility, config).  That
matters for the permutation test, which re-derives weights from shuffled ranks
several hundred times and must not pick up any state from the real run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import PortfolioConfig


def rebalance_dates(trading_days: pd.DatetimeIndex, freq: str = "ME") -> pd.DatetimeIndex:
    """Last available trading day of each period.

    Snapping to real trading days (rather than calendar month-ends) matters:
    a calendar month-end that falls on a weekend has no price, and reindexing
    onto it silently forward-fills a stale signal into the decision.
    """
    trading_days = pd.DatetimeIndex(trading_days).sort_values()
    series = pd.Series(trading_days, index=trading_days)
    return pd.DatetimeIndex(series.resample(freq).last().dropna().values)


def eligibility_mask(
    close: pd.DataFrame,
    liquidity: pd.DataFrame | None = None,
    signal: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Which names may be held on each date.

    A name is eligible when it has a genuine (non-forward-filled) price on the
    decision date, clears the liquidity screen, and has a live signal.  All three
    tests use only information available at the decision date.
    """
    mask = close.notna()
    if liquidity is not None:
        mask &= liquidity.reindex(index=close.index, columns=close.columns).fillna(False)
    if signal is not None:
        mask &= signal.reindex(index=close.index, columns=close.columns).notna()
    return mask


def _apply_weight_cap(weights: pd.DataFrame, max_weight: float, iterations: int = 8) -> pd.DataFrame:
    """Cap per-name weight and redistribute the excess over uncapped names.

    Iterative because redistributing can push another name over the cap.  Eight
    passes is comfortably enough for a decile portfolio; the residual after that
    is smaller than a basis point.
    """
    if not np.isfinite(max_weight) or max_weight <= 0:
        return weights

    tolerance = 1e-12
    capped = weights.copy()
    for _ in range(iterations):
        over = capped > max_weight + tolerance
        if not over.to_numpy().any():
            break
        excess = (capped - max_weight).where(over, 0.0).sum(axis=1)
        capped = capped.clip(upper=max_weight)
        # Names already sitting *at* the cap must be excluded, not just those
        # above it: a previously-capped name reads as "under the cap" on the
        # next pass and would be topped straight back over it.
        room = (capped > 0) & (capped < max_weight - tolerance)
        room_count = room.sum(axis=1)
        # If every held name is at the cap there is nowhere to put the excess;
        # the portfolio simply holds cash rather than silently breaching.
        addable = (excess / room_count.where(room_count > 0)).fillna(0.0)
        capped = capped + room.mul(addable, axis=0)
    return capped


def select_top_quantile(
    ranks: pd.DataFrame,
    eligible: pd.DataFrame,
    top_quantile: float = 0.90,
    min_names: int = 15,
) -> pd.DataFrame:
    """Boolean selection panel for the top slice of each date's cross-section.

    Ranks are recomputed *within the eligible set* rather than reusing the
    universe-wide rank.  Otherwise the liquidity screen would shrink the
    portfolio on the dates it bites hardest: if half the top decile is
    illiquid you would hold ten names, not twenty, and your effective
    concentration would swing with an unrelated variable.
    """
    masked = ranks.where(eligible)
    re_ranked = masked.rank(axis=1, pct=True, na_option="keep")

    selected = (re_ranked > top_quantile) & masked.notna()

    n_valid = masked.notna().sum(axis=1)
    n_selected = selected.sum(axis=1)
    # Drop dates that cannot support a meaningful decile at all.
    unusable = (n_valid < min_names) | (n_selected < 2)
    selected.loc[unusable] = False
    return selected


def build_weights(
    ranks: pd.DataFrame,
    eligible: pd.DataFrame,
    cfg: PortfolioConfig,
    volatility: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Target weights on each decision date, rows summing to 1 (or 0 if no trade).

    ``weighting='equal'``       1/N across the selected names.
    ``weighting='inverse_vol'`` proportional to 1/trailing vol, which equalises
                                each name's risk contribution instead of its
                                dollar contribution.  Equal-dollar weighting in a
                                decile portfolio lets the two or three most
                                volatile names dominate realised risk.
    """
    selected = select_top_quantile(ranks, eligible, cfg.top_quantile, cfg.min_names)

    if cfg.weighting == "equal":
        raw = selected.astype("float64")
    elif cfg.weighting == "inverse_vol":
        if volatility is None:
            raise ValueError("inverse_vol weighting requires a volatility panel")
        vol = volatility.reindex(index=ranks.index, columns=ranks.columns)
        inverse = 1.0 / vol.where(vol > 0)
        # Fall back to equal weight for names with no usable vol estimate rather
        # than dropping them, which would quietly change the selection.
        inverse = inverse.where(selected)
        median_inverse = inverse.median(axis=1)
        raw = inverse.T.fillna(median_inverse).T.where(selected).fillna(0.0)
    else:
        raise ValueError(f"unknown weighting scheme: {cfg.weighting!r}")

    total = raw.sum(axis=1)
    weights = raw.div(total.where(total > 0), axis=0).fillna(0.0)
    weights = _apply_weight_cap(weights, cfg.max_weight)
    return weights


def turnover(previous: pd.Series, target: pd.Series) -> float:
    """Two-way traded notional between two weight vectors, in units of NAV."""
    prev, targ = previous.align(target, fill_value=0.0)
    return float((targ - prev).abs().sum())


def portfolio_stats(weights: pd.DataFrame) -> pd.DataFrame:
    """Per-date descriptive stats: name count and effective breadth.

    Effective N (the inverse Herfindahl) answers "how many names is this
    portfolio *really* spread across", which for a capped or vol-weighted book is
    meaningfully lower than the raw count.
    """
    held = weights > 0
    herfindahl = (weights**2).sum(axis=1)
    return pd.DataFrame(
        {
            "n_positions": held.sum(axis=1),
            "effective_n": 1.0 / herfindahl.where(herfindahl > 0),
            "max_weight": weights.max(axis=1),
            "gross_exposure": weights.sum(axis=1),
        }
    )
