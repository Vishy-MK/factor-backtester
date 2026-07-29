"""Point-in-time (PIT) data store.

THE PROBLEM
-----------
A company's Q4 balance sheet describes the world as of 31-Dec.  Nobody could
trade on it on 31-Dec: it was filed in late February.  A naive backtest joins
fundamentals on the *period* date and therefore lets a December portfolio act on
information that did not exist until February.  The resulting backtest looks
brilliant and is worthless.  This is lookahead bias, and it is the single most
common way a factor backtest lies to you.

THE FIX
-------
Every row in this store carries two dates:

    as_of_date   the period the observation describes  (31-Dec-2023)
    known_date   the date the observation became public (22-Feb-2024)

All downstream joins are performed on ``known_date <= current_date`` and never
on ``as_of_date``.  ``as_of_date`` is retained only to decide *which* vintage is
the freshest among everything that was already knowable.

VINTAGE SEMANTICS
-----------------
Restatements make this subtler than a single filter.  Consider, in known_date
order, a filing for FY2023 followed by a *restatement* of FY2022.  On the day
the restatement lands, the freshest view of the company is still FY2023 - the
restatement corrects an older period, it does not supersede the newer one.

``PITStore`` therefore reduces its frame to an *effective vintage sequence*: walk
each ticker's rows in ``known_date`` order and keep a row only when its
``as_of_date`` is greater than or equal to the running maximum ``as_of_date``.
That keeps genuine new periods and same-period restatements, and drops
corrections to already-superseded periods.  The surviving rows are monotone in
both dates, so a backward as-of merge on ``known_date`` is exactly correct.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

KEY_COLUMNS = ["ticker", "as_of_date", "known_date"]


class LookaheadError(ValueError):
    """Raised when the store is handed data that could not have been known."""


class PITStore:
    """An append-only, bitemporal store of per-ticker observations.

    Parameters
    ----------
    frame:
        Long-format frame with at least ``ticker``, ``as_of_date`` and
        ``known_date`` columns.  All other columns are treated as values.
    """

    def __init__(self, frame: pd.DataFrame, validate: bool = True):
        missing = [c for c in KEY_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"PITStore frame is missing key columns: {missing}")

        frame = frame.copy()
        frame["as_of_date"] = pd.to_datetime(frame["as_of_date"])
        frame["known_date"] = pd.to_datetime(frame["known_date"])
        frame["ticker"] = frame["ticker"].astype(str)

        self.frame = frame.sort_values(["ticker", "known_date", "as_of_date"]).reset_index(
            drop=True
        )
        if validate:
            self.validate()

    # ------------------------------------------------------------------ #
    # Invariants
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """Assert the store cannot express an impossible fact.

        Data may become known on or after the period it describes, never before.
        A ``known_date`` earlier than its ``as_of_date`` means somebody published
        a quarter before the quarter ended, which in practice means the ingestion
        code fabricated a reporting lag it did not have.
        """
        if self.frame[KEY_COLUMNS].isna().any().any():
            raise LookaheadError("PITStore key columns contain nulls")

        impossible = self.frame["known_date"] < self.frame["as_of_date"]
        if impossible.any():
            offenders = self.frame.loc[impossible, KEY_COLUMNS].head(5)
            raise LookaheadError(
                "known_date precedes as_of_date -- data would be known before it "
                f"existed:\n{offenders.to_string(index=False)}"
            )

    @property
    def value_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c not in KEY_COLUMNS]

    # ------------------------------------------------------------------ #
    # Vintage reduction
    # ------------------------------------------------------------------ #
    def effective_vintages(self) -> pd.DataFrame:
        """Rows that ever represented the freshest known view of a ticker.

        See the module docstring for why this is a running-max filter on
        ``as_of_date`` in ``known_date`` order rather than a plain sort.
        """
        frame = self.frame
        running_max = frame.groupby("ticker")["as_of_date"].cummax()
        # `>=` keeps same-period restatements (which legitimately supersede the
        # previous value for that period); `>` would silently ignore corrections.
        keep = frame["as_of_date"] >= running_max
        reduced = frame.loc[keep].copy()
        # A same-period restatement arriving on the same known_date as the
        # original must win; the frame is already sorted so the later row is last.
        reduced = reduced.drop_duplicates(subset=["ticker", "known_date"], keep="last")
        return reduced.reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # Reads
    # ------------------------------------------------------------------ #
    def snapshot(self, current_date) -> pd.DataFrame:
        """Everything knowable about each ticker as of ``current_date``.

        Returns a frame indexed by ticker.  Tickers with nothing yet published
        are simply absent -- never zero-filled, because "no data" and "a value of
        zero" are different states and conflating them fabricates signal.
        """
        current_date = pd.Timestamp(current_date)
        vintages = self.effective_vintages()
        visible = vintages[vintages["known_date"] <= current_date]
        if visible.empty:
            return pd.DataFrame(columns=self.frame.columns).set_index("ticker")
        latest = visible.groupby("ticker", as_index=False).tail(1)
        return latest.set_index("ticker").sort_index()

    def asof_panel(
        self,
        dates: Sequence,
        tickers: Iterable[str] | None = None,
        value_columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Vectorised as-of join of the store onto a (date x ticker) grid.

        This is the workhorse used by the factor layer: one backward
        ``merge_asof`` on ``known_date`` per ticker group, no Python loop over
        dates.  The output is long format with columns ``date``, ``ticker`` and
        the requested value columns; entries are NaN where nothing was knowable
        yet, which is the honest representation of "we had no signal here".
        """
        dates = pd.DatetimeIndex(pd.to_datetime(list(dates))).sort_values()
        if tickers is None:
            tickers = sorted(self.frame["ticker"].unique())
        tickers = sorted(set(tickers))
        value_columns = list(value_columns or self.value_columns)

        grid = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
        left = grid.to_frame(index=False).sort_values(["date", "ticker"])

        right = self.effective_vintages()
        right = right[right["ticker"].isin(tickers)]
        right = right[["ticker", "known_date", "as_of_date", *value_columns]]
        right = right.sort_values(["known_date", "ticker"])

        if right.empty:
            for col in [*value_columns, "as_of_date", "known_date"]:
                left[col] = pd.NA
            return left.reset_index(drop=True)

        merged = pd.merge_asof(
            left,
            right,
            left_on="date",
            right_on="known_date",
            by="ticker",
            direction="backward",
            allow_exact_matches=True,
        )
        return merged.reset_index(drop=True)

    def wide(
        self, dates: Sequence, column: str, tickers: Iterable[str] | None = None
    ) -> pd.DataFrame:
        """As-of join reshaped to the engine's canonical date x ticker panel."""
        panel = self.asof_panel(dates, tickers=tickers, value_columns=[column])
        return panel.pivot(index="date", columns="ticker", values=column).astype("float64")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def to_parquet(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_parquet(path, index=False)
        return path

    @classmethod
    def from_parquet(cls, path: str | Path) -> "PITStore":
        return cls(pd.read_parquet(Path(path)))

    @classmethod
    def from_records(cls, records: Iterable[dict]) -> "PITStore":
        return cls(pd.DataFrame(list(records)))

    def __len__(self) -> int:
        return len(self.frame)

    def __repr__(self) -> str:
        n_tickers = self.frame["ticker"].nunique()
        if len(self.frame):
            span = (
                f"{self.frame['known_date'].min():%Y-%m-%d}"
                f"..{self.frame['known_date'].max():%Y-%m-%d}"
            )
        else:
            span = "empty"
        return f"<PITStore rows={len(self.frame)} tickers={n_tickers} known={span}>"


def assert_no_lookahead(panel: pd.DataFrame, store: PITStore, date_col: str = "date") -> None:
    """Defensive check: every joined row must have been knowable at its date.

    Cheap enough to run inside the pipeline, and it turns a subtle silent bug
    into a loud failure.
    """
    joined = panel.dropna(subset=["known_date"])
    violations = joined[joined["known_date"] > joined[date_col]]
    if not violations.empty:
        raise LookaheadError(
            f"{len(violations)} joined rows use data published after the observation "
            f"date. First offender:\n{violations.head(1).to_string(index=False)}"
        )
