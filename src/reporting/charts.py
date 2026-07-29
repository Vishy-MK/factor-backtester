"""Matplotlib figures for the research report.

Every function takes a :class:`~reporting.theme.Theme` and returns a base64 PNG,
so the report can render the same figure twice - once for the light surface,
once for the dark - and let CSS pick.  Baking a light-surface chart into a page
that respects the reader's dark preference produces a glaring white rectangle,
which is the sort of detail that makes a report feel unfinished.
"""

from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reporting.theme import Theme, rcparams  # noqa: E402


def _encode(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _percent_axis(ax, decimals: int = 0) -> None:
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.{decimals}f}%")
    )


def _direct_label(ax, series: pd.Series, label: str, colour: str, theme: Theme) -> None:
    """Label a line at its right-hand end, in ink rather than in the series colour.

    Text wears text tokens; the coloured line beside it carries identity.  That
    keeps labels legible for the hues that sit below 3:1 on the light surface.
    """
    if series.empty:
        return
    ax.annotate(
        label,
        xy=(series.index[-1], series.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=theme.text_secondary,
    )


def cumulative_returns(
    strategies: dict[str, pd.Series], benchmark: pd.Series | None, theme: Theme
) -> str:
    """Growth of 1 unit, log scale.

    Log scale is not decoration: on a linear axis a 15-year equity chart devotes
    most of its vertical space to the last three years, and a 40% drawdown in
    2011 looks like a rounding error next to one in 2025.  Equal vertical
    distance = equal percentage move is the only fair way to read it.
    """
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 4.6))

        if benchmark is not None:
            nav = (1 + benchmark.fillna(0.0)).cumprod()
            ax.plot(nav.index, nav.to_numpy(), color=theme.benchmark, lw=1.4, zorder=1)
            _direct_label(ax, nav, "Benchmark", theme.benchmark, theme)

        for i, (name, returns) in enumerate(strategies.items()):
            nav = (1 + returns.fillna(0.0)).cumprod()
            ax.plot(
                nav.index,
                nav.to_numpy(),
                color=theme.series[i % len(theme.series)],
                lw=1.8,
                label=name,
                zorder=2 + i,
            )
            _direct_label(ax, nav, name, theme.series[i % len(theme.series)], theme)

        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}x"))
        ax.set_title("Growth of 1.00, net of costs (log scale)")
        ax.legend(loc="upper left", ncols=2)
        ax.margins(x=0.10)
        return _encode(fig)


def drawdown(strategies: dict[str, pd.Series], theme: Theme) -> str:
    from reporting.metrics import drawdown_series

    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 3.2))
        for i, (name, returns) in enumerate(strategies.items()):
            dd = drawdown_series(returns)
            colour = theme.series[i % len(theme.series)]
            ax.plot(dd.index, dd.to_numpy(), color=colour, lw=1.5, label=name)
            if i == 0:
                ax.fill_between(dd.index, dd.to_numpy(), 0, color=colour, alpha=0.15, lw=0)
            _direct_label(ax, dd, name, colour, theme)

        ax.axhline(0, color=theme.axis, lw=1)
        _percent_axis(ax)
        ax.set_title("Drawdown from running peak")
        if len(strategies) > 1:
            ax.legend(loc="lower left", ncols=2)
        ax.margins(x=0.10)
        return _encode(fig)


def rolling_sharpe(returns: pd.Series, theme: Theme, window: int = 252) -> str:
    from reporting.metrics import rolling_sharpe as _rolling

    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 3.2))
        rs = _rolling(returns, window).dropna()
        ax.plot(rs.index, rs.to_numpy(), color=theme.series[0], lw=1.8)
        ax.axhline(0, color=theme.axis, lw=1)
        full = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
        ax.axhline(full, color=theme.highlight, lw=1.4, ls="--")
        ax.annotate(
            f"full-sample {full:.2f}",
            xy=(rs.index[-1], full),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=theme.text_secondary,
        )
        ax.set_title(f"Rolling {window // 21}-month Sharpe ratio")
        ax.margins(x=0.12)
        return _encode(fig)


def rolling_volatility(returns: pd.Series, theme: Theme, window: int = 63) -> str:
    from reporting.metrics import rolling_volatility as _rolling

    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 2.8))
        rv = _rolling(returns, window).dropna()
        ax.plot(rv.index, rv.to_numpy(), color=theme.series[0], lw=1.8)
        _percent_axis(ax)
        ax.set_title(f"Rolling {window}-day annualised volatility")
        ax.margins(x=0.05)
        return _encode(fig)


def gross_vs_net(gross: pd.Series, net: pd.Series, theme: Theme) -> str:
    """The cost-erosion chart: what frictions actually take off the table."""
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 3.6))
        for i, (name, series) in enumerate({"Gross": gross, "Net of costs": net}.items()):
            nav = (1 + series.fillna(0.0)).cumprod()
            colour = theme.series[i]
            ax.plot(nav.index, nav.to_numpy(), color=colour, lw=1.8, label=name)
            _direct_label(ax, nav, name, colour, theme)

        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}x"))
        ax.set_title("Cost erosion: gross versus net of transaction costs")
        ax.legend(loc="upper left")
        ax.margins(x=0.12)
        return _encode(fig)


def bootstrap_distribution(result, theme: Theme) -> str:
    """Bootstrap Sharpe distribution with the confidence interval marked."""
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        data = result.distribution[np.isfinite(result.distribution)]
        ax.hist(data, bins=60, color=theme.fill, edgecolor=theme.surface, linewidth=0.5)

        ax.axvspan(result.lower, result.upper, color=theme.fill_edge, alpha=0.12, lw=0)
        for value, style in ((result.lower, ":"), (result.upper, ":")):
            ax.axvline(value, color=theme.fill_edge, lw=1.2, ls=style)
        ax.axvline(result.observed, color=theme.highlight, lw=2.0)
        ax.axvline(0, color=theme.axis, lw=1.2)

        ax.annotate(
            f"observed {result.observed:.2f}",
            xy=(result.observed, ax.get_ylim()[1] * 0.92),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9,
            color=theme.text_primary,
        )
        ax.set_title(
            f"Block-bootstrap Sharpe  ·  {int(result.confidence * 100)}% CI "
            f"[{result.lower:.2f}, {result.upper:.2f}]"
        )
        ax.set_xlabel("Annualised Sharpe ratio")
        ax.set_yticks([])
        return _encode(fig)


def permutation_distribution(result, theme: Theme) -> str:
    """THE plot: the observed Sharpe drawn against the noise it must beat.

    Both quantities appear in a single frame at a single scale so the reader can
    judge the result themselves rather than take a p-value on trust.
    """
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(7.4, 3.9))
        null = result.null_distribution[np.isfinite(result.null_distribution)]
        ax.hist(
            null,
            bins=40,
            color=theme.fill,
            edgecolor=theme.surface,
            linewidth=0.5,
            label="Null: shuffled signal",
        )

        p95 = float(np.percentile(null, 95))
        ax.axvline(p95, color=theme.fill_edge, lw=1.3, ls=":")
        ax.axvline(result.observed, color=theme.highlight, lw=2.4, label="Observed strategy")

        top = ax.get_ylim()[1]
        ax.annotate(
            f"95th pct of null\n{p95:.2f}",
            xy=(p95, top * 0.72),
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=theme.text_secondary,
        )
        ax.annotate(
            f"observed {result.observed:.2f}\np = {result.p_value:.3f}",
            xy=(result.observed, top * 0.90),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=9,
            color=theme.text_primary,
        )

        verdict = "clears" if result.observed > p95 else "does NOT clear"
        ax.set_title(f"Permutation test — observed Sharpe {verdict} the 95th percentile of noise")
        ax.set_xlabel("Annualised Sharpe ratio")
        ax.set_yticks([])
        ax.legend(loc="upper left")
        ax.margins(x=0.08)
        return _encode(fig)


def annual_bars(table: pd.DataFrame, theme: Theme) -> str:
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 3.4))
        years = table.index.to_numpy()
        width = 0.38
        x = np.arange(len(years))

        ax.bar(
            x - width / 2,
            table["return"].to_numpy(),
            width,
            color=theme.series[0],
            label="Strategy",
            edgecolor=theme.surface,
            linewidth=1.0,
        )
        if "benchmark_return" in table.columns:
            ax.bar(
                x + width / 2,
                table["benchmark_return"].to_numpy(),
                width,
                color=theme.benchmark,
                label="Benchmark",
                edgecolor=theme.surface,
                linewidth=1.0,
            )

        ax.axhline(0, color=theme.axis, lw=1)
        ax.set_xticks(x, [str(y) for y in years], rotation=0)
        _percent_axis(ax)
        ax.set_title("Calendar-year returns, net of costs")
        ax.legend(loc="upper left", ncols=2)
        return _encode(fig)


def correlation_heatmap(matrix: pd.DataFrame, theme: Theme) -> str:
    """Sequential single-hue ramp - never a rainbow - over a correlation matrix."""
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list(
        "blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"]
    )
    with plt.rc_context(rcparams(theme)):
        size = 0.85 * len(matrix) + 2.2
        fig, ax = plt.subplots(figsize=(size, size * 0.82))
        values = matrix.to_numpy()
        image = ax.imshow(values, cmap=ramp, vmin=0, vmax=1)

        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=35, ha="right")
        ax.set_yticks(range(len(matrix)), matrix.index)
        ax.grid(False)

        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                # Label ink flips on the dark end of the ramp so it stays legible.
                colour = "#ffffff" if values[i, j] > 0.55 else "#0b0b0b"
                ax.text(
                    j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=9, color=colour
                )

        ax.set_title("Daily return correlation between sleeves")
        fig.colorbar(image, ax=ax, shrink=0.72, ticks=[0, 0.5, 1.0])
        return _encode(fig)


def information_coefficient_plot(ics: dict[str, pd.Series], theme: Theme) -> str:
    """Rolling 12-month mean information coefficient per factor."""
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 3.2))
        for i, (name, ic) in enumerate(ics.items()):
            smoothed = ic.rolling(12, min_periods=6).mean().dropna()
            if smoothed.empty:
                continue
            colour = theme.series[i % len(theme.series)]
            ax.plot(smoothed.index, smoothed.to_numpy(), color=colour, lw=1.8, label=name)
            _direct_label(ax, smoothed, name, colour, theme)

        ax.axhline(0, color=theme.axis, lw=1.2)
        ax.set_title("Rolling 12-month mean information coefficient (rank IC vs next-month return)")
        ax.legend(loc="upper left", ncols=3)
        ax.margins(x=0.10)
        return _encode(fig)


def turnover_plot(cost_log: pd.DataFrame, theme: Theme) -> str:
    with plt.rc_context(rcparams(theme)):
        fig, ax = plt.subplots(figsize=(10, 2.8))
        series = cost_log.set_index("execution_date")["one_way_turnover"]
        ax.plot(series.index, series.to_numpy(), color=theme.series[0], lw=1.5)
        ax.axhline(series.mean(), color=theme.highlight, lw=1.3, ls="--")
        ax.annotate(
            f"mean {series.mean():.1%}",
            xy=(series.index[-1], series.mean()),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=theme.text_secondary,
        )
        _percent_axis(ax)
        ax.set_title("One-way turnover per rebalance")
        ax.margins(x=0.12)
        return _encode(fig)
