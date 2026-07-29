"""Self-contained HTML research report.

One file, no external assets, no server: images are inlined as base64 and the
CSS is embedded, so the report can be emailed, checked into a repo, or opened
from disk in fifteen years and still render.

Every figure is emitted twice - light surface and dark - and CSS picks based on
the reader's preference, with a toggle that overrides it in both directions.
Every figure is also backed by a table, which is the accessibility relief for
readers who cannot rely on the colour channel.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reporting import charts
from reporting.theme import DARK, LIGHT, Theme


@dataclass
class SleeveResult:
    """Everything the report knows about one strategy sleeve."""

    name: str
    net_returns: pd.Series
    gross_returns: pd.Series
    metrics: dict
    cost_summary: dict
    bootstrap: Any = None
    permutation: Any = None
    attribution: Any = None
    decomposition: dict = field(default_factory=dict)
    cost_log: pd.DataFrame | None = None


@dataclass
class ReportData:
    """The complete input to the report renderer."""

    sleeves: dict[str, SleeveResult]
    headline: str
    benchmark: pd.Series
    benchmark_metrics: dict
    config: dict
    data_notes: dict
    annual_table: pd.DataFrame
    correlations: pd.DataFrame | None = None
    ics: dict[str, pd.Series] = field(default_factory=dict)
    subperiods: pd.DataFrame | None = None


# --------------------------------------------------------------------------- #
# Small HTML helpers
# --------------------------------------------------------------------------- #
def _esc(value) -> str:
    return html.escape(str(value))


def _pct(value, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "&mdash;"
    return f"{value * 100:.{decimals}f}%"


def _num(value, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "&mdash;"
    return f"{value:.{decimals}f}"


def _figure(light_png: str, dark_png: str, caption: str) -> str:
    alt = _esc(caption)
    return f"""
    <figure class="fig">
      <img class="only-light" src="data:image/png;base64,{light_png}" alt="{alt}">
      <img class="only-dark" src="data:image/png;base64,{dark_png}" alt="{alt}">
      <figcaption>{alt}</figcaption>
    </figure>"""


def _table(frame: pd.DataFrame, formatters: dict | None = None, index_label: str = "") -> str:
    formatters = formatters or {}
    head = "".join(f"<th>{_esc(c)}</th>" for c in frame.columns)
    rows = []
    for idx, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            fmt = formatters.get(col)
            cells.append(f"<td>{fmt(row[col]) if fmt else _esc(row[col])}</td>")
        rows.append(f"<tr><th scope='row'>{_esc(idx)}</th>{''.join(cells)}</tr>")
    return (
        f"<table><thead><tr><th>{_esc(index_label)}</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _stat_tile(label: str, value: str, note: str = "", tone: str = "") -> str:
    tone_class = f" tone-{tone}" if tone else ""
    note_html = f"<div class='tile-note'>{_esc(note)}</div>" if note else ""
    return (
        f"<div class='tile{tone_class}'><div class='tile-label'>{_esc(label)}</div>"
        f"<div class='tile-value'>{value}</div>{note_html}</div>"
    )


CSS = """
/* Theme tokens live on :root, not on the .viz-root wrapper. Custom properties
   inherit downwards only, so tokens declared on a descendant of <body> are
   invisible to `body { background: var(--page) }` and the page plane never
   resolves. */
:root{
  color-scheme:light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e;
  --muted:#898781; --grid:#e1e0d9; --rule:rgba(11,11,11,.10);
  --good:#006300; --bad:#d03b3b; --accent:#2a78d6;
}
@media (prefers-color-scheme:dark){
  /* The :not() guard lets an explicit light stamp beat an OS dark preference. */
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7;
    --muted:#898781; --grid:#2c2c2a; --rule:rgba(255,255,255,.10);
    --good:#0ca30c; --bad:#d03b3b; --accent:#3987e5;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --rule:rgba(255,255,255,.10);
  --good:#0ca30c; --bad:#d03b3b; --accent:#3987e5;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
  font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
/* Surface-matched figures. These selectors carry an element qualifier because
   `.fig img { display:block }` below would otherwise out-specify a bare
   `.only-dark { display:none }` and both variants would render. */
img.only-dark{display:none}
img.only-light{display:block}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]) img.only-light{display:none}
  :root:not([data-theme="light"]) img.only-dark{display:block}
}
:root[data-theme="dark"] img.only-light{display:none}
:root[data-theme="dark"] img.only-dark{display:block}

.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
header.masthead{display:flex;justify-content:space-between;align-items:flex-start;
  gap:16px;flex-wrap:wrap;border-bottom:1px solid var(--rule);padding-bottom:20px;margin-bottom:28px}
h1{font-size:26px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:19px;margin:44px 0 6px;letter-spacing:-.01em}
h3{font-size:15px;margin:28px 0 6px;color:var(--ink-2);text-transform:uppercase;
  letter-spacing:.07em;font-weight:600}
p{margin:10px 0;max-width:78ch;color:var(--ink-2)}
p.lede{color:var(--ink);font-size:16px}
.sub{color:var(--muted);font-size:13px;margin:0}
button.toggle{background:var(--surface);color:var(--ink-2);border:1px solid var(--rule);
  border-radius:8px;padding:7px 12px;font:inherit;font-size:13px;cursor:pointer}
button.toggle:hover{border-color:var(--muted)}

.verdict{background:var(--surface);border:1px solid var(--rule);border-left:3px solid var(--accent);
  border-radius:10px;padding:18px 20px;margin:22px 0}
.verdict.pass{border-left-color:var(--good)}
.verdict.fail{border-left-color:var(--bad)}
.verdict h2{margin:0 0 8px;font-size:17px}
.verdict p{margin:8px 0;color:var(--ink)}

.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:14px 16px}
.tile-label{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}
.tile-value{font-size:26px;line-height:1.2;margin-top:4px;color:var(--ink)}
.tile-note{font-size:12px;color:var(--muted);margin-top:2px}
.tone-good .tile-value{color:var(--good)}
.tone-bad .tile-value{color:var(--bad)}

.fig{margin:22px 0;background:var(--surface);border:1px solid var(--rule);
  border-radius:10px;padding:14px;overflow-x:auto}
.fig img{max-width:100%;height:auto;margin:0 auto}
figcaption{font-size:12px;color:var(--muted);margin-top:10px;text-align:center}

.scroll{overflow-x:auto;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px;
  font-variant-numeric:tabular-nums;background:var(--surface)}
th,td{padding:8px 12px;text-align:right;border-bottom:1px solid var(--rule);white-space:nowrap}
thead th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;
  letter-spacing:.06em;text-align:right}
th:first-child,td:first-child,tbody th{text-align:left;font-weight:500;color:var(--ink)}
tbody tr:hover{background:color-mix(in srgb,var(--accent) 6%,transparent)}

.note{background:var(--surface);border:1px solid var(--rule);border-radius:10px;
  padding:14px 18px;margin:18px 0}
.note h3{margin-top:0}
ul{color:var(--ink-2);max-width:78ch}
li{margin:5px 0}
code{font-family:ui-monospace,"Cascadia Code",Consolas,monospace;font-size:.9em;
  background:color-mix(in srgb,var(--muted) 16%,transparent);padding:1px 5px;border-radius:4px}
details{margin:16px 0;background:var(--surface);border:1px solid var(--rule);
  border-radius:10px;padding:12px 16px}
summary{cursor:pointer;color:var(--ink-2);font-weight:600;font-size:14px}
pre{overflow-x:auto;font-size:12px;color:var(--ink-2)}
footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--rule);
  color:var(--muted);font-size:12.5px}
"""

TOGGLE_JS = """
(function(){
  var root=document.documentElement, btn=document.getElementById('theme-toggle');
  if(!btn) return;
  btn.addEventListener('click',function(){
    var dark=window.matchMedia('(prefers-color-scheme: dark)').matches;
    var current=root.getAttribute('data-theme')||(dark?'dark':'light');
    root.setAttribute('data-theme',current==='dark'?'light':'dark');
  });
})();
"""


def _verdict_block(data: ReportData) -> str:
    """The honest headline: does the strategy clear its own null, or not?"""
    sleeve = data.sleeves[data.headline]
    perm = sleeve.permutation
    boot = sleeve.bootstrap
    decomp = sleeve.decomposition

    if perm is None:
        return ""

    significant = perm.p_value < 0.05
    tone = "pass" if significant else "fail"
    p95 = float(pd.Series(perm.null_distribution).quantile(0.95))
    observed = sleeve.metrics["sharpe"]

    # These are two distinct claims and must not be conflated: sitting above the
    # 95th percentile of the null is about position, p < 0.05 is about evidence.
    # With few permutations a result can do the former and not the latter.
    position = (
        f"It sits above the 95th percentile of that null ({_num(p95)})"
        if perm.observed > p95
        else f"It sits below the 95th percentile of that null ({_num(p95)})"
    )
    headline = (
        f"Under a null where the signal is shuffled but everything else is held fixed, "
        f"a signal-free version of this strategy earned a mean Sharpe of "
        f"{_num(perm.null_mean)}. The {_esc(data.headline)} sleeve's net Sharpe is "
        f"{_num(observed)}. {position}, and {perm.n_at_least_as_extreme} of "
        f"{perm.n_valid} shuffled draws matched or beat it, giving "
        f"p = {_num(perm.p_value, 3)} &mdash; "
        f"{'significant' if significant else '<strong>not</strong> significant'} "
        f"at the 5% level."
    )

    lines = [f"<p>{headline}</p>"]
    if perm.n_valid < 200:
        lines.append(
            f"<p class='sub'>Note: with {perm.n_valid} permutations the smallest resolvable "
            f"p-value is {_num(perm.p_value_floor, 3)}. Re-run with more draws before reading "
            f"much into a borderline result.</p>"
        )
    if boot is not None:
        lines.append(
            f"<p>Block-bootstrap {int(boot.confidence * 100)}% confidence interval on the "
            f"Sharpe: [{_num(boot.lower)}, {_num(boot.upper)}]. That interval "
            f"{'excludes' if boot.excludes_zero else 'includes'} zero &mdash; but note that "
            f"clearing zero is a much weaker bar than clearing the permutation null, because a "
            f"long-only equity portfolio earns the market's risk premium whatever it holds.</p>"
        )
    if decomp:
        share = decomp.get("share_explained_by_market")
        lines.append(
            f"<p>Market attribution: beta {_num(decomp.get('beta'))}, annualised alpha "
            f"{_pct(decomp.get('alpha_component'))} (HAC t = {_num(decomp.get('alpha_tstat'))}). "
            f"Roughly {_pct(share, 0) if share is not None else '&mdash;'} of the strategy's "
            f"return is explained by simply being long the market.</p>"
        )

    return f"<div class='verdict {tone}'><h2>Verdict</h2>{''.join(lines)}</div>"


def _tiles(data: ReportData) -> str:
    sleeve = data.sleeves[data.headline]
    m = sleeve.metrics
    costs = sleeve.cost_summary
    gross_sharpe = (
        sleeve.gross_returns.mean() / sleeve.gross_returns.std(ddof=1) * (252**0.5)
        if not sleeve.gross_returns.empty
        else float("nan")
    )
    erosion = gross_sharpe - m["sharpe"]

    tiles = [
        _stat_tile("Net Sharpe", _num(m["sharpe"]), f"gross {_num(gross_sharpe)}"),
        _stat_tile("Sharpe lost to costs", _num(erosion), "gross minus net"),
        _stat_tile("Annualised return", _pct(m["annualised_return"], 1), "net of costs"),
        _stat_tile("Annualised vol", _pct(m["annualised_volatility"], 1)),
        _stat_tile(
            "Max drawdown",
            _pct(m["max_drawdown"], 1),
            f"{m.get('drawdown_recovery_days') or 'not yet'} days to recover"
            if m.get("drawdown_recovery_days")
            else "never recovered",
            tone="bad",
        ),
        _stat_tile(
            "Annual turnover",
            _pct(costs.get("annualised_turnover"), 0),
            "one-way",
        ),
        _stat_tile("Cost drag", _pct(costs.get("annualised_cost_drag"), 2), "per year"),
        _stat_tile("Benchmark Sharpe", _num(data.benchmark_metrics["sharpe"]), "buy & hold"),
    ]
    return f"<div class='tiles'>{''.join(tiles)}</div>"


def _sleeve_table(data: ReportData) -> str:
    rows = {}
    for name, sleeve in data.sleeves.items():
        m = sleeve.metrics
        rows[name] = {
            "Net Sharpe": m["sharpe"],
            "Ann. return": m["annualised_return"],
            "Ann. vol": m["annualised_volatility"],
            "Max DD": m["max_drawdown"],
            "Sortino": m["sortino"],
            "Turnover": sleeve.cost_summary.get("annualised_turnover"),
            "Cost drag": sleeve.cost_summary.get("annualised_cost_drag"),
            "Perm. p": sleeve.permutation.p_value if sleeve.permutation else None,
            "Boot CI low": sleeve.bootstrap.lower if sleeve.bootstrap else None,
            "Boot CI high": sleeve.bootstrap.upper if sleeve.bootstrap else None,
        }
    bench = data.benchmark_metrics
    rows["Benchmark (buy & hold)"] = {
        "Net Sharpe": bench["sharpe"],
        "Ann. return": bench["annualised_return"],
        "Ann. vol": bench["annualised_volatility"],
        "Max DD": bench["max_drawdown"],
        "Sortino": bench["sortino"],
        "Turnover": 0.0,
        "Cost drag": 0.0,
        "Perm. p": np.nan,
        "Boot CI low": np.nan,
        "Boot CI high": np.nan,
    }
    frame = pd.DataFrame(rows).T

    formatters = {
        "Net Sharpe": lambda v: _num(v),
        "Ann. return": lambda v: _pct(v, 1),
        "Ann. vol": lambda v: _pct(v, 1),
        "Max DD": lambda v: _pct(v, 1),
        "Sortino": lambda v: _num(v),
        "Turnover": lambda v: _pct(v, 0),
        "Cost drag": lambda v: _pct(v, 2),
        "Perm. p": lambda v: _num(v, 3),
        "Boot CI low": lambda v: _num(v),
        "Boot CI high": lambda v: _num(v),
    }
    return f"<div class='scroll'>{_table(frame, formatters, 'Sleeve')}</div>"


def _statistics_table(data: ReportData) -> str:
    rows = {}
    for name, sleeve in data.sleeves.items():
        perm, boot = sleeve.permutation, sleeve.bootstrap
        attribution = sleeve.attribution
        rows[name] = {
            "Observed Sharpe": sleeve.metrics["sharpe"],
            "Null mean": perm.null_mean if perm else None,
            "Null 95th pct": (
                float(pd.Series(perm.null_distribution).quantile(0.95)) if perm else None
            ),
            "Percentile in null": perm.percentile if perm else None,
            "Permutation p": perm.p_value if perm else None,
            "Bootstrap SE": boot.standard_error if boot else None,
            "CAPM alpha (ann.)": (
                attribution.alpha_annualised if attribution is not None else None
            ),
            "Alpha t (HAC)": attribution.alpha_tstat if attribution is not None else None,
            "Market beta": (
                float(attribution.betas.iloc[0]) if attribution is not None else None
            ),
        }
    frame = pd.DataFrame(rows).T
    formatters = {
        "Observed Sharpe": lambda v: _num(v),
        "Null mean": lambda v: _num(v),
        "Null 95th pct": lambda v: _num(v),
        "Percentile in null": lambda v: _num(v, 1),
        "Permutation p": lambda v: _num(v, 3),
        "Bootstrap SE": lambda v: _num(v, 3),
        "CAPM alpha (ann.)": lambda v: _pct(v, 2),
        "Alpha t (HAC)": lambda v: _num(v),
        "Market beta": lambda v: _num(v),
    }
    return f"<div class='scroll'>{_table(frame, formatters, 'Sleeve')}</div>"


def _cost_table(data: ReportData) -> str:
    rows = {}
    for name, sleeve in data.sleeves.items():
        c = sleeve.cost_summary
        gross = sleeve.gross_returns
        gross_sharpe = gross.mean() / gross.std(ddof=1) * (252**0.5)
        rows[name] = {
            "Gross Sharpe": gross_sharpe,
            "Net Sharpe": sleeve.metrics["sharpe"],
            "Sharpe lost": gross_sharpe - sleeve.metrics["sharpe"],
            "Turnover (ann., 1-way)": c.get("annualised_turnover"),
            "Cost drag (ann.)": c.get("annualised_cost_drag"),
            "Realised cost (bps of traded)": c.get("avg_cost_bps_of_traded"),
            "Spread share": c.get("spread_share"),
            "Impact share": c.get("impact_share"),
        }
    frame = pd.DataFrame(rows).T
    formatters = {
        "Gross Sharpe": lambda v: _num(v),
        "Net Sharpe": lambda v: _num(v),
        "Sharpe lost": lambda v: _num(v, 3),
        "Turnover (ann., 1-way)": lambda v: _pct(v, 0),
        "Cost drag (ann.)": lambda v: _pct(v, 2),
        "Realised cost (bps of traded)": lambda v: _num(v, 1),
        "Spread share": lambda v: _pct(v, 0),
        "Impact share": lambda v: _pct(v, 0),
    }
    return f"<div class='scroll'>{_table(frame, formatters, 'Sleeve')}</div>"


def _both(fn, *args, **kwargs) -> tuple[str, str]:
    """Render a figure on both surfaces."""
    return fn(*args, theme=LIGHT, **kwargs), fn(*args, theme=DARK, **kwargs)


def _figure_for(fn, caption: str, *args, **kwargs) -> str:
    light, dark = _both(fn, *args, **kwargs)
    return _figure(light, dark, caption)


def render_html(data: ReportData) -> str:
    sleeve = data.sleeves[data.headline]
    net_by_sleeve = {name: s.net_returns for name, s in data.sleeves.items()}

    parts: list[str] = []
    parts.append(
        f"""<div class="viz-root"><div class="wrap">
    <header class="masthead">
      <div>
        <h1>Systematic factor backtest &mdash; research report</h1>
        <p class="sub">{_esc(sleeve.metrics['start'])} to {_esc(sleeve.metrics['end'])}
        &middot; {_esc(data.data_notes.get('n_tickers', '?'))} names
        &middot; generated {datetime.now():%Y-%m-%d %H:%M}</p>
      </div>
      <button class="toggle" id="theme-toggle" type="button">Toggle theme</button>
    </header>"""
    )

    parts.append(
        "<p class='lede'>Every number below is net of modelled transaction costs and is "
        "produced by a point-in-time pipeline: signals are computed on the close of the "
        "decision date and executed at the next day's open, and fundamental data is joined "
        "on the date it was published rather than the period it describes.</p>"
    )

    parts.append(_verdict_block(data))
    parts.append(f"<h2>Headline &mdash; {_esc(data.headline)} sleeve</h2>")
    parts.append(_tiles(data))

    parts.append("<h2>Performance</h2>")
    parts.append(
        _figure_for(
            charts.cumulative_returns,
            "Cumulative net-of-cost growth for each factor sleeve against buy-and-hold.",
            net_by_sleeve,
            data.benchmark,
        )
    )
    parts.append(_sleeve_table(data))
    parts.append(
        _figure_for(
            charts.drawdown,
            "Drawdown from running peak. The headline sleeve is shaded.",
            {data.headline: sleeve.net_returns, "Benchmark": data.benchmark},
        )
    )
    parts.append(
        _figure_for(
            charts.rolling_sharpe,
            "Rolling 12-month Sharpe. A full-sample number hides how unevenly an edge arrives.",
            sleeve.net_returns,
        )
    )

    parts.append("<h2>Transaction costs</h2>")
    parts.append(
        "<p>Costs are charged on two-way traded notional at each rebalance and comprise "
        "commission, half-spread, and a square-root market-impact term driven by "
        "participation in average daily volume. Turnover below is quoted one-way, the "
        "usual convention.</p>"
    )
    parts.append(
        _figure_for(
            charts.gross_vs_net,
            "What frictions take off the table for the headline sleeve.",
            sleeve.gross_returns,
            sleeve.net_returns,
        )
    )
    parts.append(_cost_table(data))
    if sleeve.cost_log is not None and not sleeve.cost_log.empty:
        parts.append(
            _figure_for(
                charts.turnover_plot,
                "One-way turnover per rebalance, with the sample mean marked.",
                sleeve.cost_log,
            )
        )

    parts.append("<h2>Is the edge real?</h2>")
    parts.append(
        "<p>Two different questions, two different tests. The bootstrap asks how uncertain "
        "this Sharpe estimate is given the return series. The permutation test asks the "
        "harder question: could a signal carrying no information have produced it? The "
        "second is the one that matters, because a long-only equity portfolio built on "
        "random ranks still earns the equity risk premium.</p>"
    )
    if sleeve.permutation is not None:
        parts.append(
            _figure_for(
                charts.permutation_distribution,
                "Null distribution of Sharpe ratios from randomly shuffled signals, with the "
                "observed strategy marked. Both quantities on one scale, no p-value on trust.",
                sleeve.permutation,
            )
        )
    if sleeve.bootstrap is not None:
        parts.append(
            _figure_for(
                charts.bootstrap_distribution,
                "Circular block-bootstrap distribution of the annualised Sharpe.",
                sleeve.bootstrap,
            )
        )
    parts.append(_statistics_table(data))

    if data.ics:
        parts.append("<h2>Signal quality</h2>")
        parts.append(
            "<p>The information coefficient is the rank correlation between a factor score "
            "and the return that followed it. It measures the signal directly, independent of "
            "portfolio construction: a strategy with a strong Sharpe but a zero IC is being "
            "carried by something other than its signal.</p>"
        )
        parts.append(
            _figure_for(
                charts.information_coefficient_plot,
                "Rolling 12-month mean rank IC against the following month's return.",
                data.ics,
            )
        )

    if data.correlations is not None and len(data.correlations) > 1:
        parts.append("<h2>Are the sleeves distinct?</h2>")
        parts.append(
            _figure_for(
                charts.correlation_heatmap,
                "Daily net return correlation. Highly correlated sleeves are one bet, not three.",
                data.correlations,
            )
        )

    parts.append("<h2>Year by year</h2>")
    parts.append(
        _figure_for(
            charts.annual_bars,
            "Calendar-year net returns against the benchmark.",
            data.annual_table,
        )
    )
    annual_fmt = {
        c: (lambda v: _pct(v, 1))
        for c in ("return", "benchmark_return", "excess", "volatility", "max_drawdown")
        if c in data.annual_table.columns
    }
    annual_fmt["sharpe"] = lambda v: _num(v)
    annual_fmt["n_days"] = lambda v: _esc(int(v))
    parts.append(f"<div class='scroll'>{_table(data.annual_table, annual_fmt, 'Year')}</div>")

    if data.subperiods is not None and not data.subperiods.empty:
        parts.append("<h3>Stability across sub-periods</h3>")
        parts.append(
            "<p>An edge that is real should appear, with varying strength, in most slices "
            "of the sample. One slice carrying everything is the signature of a single "
            "regime rather than a persistent effect.</p>"
        )
        sub_fmt = {
            "return": lambda v: _pct(v, 1),
            "volatility": lambda v: _pct(v, 1),
            "sharpe": lambda v: _num(v),
            "start": _esc,
            "end": _esc,
        }
        parts.append(f"<div class='scroll'>{_table(data.subperiods, sub_fmt, 'Period')}</div>")

    parts.append("<h2>What this study does not establish</h2>")
    notes = data.data_notes
    parts.append(
        f"""<div class="note"><ul>
      <li><strong>Survivorship bias.</strong> The universe is a static present-day list of
      liquid US names, so companies that were liquid earlier but have since been acquired or
      delisted are absent. {_esc(notes.get('failed_note', ''))} This biases every result
      upwards by an amount this study cannot measure.</li>
      <li><strong>Value is the weakest leg.</strong> {_esc(notes.get('value_note', ''))}</li>
      <li><strong>Long-only.</strong> Top-decile long portfolios inherit the market's risk
      premium, which is why the permutation test rather than the bootstrap is the honest
      significance bar here. A long-short construction would isolate the factor, but modelling
      borrow cost and hard-to-borrow constraints properly is a separate subsystem.</li>
      <li><strong>One universe, one country, one sample.</strong> No cross-country or
      cross-asset replication, which is the strongest available evidence that a factor is
      not a data-mining artefact.</li>
      <li><strong>Costs are modelled, not measured.</strong> The impact term is a
      calibrated square-root law, not fills from a real broker.</li>
    </ul></div>"""
    )

    parts.append(
        f"""<details><summary>Full run configuration</summary>
    <pre>{_esc(json.dumps(data.config, indent=2, default=str))}</pre></details>"""
    )

    parts.append(
        """<footer>Generated by the factor-backtester research pipeline.
    Reproduce with <code>python scripts/run_pipeline.py</code>.</footer>"""
    )
    parts.append("</div></div>")

    body = "\n".join(parts)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Systematic factor backtest &mdash; research report</title>
<style>{CSS}</style>
</head>
<body>
{body}
<script>{TOGGLE_JS}</script>
</body>
</html>"""


def write_report(data: ReportData, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(data), encoding="utf-8")
    return path


def write_summary_json(data: ReportData, path: str | Path) -> Path:
    """Machine-readable twin of the report, for the API and for diffing runs."""
    payload = {
        "generated_at": datetime.now().isoformat(),
        "config": data.config,
        "data_notes": data.data_notes,
        "benchmark": data.benchmark_metrics,
        "sleeves": {
            name: {
                "metrics": sleeve.metrics,
                "costs": sleeve.cost_summary,
                "bootstrap": sleeve.bootstrap.summary() if sleeve.bootstrap else None,
                "permutation": sleeve.permutation.summary() if sleeve.permutation else None,
                "attribution": (
                    sleeve.attribution.summary() if sleeve.attribution is not None else None
                ),
                "decomposition": sleeve.decomposition,
            }
            for name, sleeve in data.sleeves.items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
