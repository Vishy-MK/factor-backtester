"""Metrics and report generation."""

from reporting.metrics import (
    annual_table,
    annualised_return,
    annualised_volatility,
    drawdown_detail,
    drawdown_series,
    max_drawdown,
    rolling_sharpe,
    rolling_volatility,
    sharpe,
    subperiod_sharpe,
    summarise,
)
from reporting.report import ReportData, SleeveResult, render_html, write_report, write_summary_json
from reporting.theme import DARK, LIGHT, Theme

__all__ = [
    "DARK",
    "LIGHT",
    "ReportData",
    "SleeveResult",
    "Theme",
    "annual_table",
    "annualised_return",
    "annualised_volatility",
    "drawdown_detail",
    "drawdown_series",
    "max_drawdown",
    "render_html",
    "rolling_sharpe",
    "rolling_volatility",
    "sharpe",
    "subperiod_sharpe",
    "summarise",
    "write_report",
    "write_summary_json",
]
