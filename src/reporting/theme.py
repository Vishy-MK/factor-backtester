"""Chart theme: a validated categorical palette, stepped for light and dark.

The slot order and the individual steps are not a matter of taste - they were
checked with a colour-vision-deficiency validator so that adjacent series stay
distinguishable for protan/deutan/tritan readers as well as for normal vision.
Two consequences are baked into the plotting code rather than left to discipline:

* Every multi-series line chart carries BOTH a legend and direct end-of-line
  labels, so series identity is never carried by colour alone.
* Every figure has a corresponding table in the HTML report, which is the
  required relief for the two light-mode hues that sit below 3:1 contrast.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    page: str
    text_primary: str
    text_secondary: str
    muted: str
    grid: str
    axis: str
    series: tuple[str, ...]
    highlight: str  # observed-value markers on distribution plots
    fill: str  # histogram / area fill
    fill_edge: str
    positive: str
    negative: str
    benchmark: str = field(default="#898781")


LIGHT = Theme(
    name="light",
    surface="#fcfcfb",
    page="#f9f9f7",
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#008300", "#e87ba4", "#eda100"),
    highlight="#e34948",
    fill="#9ec5f4",
    fill_edge="#2a78d6",
    positive="#006300",
    negative="#d03b3b",
)

DARK = Theme(
    name="dark",
    surface="#1a1a19",
    page="#0d0d0d",
    text_primary="#ffffff",
    text_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#008300", "#d55181", "#c98500"),
    highlight="#e66767",
    fill="#1c5cab",
    fill_edge="#3987e5",
    positive="#0ca30c",
    negative="#d03b3b",
)

THEMES = {"light": LIGHT, "dark": DARK}


def rcparams(theme: Theme) -> dict:
    """Matplotlib settings that make the chrome recessive and the data loud."""
    return {
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "axes.edgecolor": theme.axis,
        "axes.labelcolor": theme.text_secondary,
        "axes.titlecolor": theme.text_primary,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "grid.color": theme.grid,
        "grid.linewidth": 0.8,
        "text.color": theme.text_primary,
        "xtick.color": theme.muted,
        "ytick.color": theme.muted,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "figure.dpi": 110,
    }
