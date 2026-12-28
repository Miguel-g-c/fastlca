"""Bar charts as SVG files, one for a light page and one for a dark page.

The graphs of the integrations use this file too, one of them in a container that has only
Python: it imports nothing but the standard library, and nothing of this package.
"""

import math
from html import escape
from pathlib import Path
from typing import NamedTuple

FONT = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH, MARGIN = 880, 24
BAR, BAR_GAP, ROW_GAP = 9, 3, 11  # heights
LABEL = 52  # the width kept for the text at the end of a bar
CUT = 10  # of a bar that is longer than the axis: from its end to the cut


class Theme(NamedTuple):
    """The colors by their role. The strong ones have a contrast of 3 or more with the surface,
    and the soft ones of 2 or more."""

    surface: str
    text: str
    faint_text: str
    grid: str
    fastlca: str
    fastlca_soft: str
    other: str
    other_soft: str


# the surfaces are those of a light and of a dark page on GitHub
LIGHT = Theme(
    "#ffffff", "#1f2328", "#59636e", "#e4e7eb", "#1b64be", "#84b9f3", "#59636e", "#adb3ba"
)
DARK = Theme("#0d1117", "#e6edf3", "#9198a1", "#262c36", "#6aabf1", "#1b64be", "#b1bac4", "#565e69")


class Segment(NamedTuple):
    value: float
    color: str  # the name of a color of `Theme`


class Bar(NamedTuple):
    segments: tuple[Segment, ...]
    label: str


class Row(NamedTuple):
    name: str
    bars: tuple[Bar, ...]


class Panel(NamedTuple):
    title: str
    note: str
    rows: tuple[Row, ...]


class Figure(NamedTuple):
    title: str
    subtitle: str
    legend: tuple[tuple[tuple[str, ...], str], ...]  # the colors of an entry, and its text
    panels: tuple[Panel, ...]
    footer: tuple[str, ...]
    unit: str  # written after the numbers of the axis
    columns: int = 1
    limit: float | None = None  # where the axis ends. Longer bars are cut. None: at the longest


def write(figure: Figure, path: Path) -> list[Path]:
    """Writes `path` for a light page, and `<name>-dark.svg` beside it for a dark one."""
    dark = path.with_name(f"{path.stem}-dark{path.suffix}")
    for file, theme in ((path, LIGHT), (dark, DARK)):
        file.write_text(draw(figure, theme), encoding="utf-8")
    return [path, dark]


def draw(figure: Figure, theme: Theme) -> str:
    names = max(len(row.name) for panel in figure.panels for row in panel.rows)
    name_width = 8 * names + 12
    gutter = 36
    panel_width = (WIDTH - 2 * MARGIN - gutter * (figure.columns - 1)) / figure.columns
    plot_width = panel_width - name_width - LABEL
    longest = max(
        sum(segment.value for segment in bar.segments)
        for panel in figure.panels
        for row in panel.rows
        for bar in row.bars
    )
    step = _tick_step(figure.limit or longest)
    end = figure.limit or longest

    parts = [_text(MARGIN, 38, figure.title, theme.text, size=18, weight=600)]
    parts.append(_text(MARGIN, 59, figure.subtitle, theme.faint_text, size=13))
    x = float(MARGIN)
    for colors, text in figure.legend:
        for color in colors:
            parts.append(_rect(x, 76, 14, 9, getattr(theme, color)))
            x += 16
        parts.append(_text(x + 4, 85, text, theme.faint_text, size=12))
        x += 4 + 6.4 * len(text) + 20

    top = 108.0
    for first in range(0, len(figure.panels), figure.columns):
        line = figure.panels[first : first + figure.columns]
        for column, panel in enumerate(line):
            left = MARGIN + column * (panel_width + gutter)
            parts += _panel(panel, theme, left, top, name_width, plot_width, end, step, figure.unit)
        top += max(_height(panel) for panel in line) + 26
    for line in figure.footer:
        parts.append(_text(MARGIN, top + 2, line, theme.faint_text, size=11))
        top += 16
    height = round(top + 8)
    size = f'viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}"'
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img" font-family="{FONT}">',
            f"<title>{escape(f'{figure.title}. {figure.subtitle}')}</title>",
            f'<rect width="{WIDTH}" height="{height}" rx="8" fill="{theme.surface}"/>',
            *parts,
            "</svg>",
            "",
        ]
    )


def _tick_step(end: float) -> float:
    """1, 2 or 5 times a power of ten, for four to ten lines of the grid."""
    power = 10.0 ** math.floor(math.log10(end / 4))
    return power * max(m for m in (1, 2, 5) if m * power <= end / 4)


def _row_height(row: Row) -> int:
    return len(row.bars) * (BAR + BAR_GAP) - BAR_GAP + ROW_GAP


def _height(panel: Panel) -> int:
    return 26 + sum(map(_row_height, panel.rows)) + 14


def _panel(
    panel: Panel,
    theme: Theme,
    left: float,
    top: float,
    name_width: float,
    plot_width: float,
    end: float,
    step: float,
    unit: str,
) -> list[str]:
    zero, scale = left + name_width, plot_width / end
    bottom = top + _height(panel) - 14
    parts = [_text(left, top + 10, panel.title, theme.text, size=14, weight=600)]
    parts.append(
        _text(zero + plot_width + LABEL, top + 10, panel.note, theme.faint_text, 12, anchor="end")
    )
    for number in range(int(end / step + 1e-9) + 1):
        x = zero + number * step * scale
        parts.append(
            f'<path d="M{x:.1f} {top + 22:.1f}V{bottom:.1f}" stroke="{theme.grid}" fill="none"/>'
        )
        tick = f"{number * step:g}{unit}"
        parts.append(_text(x, bottom + 13, tick, theme.faint_text, 10, anchor="middle"))
    y = top + 22 + ROW_GAP / 2
    for row in panel.rows:
        middle = y + (_row_height(row) - ROW_GAP) / 2
        parts.append(_text(zero - 10, middle + 4, row.name, theme.text, 12, anchor="end"))
        for bar in row.bars:
            parts += _bar(bar, theme, zero, y, scale, plot_width)
            y += BAR + BAR_GAP
        y += ROW_GAP - BAR_GAP
    return parts


def _bar(bar: Bar, theme: Theme, zero: float, y: float, scale: float, width: float) -> list[str]:
    """The segments from left to right, the end of the last one rounded. A bar that is longer
    than the axis has a cut before its end."""
    parts, x = [], zero
    for place, segment in enumerate(bar.segments):
        length = min(segment.value * scale, zero + width - x)
        color = getattr(theme, segment.color)
        if place < len(bar.segments) - 1:
            # the gap of 2 between two segments is taken from the first
            parts.append(_rect(x, y, max(length - 2, 0), BAR, color))
        else:
            r = min(3, length)
            parts.append(
                f'<path d="M{x:.1f} {y:.1f}h{length - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}'
                f"v{BAR - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 {-r:.1f} {r:.1f}"
                f'h{r - length:.1f}z" fill="{color}"/>'
            )
        x += length
    if sum(segment.value for segment in bar.segments) * scale > width + 0.01:
        cut = zero + width - CUT
        parts.append(
            f'<path d="M{cut - 3:.1f} {y + BAR + 1:.1f}l4 {-BAR - 2}h4l-4 {BAR + 2}z" '
            f'fill="{theme.surface}"/>'
        )
    # an outline in the color of the surface keeps the lines of the grid off the number
    outline = f'<g stroke="{theme.surface}" stroke-width="3" stroke-linejoin="round" paint-order="stroke">'
    parts.append(outline + _text(x + 6, y + BAR - 1, bar.label, theme.text, 10.5) + "</g>")
    return parts


def _rect(x: float, y: float, width: float, height: float, color: str) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" fill="{color}"/>'


def _text(
    x: float, y: float, text: str, color: str, size: float, weight: int = 400, anchor: str = "start"
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size:g}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
    )
