"""Render the four chart types to PNG. Depends only on config/errors/contracts.

Design follows the dataviz skill, adapted to static images:
  * thin marks (2px lines, bars <= 24px thick, 4px rounded data-end, square baseline end),
  * 2px surface gaps instead of borders, 8px markers with a 2px surface ring,
  * hairline solid grid, text in text tokens (never the series color),
  * categorical colors in fixed slot order (validated with the skill's validator);
    "Other" is neutral gray, and a single series uses one color for every bar,
  * direct labels are selective; the donut legend lists name, amount and share
    (it doubles as the table view for the low-contrast slots).

All sizes are in CSS px (96 dpi) and scaled to the render DPI. Only the OO Figure
API is used, so concurrent requests share no pyplot state. Files are written
atomically (temp file, then rename); a failed render leaves nothing behind.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

from matplotlib import font_manager, rcParams
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .contracts import GroupValue, IncomeExpenseRow, MonthValue
from .errors import ChartRenderError

CHART_VERSION = "1"  # bump when the look changes so cached file names change

DPI = 150
CSS = DPI / 96  # device pixels per CSS pixel


def pt(css_px: float) -> float:
    """CSS px to points (matplotlib line widths and marker sizes)."""
    return css_px * 0.75


# --- tokens (reference palette, light surface; see AGENT_PLAN.md) -----------
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE, GREEN, RED = SERIES[0], SERIES[1], SERIES[5], SERIES[7]
OTHER_GRAY = "#9c9c9c"
MAX_DONUT_SLOTS = len(SERIES)
MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _pick_font() -> str:
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "Arial"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


rcParams["font.family"] = _pick_font()


# --- helpers -----------------------------------------------------------------
def money(v: float) -> str:
    v = round(v)
    return f"-${abs(v):,}" if v < 0 else f"${v:,}"


def pretty_name(key: str) -> str:
    return key if key == "Other" else key.replace("_", " ").capitalize()


def _safe(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ChartRenderError:
            raise
        except Exception as e:  # any drawing failure becomes one typed error
            raise ChartRenderError(f"{fn.__name__} failed ({type(e).__name__})") from e

    return wrapper


def _fig(w_in: float = 8.0, h_in: float = 4.5) -> Figure:
    return Figure(figsize=(w_in, h_in), dpi=DPI, facecolor=SURFACE)


def _css_size(fig: Figure) -> tuple[float, float]:
    w, h = fig.get_size_inches()
    return w * 96, h * 96


def _rect(fig: Figure, left: float, bottom: float, right: float, top: float) -> list[float]:
    """Axes rectangle from CSS-px margins."""
    W, H = _css_size(fig)
    return [left / W, bottom / H, (W - left - right) / W, (H - bottom - top) / H]


def _axes_px(fig: Figure, rect: list[float]) -> tuple[float, float]:
    w, h = fig.get_size_inches()
    return w * DPI * rect[2], h * DPI * rect[3]


def _header(fig: Figure, title: str, subtitle: str) -> None:
    W, H = _css_size(fig)
    fig.text(24 / W, 1 - 30 / H, title, fontsize=15, color=INK, weight="semibold", ha="left", va="center")
    fig.text(24 / W, 1 - 54 / H, subtitle, fontsize=10, color=INK2, ha="left", va="center")


def _legend(fig: Figure, handles, labels) -> None:
    W, H = _css_size(fig)
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(24 / W, 1 - 72 / H), ncol=len(handles),
        frameon=False, fontsize=9.5, labelcolor=INK2, handlelength=1.8, columnspacing=1.8,
        handletextpad=0.6, borderaxespad=0,
    )


def _style(ax, *, grid_y: bool = True, baseline: bool = True) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(baseline)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(pt(1))
    ax.tick_params(axis="both", length=0, labelsize=9, labelcolor=INK2, pad=6)
    ax.set_facecolor(SURFACE)
    if grid_y:
        ax.yaxis.grid(True, color=GRID, linewidth=pt(1), linestyle="-")
        ax.set_axisbelow(True)


def _money_axis(ax, top: float) -> None:
    compact = top >= 10_000

    def fmt(v, _):
        s = f"${abs(v) / 1000:g}K" if compact else f"${abs(v):,.0f}"
        return f"-{s}" if v < 0 else s

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))


def _month_labels(months: list[str], partial_last: bool = False) -> list[str]:
    out = []
    for i, m in enumerate(months):
        year, mo = int(m[:4]), int(m[5:])
        name = MONTH_ABBR[mo - 1] + ("*" if partial_last and i == len(months) - 1 else "")
        out.append(f"{name}\n{year}" if i == 0 or mo == 1 else name)
    return out


def _rounded_column(ax, x, width, value, color, sx, sy, r_css=4.0):
    """Vertical bar from 0 up: 4px rounded top, square at the baseline."""
    if value <= 0:
        return
    r_px = min(r_css * CSS, width * sx / 2, value * sy)
    rx, ry = r_px / sx, r_px / sy
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, 0), width, value, boxstyle=f"round,pad=0,rounding_size={rx}",
        mutation_aspect=ry / rx, fc=color, ec="none", lw=0, zorder=2))
    ax.add_patch(Rectangle((x - width / 2, 0), width, ry, fc=color, ec="none", lw=0, zorder=2))


def _rounded_row(ax, y, thickness, value, color, sx, sy, r_css=4.0):
    """Horizontal bar from 0 right: 4px rounded tip, square at the baseline."""
    if value <= 0:
        return
    r_px = min(r_css * CSS, thickness * sy / 2, value * sx)
    rx, ry = r_px / sx, r_px / sy
    ax.add_patch(FancyBboxPatch(
        (0, y - thickness / 2), value, thickness, boxstyle=f"round,pad=0,rounding_size={rx}",
        mutation_aspect=ry / rx, fc=color, ec="none", lw=0, zorder=2))
    ax.add_patch(Rectangle((0, y - thickness / 2), rx, thickness, fc=color, ec="none", lw=0, zorder=2))


def _line(ax, xs, ys, color, *, markers=True):
    ax.plot(
        xs, ys, color=color, linewidth=pt(2), solid_capstyle="round", solid_joinstyle="round", zorder=3,
        marker="o" if markers else None, markersize=pt(8), markerfacecolor=color,
        markeredgecolor=SURFACE, markeredgewidth=pt(2),
    )


def save_png(fig: Figure, path: Path) -> None:
    """Atomic write: temp file in the same folder, then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        fig.savefig(tmp, format="png", dpi=DPI, facecolor=SURFACE)
        os.replace(tmp, path)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise ChartRenderError(f"save failed ({type(e).__name__})") from e


# --- 1. monthly spending trend ----------------------------------------------
@_safe
def render_trend(
    path: Path,
    points: list[MonthValue],
    rolling: list[float | None],
    *,
    title: str,
    subtitle: str,
    partial_last: bool = False,
) -> None:
    n = len(points)
    fig = _fig()
    rect = _rect(fig, left=62, bottom=52 if partial_last else 44, right=130, top=118)
    ax = fig.add_axes(rect)
    ys = [p.value for p in points]
    has_avg = any(r is not None for r in rolling)
    top = max(ys + [r for r in rolling if r is not None] + [1]) * 1.15
    ax.set_xlim(-0.4, n - 1 + 0.4)
    ax.set_ylim(0, top)
    sy = _axes_px(fig, rect)[1] / top  # device px per dollar

    _style(ax)
    _money_axis(ax, top)
    ax.set_xticks(range(n))
    ax.set_xticklabels(_month_labels([p.month for p in points], partial_last))

    if has_avg:
        _line(ax, range(n), [math.nan if r is None else r for r in rolling], ORANGE, markers=False)
    _line(ax, range(n), ys, BLUE)

    labels = [(ys[-1], f"Monthly spend {money(ys[-1])}")]
    if has_avg and rolling[-1] is not None:
        labels.append((rolling[-1], f"3-mo avg {money(rolling[-1])}"))
    close = len(labels) == 2 and abs(labels[0][0] - labels[1][0]) * sy < 18 * CSS
    for i, (y, text) in enumerate(labels):
        va = "center"
        if close:
            va = "bottom" if y >= labels[1 - i][0] else "top"
        ax.annotate(text, (n - 1, y), xytext=(10, 0), textcoords="offset points",
                    ha="left", va=va, fontsize=9.5, color=INK)

    peak = max(range(n), key=lambda i: ys[i])
    if n >= 4 and peak != n - 1 and ys[peak] > 0:
        ax.annotate(f"Peak {money(ys[peak])}", (peak, ys[peak]), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK2)

    handles, names = [Line2D([0], [0], color=BLUE, lw=pt(2), marker="o", ms=pt(8), mec=SURFACE)], ["Monthly spend"]
    if has_avg:
        handles.append(Line2D([0], [0], color=ORANGE, lw=pt(2)))
        names.append("3-month rolling average")
    _header(fig, title, subtitle)
    _legend(fig, handles, names)
    if partial_last:
        W, H = _css_size(fig)
        fig.text(24 / W, 14 / H, "* Month in progress", fontsize=9, color=INK2, ha="left", va="center")
    save_png(fig, path)


# --- 2. category breakdown (donut) ------------------------------------------
@_safe
def render_donut(path: Path, items: list[GroupValue], total: float, *, title: str, subtitle: str) -> None:
    named = [g for g in items if g.key != "Other"]
    if len(named) > MAX_DONUT_SLOTS:
        raise ChartRenderError("too many categories for the palette")
    fig = _fig()
    W, H = _css_size(fig)
    ax = fig.add_axes([24 / W, 24 / H, 330 / W, 330 / H])
    colors, slot = [], 0
    for g in items:
        if g.key == "Other":
            colors.append(OTHER_GRAY)
        else:
            colors.append(SERIES[slot])
            slot += 1
    ax.pie([g.value for g in items], colors=colors, startangle=90, counterclock=False,
           wedgeprops=dict(width=0.34, edgecolor=SURFACE, linewidth=pt(2)))
    ax.set_aspect("equal")
    ax.text(0, 0.07, money(total), ha="center", va="center", fontsize=22, color=INK, weight="semibold")
    ax.text(0, -0.17, "total spend", ha="center", va="center", fontsize=10, color=INK2)

    denom = sum(g.value for g in items) or 1
    pitch, x_sw, x_name, x_amt, x_pct = 30 / H, 410 / W, 434 / W, 640 / W, 730 / W
    donut_center_css = H - 24 - 330 / 2  # distance from the top edge
    y = 1 - (donut_center_css - (len(items) - 1) * 30 / 2) / H  # legend centred on the donut
    sw_w, sw_h = 10 * CSS / (8 * DPI), 10 * CSS / (4.5 * DPI)
    for g, color in zip(items, colors):
        fig.add_artist(Rectangle((x_sw, y - sw_h / 2), sw_w, sw_h, transform=fig.transFigure,
                                 fc=color, ec="none"))
        share = 100 * g.value / denom
        fig.text(x_name, y, pretty_name(g.key), fontsize=10.5, color=INK, ha="left", va="center")
        fig.text(x_amt, y, money(g.value), fontsize=10.5, color=INK, ha="right", va="center")
        fig.text(x_pct, y, "<1%" if 0 < share < 1 else f"{share:.0f}%", fontsize=10, color=INK2,
                 ha="right", va="center")
        y -= pitch
    _header(fig, title, subtitle)
    save_png(fig, path)


# --- 3. income vs expense ----------------------------------------------------
@_safe
def render_income_expense(
    path: Path, rows: list[IncomeExpenseRow], *, show_net: bool, title: str, subtitle: str,
    partial_last: bool = False,
) -> None:
    n = len(rows)
    fig = _fig()
    rect = _rect(fig, left=62, bottom=52 if partial_last else 44, right=104, top=118)
    ax = fig.add_axes(rect)
    nets = [r.net for r in rows]
    hi = max([r.income for r in rows] + [r.expense for r in rows] + (nets if show_net else []) + [1]) * 1.15
    lo = min(nets) * 1.25 if show_net and min(nets) < 0 else 0
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(lo, hi)
    w_px, h_px = _axes_px(fig, rect)
    sx, sy = w_px / n, h_px / (hi - lo)  # device px per x unit / per dollar

    _style(ax, baseline=False)
    _money_axis(ax, max(hi, abs(lo)))
    ax.set_xticks(range(n))
    ax.set_xticklabels(_month_labels([r.month for r in rows], partial_last))
    ax.axhline(0, color=AXIS, linewidth=pt(1), zorder=1.5)

    slot_css = sx / CSS
    bar_css = max(4.0, min(24.0, (0.7 * slot_css - 2) / 2))
    bw, gap = bar_css * CSS / sx, 2 * CSS / sx
    for i, r in enumerate(rows):
        _rounded_column(ax, i - (bw / 2 + gap / 2), bw, r.income, GREEN, sx, sy)
        _rounded_column(ax, i + (bw / 2 + gap / 2), bw, r.expense, RED, sx, sy)

    handles = [Patch(fc=GREEN, ec="none"), Patch(fc=RED, ec="none")]
    names = ["Income", "Expenses"]
    if show_net:
        _line(ax, range(n), nets, BLUE)
        # start the label just past the last bar group so it never sits on a bar
        past_bars_pt = (bw + gap / 2) * sx * 72 / DPI + 8
        ax.annotate(f"Net {money(nets[-1])}", (n - 1, nets[-1]), xytext=(past_bars_pt, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=9.5, color=INK)
        handles.append(Line2D([0], [0], color=BLUE, lw=pt(2), marker="o", ms=pt(8), mec=SURFACE))
        names.append("Net savings")
    _header(fig, title, subtitle)
    _legend(fig, handles, names)
    if partial_last:
        W, H = _css_size(fig)
        fig.text(24 / W, 14 / H, "* Month in progress", fontsize=9, color=INK2, ha="left", va="center")
    save_png(fig, path)


# --- 4. top subcategories (horizontal bars) ---------------------------------
@_safe
def render_top_bars(path: Path, items: list[GroupValue], *, title: str, subtitle: str) -> None:
    n = len(items)
    fig = _fig(8.0, max(3.0, 1.45 + 0.5 * n))
    rect = _rect(fig, left=150, bottom=22, right=28, top=92)
    ax = fig.add_axes(rect)
    vmax = max(g.value for g in items) * 1.22
    ax.set_xlim(0, vmax)
    ax.set_ylim(n - 0.5, -0.5)  # first item at the top
    w_px, h_px = _axes_px(fig, rect)
    sx, sy = w_px / vmax, h_px / n

    _style(ax, grid_y=False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    ax.spines["left"].set_linewidth(pt(1))
    ax.set_xticks([])
    ax.set_yticks(range(n))
    ax.set_yticklabels([pretty_name(g.key) for g in items])
    ax.tick_params(axis="y", labelsize=10.5, labelcolor=INK, pad=10)

    thick = min(24.0, 0.6 * sy / CSS) * CSS / sy
    for i, g in enumerate(items):
        _rounded_row(ax, i, thick, g.value, BLUE, sx, sy)
        ax.text(g.value + 8 * CSS / sx, i, money(g.value), ha="left", va="center", fontsize=10, color=INK)
    _header(fig, title, subtitle)
    save_png(fig, path)
