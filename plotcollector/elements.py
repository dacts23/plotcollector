from __future__ import annotations

from contextlib import contextmanager
import copy
import math

import numpy as np
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.qt_compat import QtCore, QtGui
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from .spatial import ScaleTransform, axis_scale_transform, plot_is_dark, scale_to_data

LINESTYLES = ("-", "--", ":", "-.")
MARKERS = ("o", "s", "^", "D", "x", "+", ".", "None")
ARROWSTYLES = ("-|>", "->", "-", "fancy", "None")
TAB10_COLORS: tuple[str, ...] = ("#000000", *mcolors.TABLEAU_COLORS.values())
BOX_SHAPES = (
    ("rounded", "Rounded"),
    ("square", "Square"),
    ("pill", "Pill"),
)
HATCH_PATTERNS = (
    ("", "None"),
    ("/", "/"),
    ("\\", "\\"),
    ("x", "x"),
    ("+", "+"),
    ("-", "-"),
    ("|", "|"),
    (".", "."),
    ("o", "o"),
    ("*", "*"),
)
_BOXSTYLE_MAP = {
    "square": "square,pad=0.3",
    "rounded": "round,pad=0.3,rounding_size=0.2",
    "pill": "round,pad=0.35,rounding_size=0.8",
}
DEFAULT_MARKUP_ZORDER = 10.0


def scale_midpoint(ax, a: float, b: float, is_x: bool) -> float:
    scale = ax.get_xscale() if is_x else ax.get_yscale()
    if scale == "linear":
        return 0.5 * (a + b)
    try:
        pts = axis_scale_transform(ax, is_x, [a, b])
        mid = 0.5 * (float(pts[0]) + float(pts[1]))
        res = float(axis_scale_transform(ax, is_x, mid, inverse=True))
        if math.isfinite(res):
            return res
    except Exception:
        pass
    return 0.5 * (a + b)


def measurement_label_placement(
    orientation: str, label_side: str | None = None
) -> tuple[tuple[int, int], str, str, str]:
    if orientation == "vertical":
        if label_side == "left":
            return (-8, 0), "right", "center", "right"
        return (8, 0), "left", "center", "left"
    if label_side == "bottom":
        return (0, -8), "center", "top", "left"
    return (0, 8), "center", "bottom", "left"


def format_measurement_text(
    orientation: str,
    ref_val: float,
    study_val: float,
    decimals: int = 3,
    pct_decimals: int = 2,
    display_mode: str = "both",
    label_text: str = "",
    show_prefix: bool = False,
    show_delta: bool | None = None,
    show_pct: bool | None = None,
) -> str:
    axis_sym = "\u0394y" if orientation == "vertical" else "\u0394x"
    d_str = f"{(study_val - ref_val):+.{decimals}f}"
    pct = None if abs(ref_val) <= 1e-15 else (study_val / ref_val - 1.0) * 100.0
    p_str = f"{pct:+.{pct_decimals}f}%" if pct is not None else "N/A"
    raw = label_text.strip()
    if raw:
        return (
            label_text.replace("{delta}", d_str)
            .replace("{pct}", p_str)
            .replace("{ref}", f"{ref_val:.{decimals}f}")
            .replace("{study}", f"{study_val:.{decimals}f}")
        )
    want_delta = (display_mode in ("both", "delta")) if show_delta is None else bool(show_delta)
    want_pct = (display_mode in ("both", "pct")) if show_pct is None else bool(show_pct)
    prefix = f"{axis_sym} = " if show_prefix else ""
    if want_delta and want_pct:
        return f"{prefix}{d_str}\n{' ' * len(prefix)}{p_str}" if pct is not None else f"{prefix}{d_str}"
    if want_delta:
        return f"{prefix}{d_str}"
    if want_pct:
        return p_str
    return ""


_MATH_PROBE_RENDERER: RendererAgg | None = None


def safe_parse_math(text: str, figure=None) -> bool:
    if "$" not in text:
        return True
    global _MATH_PROBE_RENDERER
    if _MATH_PROBE_RENDERER is None:
        _MATH_PROBE_RENDERER = RendererAgg(8, 8, 72)
    probe = Text(0, 0, text, parse_math=True)
    if figure is not None:
        probe.set_figure(figure)
    probe.set_transform(IdentityTransform())
    try:
        probe.get_window_extent(renderer=_MATH_PROBE_RENDERER)
        return True
    except ValueError:
        return False


def qt_to_data(ax, x_qt: float, y_qt: float, canvas_h: float, dpr: float) -> tuple[float, float] | None:
    st = ScaleTransform.from_axes(ax, canvas_h, dpr)
    if st is None:
        return None
    sx = (x_qt - st.bx) / st.sx
    sy = (y_qt - st.by) / st.sy
    xd, yd = scale_to_data(ax, sx, sy)
    if not (math.isfinite(xd) and math.isfinite(yd)):
        return None
    return xd, yd


def data_to_qt(ax, x_data: float, y_data: float, canvas_h: float, dpr: float) -> tuple[float, float] | None:
    st = ScaleTransform.from_axes(ax, canvas_h, dpr)
    if st is None:
        return None
    if ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
        sx, sy = x_data, y_data
    else:
        pt = ax.transScale.transform([[x_data, y_data]])[0]
        sx, sy = float(pt[0]), float(pt[1])
    if not (math.isfinite(sx) and math.isfinite(sy)):
        return None
    return float(st.sx * sx + st.bx), float(st.sy * sy + st.by)


def _point_to_segment_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy
    if len2 <= 1e-18:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / len2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def default_markup_color(ax) -> str:
    return "#F59E0B" if plot_is_dark(ax.figure, (ax,)) else "#E11D48"


def build_label_bbox(ax, alpha: float, outline: bool = False, shape: str = "rounded", linewidth: float = 0.5):
    is_dark = plot_is_dark(ax.figure, (ax,))
    return {
        "boxstyle": _BOXSTYLE_MAP.get(shape, _BOXSTYLE_MAP["rounded"]),
        "facecolor": "#0F172A" if is_dark else "#FFFFFF",
        "edgecolor": ("#475569" if is_dark else "#CBD5E1") if outline else "none",
        "alpha": min(0.92, alpha),
        "linewidth": float(linewidth) if outline else 0.0,
    }


def clip_segment_to_rect_edge(
    target_pt: tuple[float, float], rect: QtCore.QRectF
) -> tuple[float, float] | None:
    """Intersect ray from rect.center() toward target_pt with rect's border (None if inside)."""
    c = rect.center()
    cx, cy = float(c.x()), float(c.y())
    dx = float(target_pt[0]) - cx
    dy = float(target_pt[1]) - cy
    hw = float(rect.width()) * 0.5
    hh = float(rect.height()) * 0.5
    if abs(dx) <= hw and abs(dy) <= hh:
        return None
    tx = hw / abs(dx) if abs(dx) > 1e-12 else float("inf")
    ty = hh / abs(dy) if abs(dy) > 1e-12 else float("inf")
    t = min(tx, ty)
    return (cx + t * dx, cy + t * dy)


def _text_artist_qt_rect(artist, canvas_h: float, dpr: float) -> QtCore.QRectF | None:
    fig = artist.figure
    canvas = getattr(fig, "canvas", None)
    renderer = None
    if canvas is not None and hasattr(canvas, "get_renderer"):
        try:
            renderer = canvas.get_renderer()
        except Exception:
            renderer = None
    if renderer is None:
        return None
    try:
        patch = artist.get_bbox_patch() if hasattr(artist, "get_bbox_patch") else None
        if patch is not None:
            bbox = patch.get_window_extent(renderer=renderer)
        else:
            bbox = Text.get_window_extent(artist, renderer=renderer)
    except Exception:
        return None
    x0 = float(bbox.x0) / dpr
    x1 = float(bbox.x1) / dpr
    y0 = float(canvas_h) - float(bbox.y1) / dpr
    y1 = float(canvas_h) - float(bbox.y0) / dpr
    return QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)


def _text_artist_hit(artist, x_qt: float, y_qt: float, canvas_h: float, dpr: float, pad: float = 6.0):
    rect = _text_artist_qt_rect(artist, canvas_h, dpr)
    if rect is None:
        return None
    x0 = float(rect.left()) - pad
    x1 = float(rect.right()) + pad
    y0 = float(rect.top()) - pad
    y1 = float(rect.bottom()) + pad
    if x0 <= x_qt <= x1 and y0 <= y_qt <= y1:
        return 0.0
    dx = max(x0 - x_qt, 0.0, x_qt - x1)
    dy = max(y0 - y_qt, 0.0, y_qt - y1)
    return math.hypot(dx, dy)


class MarkupElement:
    kind = "element"
    display_name = "Element"

    def __init__(self, axes, color: str | None = None, alpha: float = 1.0):
        self.axes = axes
        self.color = color if color is not None else default_markup_color(axes)
        self.alpha = float(alpha)
        self.artists: list = []

    def _clear_artists(self):
        for artist in self.artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self.artists.clear()

    def _request_draw(self):
        fig = getattr(self.axes, "figure", None)
        canvas = getattr(fig, "canvas", None) if fig is not None else None
        if canvas is not None and hasattr(canvas, "draw_idle"):
            canvas.draw_idle()

    @contextmanager
    def _preserve_axes_limits(self):
        ax = self.axes
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        auto_x = ax.get_autoscalex_on()
        auto_y = ax.get_autoscaley_on()
        data_lim = ax.dataLim.get_points().copy()
        try:
            yield
        finally:
            ax.dataLim.set_points(data_lim)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_autoscalex_on(auto_x)
            ax.set_autoscaley_on(auto_y)

    def apply(self):
        raise NotImplementedError

    def remove(self):
        self._clear_artists()
        self._request_draw()

    def set_dimmed(self, dimmed: bool):
        if not dimmed:
            self.apply()
            return
        dim_alpha = self.alpha * 0.22
        for artist in self.artists:
            if getattr(artist, "_pc_invisible_snap", False):
                continue
            if hasattr(artist, "set_alpha"):
                artist.set_alpha(dim_alpha)
            arrow_patch = getattr(artist, "arrow_patch", None)
            if arrow_patch is not None and hasattr(arrow_patch, "set_alpha"):
                arrow_patch.set_alpha(dim_alpha)
            if hasattr(artist, "get_bbox_patch"):
                bbox_patch = artist.get_bbox_patch()
                if bbox_patch is not None:
                    bbox_patch.set_alpha(dim_alpha)
        self._request_draw()

    def snapshot(self) -> dict:
        return {"color": self.color, "alpha": self.alpha}

    def restore(self, state: dict):
        for key, value in state.items():
            setattr(self, key, copy.deepcopy(value))

    def hit_test(
        self, x_qt: float, y_qt: float, canvas_h: float, dpr: float, radius_px: float = 10.0
    ) -> float | None:
        return None

    def paint_highlight(self, painter: QtGui.QPainter, canvas_h: float, dpr: float, is_dark: bool):
        pass

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move", "Move")]

    @staticmethod
    def _highlight_color(is_dark: bool) -> QtGui.QColor:
        return QtGui.QColor("#F4F4F5") if is_dark else QtGui.QColor("#18181B")

    @staticmethod
    def _highlight_halo_color(is_dark: bool) -> QtGui.QColor:
        return QtGui.QColor(244, 244, 245, 48) if is_dark else QtGui.QColor(24, 24, 27, 36)

    @staticmethod
    def _highlight_pen(is_dark: bool, width: float = 1.4, dashed: bool = False) -> QtGui.QPen:
        pen = QtGui.QPen(MarkupElement._highlight_color(is_dark), width)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        if dashed:
            pen.setStyle(QtCore.Qt.PenStyle.CustomDashLine)
            pen.setDashPattern([4.0, 3.0])
        return pen

    @staticmethod
    def _draw_highlight_halo_line(painter: QtGui.QPainter, line: QtCore.QLineF, is_dark: bool):
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        halo = QtGui.QPen(MarkupElement._highlight_halo_color(is_dark), 5.0)
        halo.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(halo)
        painter.drawLine(line)
        painter.setPen(MarkupElement._highlight_pen(is_dark, 1.4))
        painter.drawLine(line)

    @staticmethod
    def _draw_highlight_handle(painter: QtGui.QPainter, pt: tuple[float, float], is_dark: bool, radius: float = 3.5):
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QtGui.QColor("#18181B") if is_dark else QtGui.QColor("#FFFFFF"))
        painter.setPen(MarkupElement._highlight_pen(is_dark, 1.3))
        painter.drawEllipse(QtCore.QPointF(pt[0], pt[1]), radius, radius)

    @staticmethod
    def _draw_highlight_box(painter: QtGui.QPainter, rect: QtCore.QRectF, is_dark: bool, radius: float = 3.5):
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        tint = QtGui.QColor(244, 244, 245, 18) if is_dark else QtGui.QColor(24, 24, 27, 11)
        painter.setBrush(tint)
        painter.setPen(MarkupElement._highlight_pen(is_dark, 1.15, dashed=True))
        painter.drawRoundedRect(rect, radius, radius)


class _AxisLineElement(MarkupElement):
    _axis = "y"
    _coord_attr = "y"

    def __init__(
        self,
        axes,
        value: float,
        color: str | None = None,
        linewidth: float = 0.75,
        linestyle: str = "--",
        alpha: float = 1.0,
        show_label: bool = False,
        decimals: int = 3,
        label_text: str = "",
        fontsize: float = 8.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        setattr(self, self._coord_attr, float(value))
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.show_label = bool(show_label)
        self.decimals = int(decimals)
        self.label_text = str(label_text)
        self.fontsize = float(fontsize)

    @property
    def _value(self) -> float:
        return getattr(self, self._coord_attr)

    def formatted_label(self) -> str:
        return self.label_text.strip() or f"{self._coord_attr} = {self._value:.{self.decimals}f}"

    def snapshot(self) -> dict:
        return {
            self._coord_attr: self._value,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "show_label": self.show_label,
            "decimals": self.decimals,
            "label_text": self.label_text,
            "fontsize": self.fontsize,
        }

    def apply(self):
        self._clear_artists()
        is_horiz = self._axis == "y"
        with self._preserve_axes_limits():
            draw = self.axes.axhline if is_horiz else self.axes.axvline
            line = draw(
                self._value,
                color=self.color,
                linewidth=self.linewidth,
                linestyle=self.linestyle,
                alpha=self.alpha,
                zorder=DEFAULT_MARKUP_ZORDER,
            )
            line._pc_markup = True
            self.artists.append(line)
            if self.show_label:
                label = self.formatted_label()
                pos = (0.99, self._value) if is_horiz else (self._value, 0.99)
                transform = (
                    self.axes.get_yaxis_transform()
                    if is_horiz
                    else self.axes.get_xaxis_transform()
                )
                txt = self.axes.text(
                    *pos,
                    label,
                    transform=transform,
                    ha="right" if is_horiz else "left",
                    va="bottom" if is_horiz else "top",
                    color=self.color,
                    fontsize=self.fontsize,
                    alpha=self.alpha,
                    parse_math=safe_parse_math(label, self.axes.figure),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(txt)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None:
            return None
        if self._axis == "y":
            if not (st.ax_x0 - radius_px <= x_qt <= st.ax_x1 + radius_px):
                return None
            pt = data_to_qt(self.axes, 1.0, self._value, canvas_h, dpr)
            if pt is None or not (st.ax_y0 - radius_px <= pt[1] <= st.ax_y1 + radius_px):
                return None
            dist = abs(y_qt - pt[1])
        else:
            if not (st.ax_y0 - radius_px <= y_qt <= st.ax_y1 + radius_px):
                return None
            pt = data_to_qt(self.axes, self._value, 1.0, canvas_h, dpr)
            if pt is None or not (st.ax_x0 - radius_px <= pt[0] <= st.ax_x1 + radius_px):
                return None
            dist = abs(x_qt - pt[0])
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None:
            return
        if self._axis == "y":
            pt = data_to_qt(self.axes, 1.0, self._value, canvas_h, dpr)
            if pt is None or not (st.ax_y0 <= pt[1] <= st.ax_y1):
                return
            seg = QtCore.QLineF(st.ax_x0, pt[1], st.ax_x1, pt[1])
        else:
            pt = data_to_qt(self.axes, self._value, 1.0, canvas_h, dpr)
            if pt is None or not (st.ax_x0 <= pt[0] <= st.ax_x1):
                return
            seg = QtCore.QLineF(pt[0], st.ax_y0, pt[0], st.ax_y1)
        painter.save()
        self._draw_highlight_halo_line(painter, seg, is_dark)
        painter.restore()


class HLineElement(_AxisLineElement):
    kind = "hline"
    display_name = "Horizontal Line"
    _axis = "y"
    _coord_attr = "y"

    def __init__(
        self,
        axes,
        y: float,
        color: str | None = None,
        linewidth: float = 0.75,
        linestyle: str = "--",
        alpha: float = 1.0,
        show_label: bool = False,
        decimals: int = 3,
        label_text: str = "",
        fontsize: float = 8.0,
    ):
        super().__init__(
            axes, y, color=color, linewidth=linewidth, linestyle=linestyle,
            alpha=alpha, show_label=show_label, decimals=decimals,
            label_text=label_text, fontsize=fontsize,
        )


class VLineElement(_AxisLineElement):
    kind = "vline"
    display_name = "Vertical Line"
    _axis = "x"
    _coord_attr = "x"

    def __init__(
        self,
        axes,
        x: float,
        color: str | None = None,
        linewidth: float = 0.75,
        linestyle: str = "--",
        alpha: float = 1.0,
        show_label: bool = False,
        decimals: int = 3,
        label_text: str = "",
        fontsize: float = 8.0,
    ):
        super().__init__(
            axes, x, color=color, linewidth=linewidth, linestyle=linestyle,
            alpha=alpha, show_label=show_label, decimals=decimals,
            label_text=label_text, fontsize=fontsize,
        )


class AxLineElement(MarkupElement):
    kind = "axline"
    display_name = "Infinite Line"

    def __init__(
        self,
        axes,
        p1: tuple[float, float],
        p2: tuple[float, float],
        color: str | None = None,
        linewidth: float = 0.75,
        linestyle: str = "--",
        alpha: float = 1.0,
        show_slope: bool = False,
        decimals: int = 3,
        slope_pos: tuple[float, float] | None = None,
        fontsize: float = 8.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.show_slope = bool(show_slope)
        self.decimals = int(decimals)
        self.slope_pos = (float(slope_pos[0]), float(slope_pos[1])) if slope_pos is not None else None
        self.fontsize = float(fontsize)

    def reposition_modes(self) -> list[tuple[str, str]]:
        if self.show_slope:
            return [("move", "Move"), ("move_slope", "Move Slope")]
        return [("move", "Move")]

    def slope(self) -> float | None:
        dx = self.p2[0] - self.p1[0]
        if abs(dx) <= 1e-15:
            return None
        return (self.p2[1] - self.p1[1]) / dx

    def formatted_slope(self) -> str:
        m = self.slope()
        if m is None:
            return "m = \u221e"
        return f"m = {m:.{self.decimals}f}"

    def snapshot(self) -> dict:
        return {
            "p1": self.p1,
            "p2": self.p2,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "show_slope": self.show_slope,
            "decimals": self.decimals,
            "slope_pos": self.slope_pos,
            "fontsize": self.fontsize,
        }

    def apply(self):
        self._clear_artists()
        p2 = self.p2
        if p2 == self.p1:
            p2 = (self.p1[0] + 1.0, self.p1[1])
        with self._preserve_axes_limits():
            line = self.axes.axline(
                self.p1,
                p2,
                color=self.color,
                linewidth=self.linewidth,
                linestyle=self.linestyle,
                alpha=self.alpha,
                zorder=DEFAULT_MARKUP_ZORDER,
            )
            line._pc_markup = True
            self.artists.append(line)
            if self.show_slope:
                if self.slope_pos is not None:
                    pos = self.slope_pos
                    offset, va = (0, 0), "center"
                else:
                    pos = (
                        scale_midpoint(self.axes, self.p1[0], self.p2[0], is_x=True),
                        scale_midpoint(self.axes, self.p1[1], self.p2[1], is_x=False),
                    )
                    offset, va = (0, 6), "bottom"
                ann = self.axes.annotate(
                    self.formatted_slope(),
                    xy=pos,
                    xycoords="data",
                    xytext=offset,
                    textcoords="offset points",
                    ha="center",
                    va=va,
                    color=self.color,
                    fontsize=self.fontsize,
                    alpha=self.alpha,
                    bbox=build_label_bbox(self.axes, self.alpha),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(ann)
        self._request_draw()

    def _screen_endpoints(self, canvas_h: float, dpr: float):
        if not self.artists:
            return None
        line = self.artists[0]
        try:
            disp = line.get_transform().transform(np.asarray(line.get_xydata(), dtype=np.float64))
        except Exception:
            return None
        if disp.shape[0] < 2 or not np.all(np.isfinite(disp[:2])):
            return None
        return (
            float(disp[0, 0]) / dpr,
            float(canvas_h) - float(disp[0, 1]) / dpr,
            float(disp[1, 0]) / dpr,
            float(canvas_h) - float(disp[1, 1]) / dpr,
        )

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        best = None
        if len(self.artists) > 1:
            td = _text_artist_hit(self.artists[1], x_qt, y_qt, canvas_h, dpr)
            if td is not None and td <= radius_px:
                best = td
        pts = self._screen_endpoints(canvas_h, dpr)
        if pts is not None:
            dist = _point_to_segment_dist(x_qt, y_qt, *pts)
            if dist <= radius_px and (best is None or dist < best):
                best = dist
        return best

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        painter.save()
        self._draw_highlight_halo_line(painter, QtCore.QLineF(*pts), is_dark)
        if len(self.artists) > 1:
            rect = _text_artist_qt_rect(self.artists[1], canvas_h, dpr)
            if rect is not None:
                self._draw_highlight_box(painter, rect.adjusted(-2.5, -2.5, 2.5, 2.5), is_dark)
        painter.restore()


def _hatch_spec(fill_enabled: bool, hatch: str, density: int) -> str | None:
    if not fill_enabled or not hatch:
        return None
    return hatch * max(1, min(6, int(density)))


class PolylineElement(MarkupElement):
    kind = "polyline"
    display_name = "Polyline"

    def __init__(
        self,
        axes,
        points: list[tuple[float, float]],
        color: str | None = None,
        linewidth: float = 0.75,
        linestyle: str = "-",
        marker: str = "o",
        markersize: float = 4.5,
        closed: bool = False,
        alpha: float = 1.0,
        fill_enabled: bool = False,
        fill_color: str = "",
        fill_alpha: float = 0.2,
        hatch: str = "",
        hatch_density: int = 1,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.points = [(float(x), float(y)) for x, y in points]
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.marker = marker
        self.markersize = float(markersize)
        self.closed = bool(closed)
        self.fill_enabled = bool(fill_enabled)
        self.fill_color = str(fill_color)
        self.fill_alpha = float(fill_alpha)
        self.hatch = str(hatch)
        self.hatch_density = max(1, min(6, int(hatch_density)))

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move_vertex", "Move Vertex"), ("delete_vertex", "Delete Vertex"), ("redraw", "Redraw")]

    def snapshot(self) -> dict:
        return {
            "points": list(self.points),
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "marker": self.marker,
            "markersize": self.markersize,
            "closed": self.closed,
            "alpha": self.alpha,
            "fill_enabled": self.fill_enabled,
            "fill_color": self.fill_color,
            "fill_alpha": self.fill_alpha,
            "hatch": self.hatch,
            "hatch_density": self.hatch_density,
        }

    def _effective_points(self):
        if self.closed and len(self.points) >= 2:
            return [*self.points, self.points[0]]
        return self.points

    def apply(self):
        self._clear_artists()
        pts = self._effective_points()
        if not pts:
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        with self._preserve_axes_limits():
            (line,) = self.axes.plot(
                xs,
                ys,
                color=self.color,
                linewidth=self.linewidth,
                linestyle=self.linestyle,
                marker=self.marker,
                markersize=self.markersize,
                alpha=self.alpha,
                zorder=DEFAULT_MARKUP_ZORDER,
            )
            line._pc_markup = True
            self.artists.append(line)
            if self.closed and self.fill_enabled and len(self.points) >= 3:
                fc = self.fill_color or self.color
                poly = mpatches.Polygon(
                    self.points,
                    closed=True,
                    facecolor=fc,
                    edgecolor=fc if self.hatch else "none",
                    linewidth=0.0,
                    alpha=self.fill_alpha,
                    hatch=_hatch_spec(self.fill_enabled, self.hatch, self.hatch_density),
                    zorder=DEFAULT_MARKUP_ZORDER - 1.0,
                )
                poly._pc_non_snappable = True
                self.axes.add_patch(poly)
                self.artists.append(poly)
        self._request_draw()

    def _screen_points(self, canvas_h: float, dpr: float):
        out = []
        for x, y in self._effective_points():
            pt = data_to_qt(self.axes, x, y, canvas_h, dpr)
            if pt is not None:
                out.append(pt)
        return out

    def nearest_vertex_index(self, x_qt: float, y_qt: float, canvas_h: float, dpr: float) -> int:
        best_i = 0
        best_d = float("inf")
        for i, (x, y) in enumerate(self.points):
            pt = data_to_qt(self.axes, x, y, canvas_h, dpr)
            if pt is None:
                continue
            d = math.hypot(x_qt - pt[0], y_qt - pt[1])
            if d < best_d:
                best_d = d
                best_i = i
        return best_i

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        pts = self._screen_points(canvas_h, dpr)
        if not pts:
            return None
        if len(pts) == 1:
            d = math.hypot(x_qt - pts[0][0], y_qt - pts[0][1])
            return d if d <= radius_px else None
        best = min(
            _point_to_segment_dist(x_qt, y_qt, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
            for i in range(len(pts) - 1)
        )
        return best if best <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        pts = self._screen_points(canvas_h, dpr)
        if len(pts) < 2:
            return
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        poly = QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts])
        halo = QtGui.QPen(self._highlight_halo_color(is_dark), 5.0)
        halo.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        halo.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        painter.setPen(halo)
        painter.drawPolyline(poly)
        painter.setPen(self._highlight_pen(is_dark, 1.4))
        painter.drawPolyline(poly)
        for pt in pts:
            self._draw_highlight_handle(painter, pt, is_dark, 3.2)
        painter.restore()


class PointElement(MarkupElement):
    kind = "point"
    display_name = "Point"

    def __init__(
        self,
        axes,
        x: float,
        y: float,
        color: str | None = None,
        marker: str = "o",
        markersize: float = 7.0,
        alpha: float = 1.0,
        show_coords: bool = False,
        decimals: int = 3,
        fontsize: float = 8.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.x = float(x)
        self.y = float(y)
        self.marker = marker
        self.markersize = float(markersize)
        self.show_coords = bool(show_coords)
        self.decimals = int(decimals)
        self.fontsize = float(fontsize)

    def snapshot(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "color": self.color,
            "marker": self.marker,
            "markersize": self.markersize,
            "alpha": self.alpha,
            "show_coords": self.show_coords,
            "decimals": self.decimals,
            "fontsize": self.fontsize,
        }

    def apply(self):
        self._clear_artists()
        marker = self.marker if self.marker != "None" else "o"
        with self._preserve_axes_limits():
            (pt,) = self.axes.plot(
                [self.x],
                [self.y],
                linestyle="None",
                marker=marker,
                markersize=self.markersize,
                color=self.color,
                alpha=self.alpha,
                zorder=DEFAULT_MARKUP_ZORDER,
            )
            pt._pc_markup = True
            self.artists.append(pt)
            if self.show_coords:
                label = f"({self.x:.{self.decimals}f}, {self.y:.{self.decimals}f})"
                ann = self.axes.annotate(
                    label,
                    xy=(self.x, self.y),
                    xytext=(8, 8),
                    textcoords="offset points",
                    color=self.color,
                    fontsize=self.fontsize,
                    alpha=self.alpha,
                    bbox=build_label_bbox(self.axes, self.alpha),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(ann)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        pt = data_to_qt(self.axes, self.x, self.y, canvas_h, dpr)
        if pt is None:
            return None
        dist = math.hypot(x_qt - pt[0], y_qt - pt[1])
        return dist if dist <= max(radius_px, self.markersize + 4.0) else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        pt = data_to_qt(self.axes, self.x, self.y, canvas_h, dpr)
        if pt is None:
            return
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        halo = QtGui.QPen(self._highlight_halo_color(is_dark), 4.0)
        painter.setPen(halo)
        painter.drawEllipse(QtCore.QPointF(pt[0], pt[1]), self.markersize + 3.5, self.markersize + 3.5)
        painter.setPen(self._highlight_pen(is_dark, 1.3))
        painter.drawEllipse(QtCore.QPointF(pt[0], pt[1]), self.markersize + 3.5, self.markersize + 3.5)
        painter.restore()


class CalloutElement(MarkupElement):
    kind = "callout"
    display_name = "Callout"

    def __init__(
        self,
        axes,
        anchor: tuple[float, float],
        text_pos: tuple[float, float],
        text: str = "",
        decimals: int = 3,
        fontsize: float = 8.0,
        color: str | None = None,
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        arrowstyle: str = "-|>",
        linewidth: float = 0.75,
        alpha: float = 1.0,
        show_point: bool = False,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.anchor = (float(anchor[0]), float(anchor[1]))
        self.text_pos = (float(text_pos[0]), float(text_pos[1]))
        self.text = str(text)
        self.decimals = int(decimals)
        self.fontsize = float(fontsize)
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)
        self.arrowstyle = arrowstyle
        self.linewidth = float(linewidth)
        self.show_point = bool(show_point)

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move_label", "Move Label"), ("move_anchor", "Move Anchor")]

    def formatted_text(self, anchor: tuple[float, float] | None = None) -> str:
        raw = self.text.strip()
        pt = anchor if anchor is not None else self.anchor
        xs = f"{pt[0]:.{self.decimals}f}"
        ys = f"{pt[1]:.{self.decimals}f}"
        if not raw:
            return f"({xs}, {ys})"
        if "{x}" in raw or "{y}" in raw:
            return self.text.replace("{x}", xs).replace("{y}", ys)
        return self.text

    def snapshot(self) -> dict:
        return {
            "anchor": self.anchor,
            "text_pos": self.text_pos,
            "text": self.text,
            "decimals": self.decimals,
            "fontsize": self.fontsize,
            "color": self.color,
            "box_visible": self.box_visible,
            "box_outline": self.box_outline,
            "box_shape": self.box_shape,
            "box_linewidth": self.box_linewidth,
            "arrowstyle": self.arrowstyle,
            "linewidth": self.linewidth,
            "alpha": self.alpha,
            "show_point": self.show_point,
        }

    def apply(self):
        self._clear_artists()
        bbox = (
            build_label_bbox(self.axes, self.alpha, outline=self.box_outline, shape=self.box_shape, linewidth=self.box_linewidth)
            if self.box_visible
            else None
        )
        arrowprops = (
            None
            if self.arrowstyle == "None"
            else {
                "arrowstyle": self.arrowstyle,
                "color": self.color,
                "alpha": self.alpha,
                "linewidth": self.linewidth,
            }
        )
        text = self.formatted_text()
        ann = self.axes.annotate(
            text,
            xy=self.anchor,
            xytext=self.text_pos,
            xycoords="data",
            textcoords="data",
            color=self.color,
            fontsize=self.fontsize,
            alpha=self.alpha,
            bbox=bbox,
            arrowprops=arrowprops,
            parse_math=safe_parse_math(text, self.axes.figure),
            zorder=DEFAULT_MARKUP_ZORDER,
        )
        self.artists.append(ann)
        if self.show_point:
            with self._preserve_axes_limits():
                (pt,) = self.axes.plot(
                    [self.anchor[0]],
                    [self.anchor[1]],
                    linestyle="None",
                    marker="o",
                    markersize=3.5,
                    color=self.color,
                    alpha=self.alpha,
                    zorder=DEFAULT_MARKUP_ZORDER + 0.02,
                )
                pt._pc_markup = True
                self.artists.append(pt)
        self._request_draw()

    def _arrow_screen_segment(self, canvas_h: float, dpr: float):
        p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
        if p_a is None:
            return None
        rect = _text_artist_qt_rect(self.artists[0], canvas_h, dpr) if self.artists else None
        if rect is not None:
            tail = clip_segment_to_rect_edge(p_a, rect)
            return (p_a, tail) if tail is not None else None
        p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
        return (p_a, p_t) if p_t is not None else None

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None or not (
            st.ax_x0 - radius_px <= x_qt <= st.ax_x1 + radius_px
            and st.ax_y0 - radius_px <= y_qt <= st.ax_y1 + radius_px
        ):
            return None
        td = _text_artist_hit(self.artists[0], x_qt, y_qt, canvas_h, dpr) if self.artists else None
        if self.arrowstyle == "None":
            if td is not None:
                return td if td <= radius_px else None
            p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
            if p_t is None:
                return None
            n_lines = max(1, self.formatted_text().count("\n") + 1)
            dx = max(p_t[0] - x_qt, 0.0, x_qt - (p_t[0] + 48.0))
            dy = max((p_t[1] - 18.0 * n_lines) - y_qt, 0.0, y_qt - p_t[1])
            d = math.hypot(dx, dy)
            return d if d <= radius_px else None
        best = td if (td is not None and td <= radius_px) else None
        seg = self._arrow_screen_segment(canvas_h, dpr)
        if seg is not None:
            p_a, p_end = seg
            sd = _point_to_segment_dist(x_qt, y_qt, p_a[0], p_a[1], p_end[0], p_end[1])
            if sd <= radius_px and (best is None or sd < best):
                best = sd
        else:
            p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
            if p_a is not None:
                ad = math.hypot(x_qt - p_a[0], y_qt - p_a[1])
                if ad <= radius_px and (best is None or ad < best):
                    best = ad
        return best

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        rect = _text_artist_qt_rect(self.artists[0], canvas_h, dpr) if self.artists else None
        painter.save()
        if self.arrowstyle != "None":
            seg = self._arrow_screen_segment(canvas_h, dpr)
            if seg is not None:
                p_a, p_end = seg
                self._draw_highlight_halo_line(painter, QtCore.QLineF(p_a[0], p_a[1], p_end[0], p_end[1]), is_dark)
            p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
            if p_a is not None:
                self._draw_highlight_handle(painter, p_a, is_dark, 3.8)
        if rect is not None:
            self._draw_highlight_box(painter, rect.adjusted(-2.5, -2.5, 2.5, 2.5), is_dark)
        else:
            p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
            if p_t is not None:
                n_lines = max(1, self.formatted_text().count("\n") + 1)
                h = 18.0 * n_lines + 6.0
                self._draw_highlight_box(painter, QtCore.QRectF(p_t[0] - 4.0, p_t[1] - h + 4.0, 52.0, h), is_dark)
        painter.restore()


class TextElement(MarkupElement):
    kind = "text"
    display_name = "Text Note"

    def __init__(
        self,
        axes,
        pos: tuple[float, float],
        text: str = "Note",
        fontsize: float = 8.0,
        color: str | None = None,
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        alpha: float = 1.0,
        rotation: float = 0.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.pos = (float(pos[0]), float(pos[1]))
        self.text = str(text)
        self.fontsize = float(fontsize)
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)
        self.rotation = float(rotation)

    def snapshot(self) -> dict:
        return {
            "pos": self.pos,
            "text": self.text,
            "fontsize": self.fontsize,
            "color": self.color,
            "box_visible": self.box_visible,
            "box_outline": self.box_outline,
            "box_shape": self.box_shape,
            "box_linewidth": self.box_linewidth,
            "alpha": self.alpha,
            "rotation": self.rotation,
        }

    def apply(self):
        self._clear_artists()
        bbox = (
            build_label_bbox(self.axes, self.alpha, outline=self.box_outline, shape=self.box_shape, linewidth=self.box_linewidth)
            if self.box_visible
            else None
        )
        txt = self.axes.text(
            self.pos[0],
            self.pos[1],
            self.text,
            color=self.color,
            fontsize=self.fontsize,
            alpha=self.alpha,
            rotation=self.rotation,
            bbox=bbox,
            parse_math=safe_parse_math(self.text, self.axes.figure),
            zorder=DEFAULT_MARKUP_ZORDER,
        )
        self.artists.append(txt)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        if self.artists:
            td = _text_artist_hit(self.artists[0], x_qt, y_qt, canvas_h, dpr)
            if td is not None:
                return td if td <= radius_px else None
        pt = data_to_qt(self.axes, self.pos[0], self.pos[1], canvas_h, dpr)
        if pt is None:
            return None
        # Fallback box before first Matplotlib draw
        n_lines = max(1, self.text.count("\n") + 1)
        dx = max(pt[0] - x_qt, 0.0, x_qt - (pt[0] + 40.0))
        dy = max((pt[1] - 18.0 * n_lines) - y_qt, 0.0, y_qt - pt[1])
        dist = math.hypot(dx, dy)
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        rect = _text_artist_qt_rect(self.artists[0], canvas_h, dpr) if self.artists else None
        if rect is None:
            pt = data_to_qt(self.axes, self.pos[0], self.pos[1], canvas_h, dpr)
            if pt is None:
                return
            n_lines = max(1, self.text.count("\n") + 1)
            h = 18.0 * n_lines + 6.0
            rect = QtCore.QRectF(pt[0] - 4.0, pt[1] - h + 4.0, 48.0, h)
        else:
            rect = rect.adjusted(-2.0, -2.0, 2.0, 2.0)
        painter.save()
        self._draw_highlight_box(painter, rect, is_dark)
        painter.restore()


class MeasurementElement(MarkupElement):
    def __init__(
        self,
        axes,
        orientation: str,
        ref: tuple[float, float],
        study: tuple[float, float],
        bar_pos: float,
        color: str | None = None,
        linewidth: float = 0.75,
        fontsize: float = 8.0,
        decimals: int = 3,
        pct_decimals: int = 2,
        display_mode: str = "both",
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        label_text: str = "",
        alpha: float = 1.0,
        arrowstyle: str = "-|>",
        show_delta: bool | None = None,
        show_pct: bool | None = None,
        show_prefix: bool = False,
        label_side: str | None = None,
        show_pivots: bool = False,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.orientation = "vertical" if orientation == "vertical" else "horizontal"
        self.kind = "measure_v" if self.orientation == "vertical" else "measure_h"
        self.display_name = (
            "Vertical Measurement" if self.orientation == "vertical" else "Horizontal Measurement"
        )
        self.ref = (float(ref[0]), float(ref[1]))
        self.study = (float(study[0]), float(study[1]))
        self.bar_pos = float(bar_pos)
        self.linewidth = float(linewidth)
        self.fontsize = float(fontsize)
        self.decimals = int(decimals)
        self.pct_decimals = int(pct_decimals)
        mode = display_mode if display_mode in ("both", "delta", "pct") else "both"
        self.show_delta = (mode in ("both", "delta")) if show_delta is None else bool(show_delta)
        self.show_pct = (mode in ("both", "pct")) if show_pct is None else bool(show_pct)
        self.show_prefix = bool(show_prefix)
        self.show_pivots = bool(show_pivots)
        valid_sides = ("right", "left") if self.orientation == "vertical" else ("top", "bottom")
        self.label_side = label_side if label_side in valid_sides else valid_sides[0]
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)
        self.label_text = str(label_text)
        self.arrowstyle = arrowstyle

    @property
    def display_mode(self) -> str:
        if self.show_delta and self.show_pct:
            return "both"
        if self.show_delta:
            return "delta"
        if self.show_pct:
            return "pct"
        return "none"

    @display_mode.setter
    def display_mode(self, mode: str):
        self.show_delta = mode in ("both", "delta")
        self.show_pct = mode in ("both", "pct")

    def ref_value(self) -> float:
        return self.ref[1] if self.orientation == "vertical" else self.ref[0]

    def study_value(self) -> float:
        return self.study[1] if self.orientation == "vertical" else self.study[0]

    def delta(self) -> float:
        return self.study_value() - self.ref_value()

    def pct_delta(self) -> float | None:
        r = self.ref_value()
        if abs(r) <= 1e-15:
            return None
        return (self.study_value() / r - 1.0) * 100.0

    def formatted_text(self) -> str:
        return format_measurement_text(
            self.orientation,
            self.ref_value(),
            self.study_value(),
            decimals=self.decimals,
            pct_decimals=self.pct_decimals,
            label_text=self.label_text,
            show_prefix=self.show_prefix,
            show_delta=self.show_delta,
            show_pct=self.show_pct,
        )

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [
            ("move_bar", "Move Bar"),
            ("move_ref", "Move Ref"),
            ("move_study", "Move Study"),
        ]

    def snapshot(self) -> dict:
        return {
            "orientation": self.orientation,
            "ref": self.ref,
            "study": self.study,
            "bar_pos": self.bar_pos,
            "color": self.color,
            "linewidth": self.linewidth,
            "fontsize": self.fontsize,
            "decimals": self.decimals,
            "pct_decimals": self.pct_decimals,
            "show_delta": self.show_delta,
            "show_pct": self.show_pct,
            "show_prefix": self.show_prefix,
            "show_pivots": self.show_pivots,
            "label_side": self.label_side,
            "box_visible": self.box_visible,
            "box_outline": self.box_outline,
            "box_shape": self.box_shape,
            "box_linewidth": self.box_linewidth,
            "label_text": self.label_text,
            "alpha": self.alpha,
            "arrowstyle": self.arrowstyle,
        }

    def _bar_and_witness_segments_data(self):
        xr, yr = self.ref
        xs, ys = self.study
        if self.orientation == "vertical":
            bx = self.bar_pos
            bar = ((bx, yr), (bx, ys))
            w1 = ((xr, yr), (bx, yr))
            w2 = ((xs, ys), (bx, ys))
            label_pos = (bx, scale_midpoint(self.axes, yr, ys, is_x=False))
        else:
            by = self.bar_pos
            bar = ((xr, by), (xs, by))
            w1 = ((xr, yr), (xr, by))
            w2 = ((xs, ys), (xs, by))
            label_pos = (scale_midpoint(self.axes, xr, xs, is_x=True), by)
        return bar, w1, w2, label_pos

    def apply(self):
        self._clear_artists()
        bar, w1, w2, label_pos = self._bar_and_witness_segments_data()
        vertical = self.orientation == "vertical"
        with self._preserve_axes_limits():
            w_lw = max(0.85, self.linewidth * 1.0)
            w_alpha = self.alpha * 0.75
            for seg in (w1, w2):
                (wl,) = self.axes.plot(
                    [seg[0][0], seg[1][0]],
                    [seg[0][1], seg[1][1]],
                    linestyle=":",
                    linewidth=w_lw,
                    color=self.color,
                    alpha=w_alpha,
                    zorder=DEFAULT_MARKUP_ZORDER,
                )
                wl._pc_non_snappable = True
                self.artists.append(wl)

            (pts,) = self.axes.plot(
                [self.ref[0], self.study[0]],
                [self.ref[1], self.study[1]],
                linestyle="None",
                marker="o",
                markersize=3.5,
                color=self.color,
                alpha=self.alpha if self.show_pivots else 0.0,
                zorder=DEFAULT_MARKUP_ZORDER + 0.02,
            )
            pts._pc_non_snappable = True
            pts._pc_invisible_snap = not self.show_pivots
            self.artists.append(pts)

            if bar[0] != bar[1] and self.arrowstyle != "None":
                arrow = self.axes.annotate(
                    "",
                    xy=bar[1],
                    xytext=bar[0],
                    xycoords="data",
                    textcoords="data",
                    annotation_clip=False,
                    arrowprops={
                        "arrowstyle": self.arrowstyle,
                        "color": self.color,
                        "linewidth": self.linewidth,
                        "alpha": self.alpha,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=DEFAULT_MARKUP_ZORDER + 0.05,
                )
                if arrow.arrow_patch is not None:
                    arrow.arrow_patch.set_clip_box(self.axes.bbox)
                    arrow.arrow_patch.set_clip_on(True)
                self.artists.append(arrow)

            # Small solid orthogonal end caps at both ends of the measurement bar.
            (caps,) = self.axes.plot(
                [bar[0][0], bar[1][0]],
                [bar[0][1], bar[1][1]],
                linestyle="None",
                marker="_" if vertical else "|",
                markersize=9.0,
                markeredgewidth=max(0.85, self.linewidth),
                color=self.color,
                alpha=self.alpha,
                clip_on=True,
                zorder=DEFAULT_MARKUP_ZORDER + 0.04,
            )
            caps._pc_markup = True
            self.artists.append(caps)

            text = self.formatted_text()
            if text:
                offset, ha, va, multialign = measurement_label_placement(
                    self.orientation, self.label_side
                )
                bbox = (
                    build_label_bbox(self.axes, self.alpha, outline=self.box_outline, shape=self.box_shape, linewidth=self.box_linewidth)
                    if self.box_visible
                    else None
                )
                lbl = self.axes.annotate(
                    text,
                    xy=label_pos,
                    xycoords="data",
                    xytext=offset,
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    multialignment=multialign,
                    fontfamily="monospace",
                    color=self.color,
                    fontsize=self.fontsize,
                    alpha=self.alpha,
                    bbox=bbox,
                    parse_math=safe_parse_math(text, self.axes.figure),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(lbl)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None or not (
            st.ax_x0 - radius_px <= x_qt <= st.ax_x1 + radius_px
            and st.ax_y0 - radius_px <= y_qt <= st.ax_y1 + radius_px
        ):
            return None
        best = None
        if self.artists and isinstance(self.artists[-1], Text):
            td = _text_artist_hit(self.artists[-1], x_qt, y_qt, canvas_h, dpr)
            if td is not None and td <= radius_px:
                best = td
        bar, w1, w2, _lbl = self._bar_and_witness_segments_data()
        for seg in (bar, w1, w2):
            p0 = data_to_qt(self.axes, seg[0][0], seg[0][1], canvas_h, dpr)
            p1 = data_to_qt(self.axes, seg[1][0], seg[1][1], canvas_h, dpr)
            if p0 is None or p1 is None:
                continue
            sd = _point_to_segment_dist(x_qt, y_qt, p0[0], p0[1], p1[0], p1[1])
            if sd <= radius_px and (best is None or sd < best):
                best = sd
        return best

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        bar, w1, w2, _lbl = self._bar_and_witness_segments_data()
        painter.save()
        for seg in (bar, w1, w2):
            p0 = data_to_qt(self.axes, seg[0][0], seg[0][1], canvas_h, dpr)
            p1 = data_to_qt(self.axes, seg[1][0], seg[1][1], canvas_h, dpr)
            if p0 is not None and p1 is not None:
                self._draw_highlight_halo_line(painter, QtCore.QLineF(p0[0], p0[1], p1[0], p1[1]), is_dark)
        for pt_d in (self.ref, self.study):
            pq = data_to_qt(self.axes, pt_d[0], pt_d[1], canvas_h, dpr)
            if pq is not None:
                self._draw_highlight_handle(painter, pq, is_dark, 3.5)
        painter.restore()


class SpanElement(MarkupElement):
    def __init__(
        self,
        axes,
        orientation: str,
        v0: float,
        v1: float,
        color: str | None = None,
        alpha: float = 1.0,
        linewidth: float = 0.0,
        linestyle: str = "-",
        fill_enabled: bool = True,
        fill_color: str = "",
        fill_alpha: float = 0.18,
        hatch: str = "",
        hatch_density: int = 1,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.orientation = "horizontal" if orientation == "horizontal" else "vertical"
        self.kind = "hspan" if self.orientation == "horizontal" else "vspan"
        self.display_name = "Horizontal Band" if self.orientation == "horizontal" else "Vertical Band"
        self.v0 = float(v0)
        self.v1 = float(v1)
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.fill_enabled = bool(fill_enabled)
        self.fill_color = str(fill_color)
        self.fill_alpha = float(fill_alpha)
        self.hatch = str(hatch)
        self.hatch_density = max(1, min(6, int(hatch_density)))

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move_start", "Move Edge 1"), ("move_end", "Move Edge 2")]

    def snapshot(self) -> dict:
        return {
            "orientation": self.orientation,
            "v0": self.v0,
            "v1": self.v1,
            "color": self.color,
            "alpha": self.alpha,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "fill_enabled": self.fill_enabled,
            "fill_color": self.fill_color,
            "fill_alpha": self.fill_alpha,
            "hatch": self.hatch,
            "hatch_density": self.hatch_density,
        }

    def apply(self):
        self._clear_artists()
        is_horiz = self.orientation == "horizontal"
        lo, hi = min(self.v0, self.v1), max(self.v0, self.v1)
        fc = (self.fill_color or self.color) if self.fill_enabled else "none"
        with self._preserve_axes_limits():
            draw = self.axes.axhspan if is_horiz else self.axes.axvspan
            patch = draw(
                lo,
                hi,
                facecolor=fc,
                edgecolor=fc if (self.fill_enabled and self.hatch) else "none",
                linewidth=0.0,
                alpha=self.fill_alpha if self.fill_enabled else 0.0,
                hatch=_hatch_spec(self.fill_enabled, self.hatch, self.hatch_density),
                zorder=DEFAULT_MARKUP_ZORDER - 1.0,
            )
            patch._pc_non_snappable = True
            self.artists.append(patch)
            draw_edge = self.axes.axhline if is_horiz else self.axes.axvline
            has_border = self.linewidth > 0.0
            for edge_val in (lo, hi):
                edge = draw_edge(
                    edge_val,
                    color=self.color,
                    linewidth=self.linewidth if has_border else 0.5,
                    linestyle=self.linestyle,
                    alpha=self.alpha if has_border else 0.0,
                    zorder=DEFAULT_MARKUP_ZORDER - 0.5 if has_border else DEFAULT_MARKUP_ZORDER - 1.0,
                )
                edge._pc_markup = True
                edge._pc_invisible_snap = not has_border
                self.artists.append(edge)
        self._request_draw()

    def _screen_rect(self, canvas_h: float, dpr: float) -> QtCore.QRectF | None:
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None:
            return None
        lo, hi = min(self.v0, self.v1), max(self.v0, self.v1)
        if self.orientation == "horizontal":
            p0 = data_to_qt(self.axes, 1.0, lo, canvas_h, dpr)
            p1 = data_to_qt(self.axes, 1.0, hi, canvas_h, dpr)
            if p0 is None or p1 is None:
                return None
            y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            return QtCore.QRectF(st.ax_x0, y0, st.ax_x1 - st.ax_x0, max(1.0, y1 - y0))
        p0 = data_to_qt(self.axes, lo, 1.0, canvas_h, dpr)
        p1 = data_to_qt(self.axes, hi, 1.0, canvas_h, dpr)
        if p0 is None or p1 is None:
            return None
        x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
        return QtCore.QRectF(x0, st.ax_y0, max(1.0, x1 - x0), st.ax_y1 - st.ax_y0)

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        rect = self._screen_rect(canvas_h, dpr)
        if rect is None:
            return None
        if self.orientation == "horizontal":
            if not (rect.left() - radius_px <= x_qt <= rect.right() + radius_px):
                return None
            if rect.top() <= y_qt <= rect.bottom():
                return min(abs(y_qt - rect.top()), abs(y_qt - rect.bottom()))
            dist = min(abs(y_qt - rect.top()), abs(y_qt - rect.bottom()))
        else:
            if not (rect.top() - radius_px <= y_qt <= rect.bottom() + radius_px):
                return None
            if rect.left() <= x_qt <= rect.right():
                return min(abs(x_qt - rect.left()), abs(x_qt - rect.right()))
            dist = min(abs(x_qt - rect.left()), abs(x_qt - rect.right()))
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        rect = self._screen_rect(canvas_h, dpr)
        if rect is None:
            return
        painter.save()
        self._draw_highlight_box(painter, rect, is_dark)
        painter.restore()


def shape_bounds(shape: str, p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float, float, float]:
    """Return (x0, y0, w, h) in data coordinates for axis-aligned ShapeElement kinds."""
    if shape == "circle":
        r = max(1e-9, abs(p1[0] - p0[0]))
        return p0[0] - r, p0[1] - r, 2.0 * r, 2.0 * r
    if shape == "oval":
        rx, ry = max(1e-9, abs(p1[0] - p0[0])), max(1e-9, abs(p1[1] - p0[1]))
        return p0[0] - rx, p0[1] - ry, 2.0 * rx, 2.0 * ry
    if shape == "square":
        h = max(1e-9, abs(p1[0] - p0[0]))
        return p0[0] - h, p0[1] - h, 2.0 * h, 2.0 * h
    if shape == "square_corners":
        s = max(1e-9, max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])))
        sx = 1.0 if p1[0] >= p0[0] else -1.0
        sy = 1.0 if p1[1] >= p0[1] else -1.0
        return min(p0[0], p0[0] + sx * s), min(p0[1], p0[1] + sy * s), s, s
    x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
    y0, y1 = min(p0[1], p1[1]), max(p0[1], p1[1])
    return x0, y0, max(1e-12, x1 - x0), max(1e-12, y1 - y0)


class ShapeElement(MarkupElement):
    _DISPLAY_NAMES = {
        "rect": "Rectangle",
        "square": "Square (Center)",
        "square_corners": "Square (Corners)",
        "oval": "Oval",
        "foci_ellipse": "Ellipse (Foci)",
        "circle": "Circle",
        "triangle": "Triangle",
    }

    def __init__(
        self,
        axes,
        shape: str,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float] | None = None,
        color: str | None = None,
        linewidth: float = 1.0,
        linestyle: str = "-",
        alpha: float = 1.0,
        fill_enabled: bool = False,
        fill_color: str = "",
        fill_alpha: float = 0.2,
        hatch: str = "",
        hatch_density: int = 1,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.shape = shape if shape in self._DISPLAY_NAMES else "rect"
        self.kind = f"shape_{self.shape}"
        self.display_name = self._DISPLAY_NAMES[self.shape]
        self.p0 = (float(p0[0]), float(p0[1]))
        self.p1 = (float(p1[0]), float(p1[1]))
        if self.shape == "triangle":
            if p2 is not None:
                self.p2 = (float(p2[0]), float(p2[1]))
            else:
                x0, x1 = min(self.p0[0], self.p1[0]), max(self.p0[0], self.p1[0])
                y0, y1 = min(self.p0[1], self.p1[1]), max(self.p0[1], self.p1[1])
                self.p0 = (x0, y0)
                self.p1 = (x1, y0)
                self.p2 = (0.5 * (x0 + x1), y1)
        elif self.shape == "foci_ellipse":
            if p2 is not None:
                self.p2 = (float(p2[0]), float(p2[1]))
            else:
                mx, my = 0.5 * (self.p0[0] + self.p1[0]), 0.5 * (self.p0[1] + self.p1[1])
                c = max(0.5, 0.5 * math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]))
                self.p2 = (mx, my + c)
        else:
            self.p2 = None
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.fill_enabled = bool(fill_enabled)
        self.fill_color = str(fill_color)
        self.fill_alpha = float(fill_alpha)
        self.hatch = str(hatch)
        self.hatch_density = max(1, min(6, int(hatch_density)))

    @property
    def center(self) -> tuple[float, float]:
        if self.shape in ("circle", "oval", "square"):
            return self.p0
        if self.shape == "foci_ellipse":
            return (0.5 * (self.p0[0] + self.p1[0]), 0.5 * (self.p0[1] + self.p1[1]))
        if self.shape == "triangle":
            verts = self.vertices
            return (sum(v[0] for v in verts) / 3.0, sum(v[1] for v in verts) / 3.0)
        if self.shape == "square_corners":
            x0, y0, s, _ = self._bounds()
            return (x0 + 0.5 * s, y0 + 0.5 * s)
        return (0.5 * (self.p0[0] + self.p1[0]), 0.5 * (self.p0[1] + self.p1[1]))

    @center.setter
    def center(self, new_c: tuple[float, float]):
        cx, cy = self.center
        dx, dy = float(new_c[0]) - cx, float(new_c[1]) - cy
        self.p0 = (self.p0[0] + dx, self.p0[1] + dy)
        self.p1 = (self.p1[0] + dx, self.p1[1] + dy)
        if self.p2 is not None:
            self.p2 = (self.p2[0] + dx, self.p2[1] + dy)

    @property
    def radius(self) -> float:
        return max(1e-9, abs(self.p1[0] - self.p0[0]))

    @radius.setter
    def radius(self, r: float):
        r = max(1e-9, abs(float(r)))
        self.p1 = (self.p0[0] + r, self.p0[1] + r)

    @property
    def rx(self) -> float:
        return max(1e-9, abs(self.p1[0] - self.p0[0]))

    @rx.setter
    def rx(self, v: float):
        self.p1 = (self.p0[0] + max(1e-9, abs(float(v))), self.p1[1])

    @property
    def ry(self) -> float:
        return max(1e-9, abs(self.p1[1] - self.p0[1]))

    @ry.setter
    def ry(self, v: float):
        self.p1 = (self.p1[0], self.p0[1] + max(1e-9, abs(float(v))))

    @property
    def side(self) -> float:
        return max(1e-9, 2.0 * abs(self.p1[0] - self.p0[0]))

    @side.setter
    def side(self, s: float):
        h = 0.5 * max(1e-9, abs(float(s)))
        self.p1 = (self.p0[0] + h, self.p0[1] + h)

    @property
    def rect_width(self) -> float:
        return max(1e-9, abs(self.p1[0] - self.p0[0]))

    @rect_width.setter
    def rect_width(self, w: float):
        cx = 0.5 * (self.p0[0] + self.p1[0])
        h = 0.5 * max(1e-9, abs(float(w)))
        self.p0 = (cx - h, self.p0[1])
        self.p1 = (cx + h, self.p1[1])

    @property
    def rect_height(self) -> float:
        return max(1e-9, abs(self.p1[1] - self.p0[1]))

    @rect_height.setter
    def rect_height(self, ht: float):
        cy = 0.5 * (self.p0[1] + self.p1[1])
        h = 0.5 * max(1e-9, abs(float(ht)))
        self.p0 = (self.p0[0], cy - h)
        self.p1 = (self.p1[0], cy + h)

    @property
    def vertices(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        return (self.p0, self.p1, self.p2 or self.p1)

    def foci_params(self) -> tuple[float, float, float, float, float]:
        """Return (cx, cy, semi_major_a, semi_minor_b, angle_deg) from foci p0, p1 and point p2."""
        f1, f2, pt = self.p0, self.p1, self.p2 or self.p1
        cx, cy = 0.5 * (f1[0] + f2[0]), 0.5 * (f1[1] + f2[1])
        dx, dy = f2[0] - f1[0], f2[1] - f1[1]
        c = 0.5 * math.hypot(dx, dy)
        sum_d = math.hypot(pt[0] - f1[0], pt[1] - f1[1]) + math.hypot(pt[0] - f2[0], pt[1] - f2[1])
        a = max(c + 1e-6, 0.5 * sum_d)
        b = math.sqrt(max(1e-12, a * a - c * c))
        angle_deg = math.degrees(math.atan2(dy, dx)) if c > 1e-12 else 0.0
        return cx, cy, a, b, angle_deg

    def _perimeter_points(self, n: int = 97) -> list[tuple[float, float]]:
        theta = np.linspace(0.0, 2.0 * math.pi, n)
        if self.shape == "foci_ellipse":
            cx, cy, a, b, angle_deg = self.foci_params()
            rad = math.radians(angle_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            out = []
            for t in theta:
                lx, ly = a * float(math.cos(t)), b * float(math.sin(t))
                out.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
            return out
        x0, y0, w, h = self._bounds()
        cx, cy = x0 + w * 0.5, y0 + h * 0.5
        return [(cx + 0.5 * w * float(math.cos(t)), cy + 0.5 * h * float(math.sin(t))) for t in theta]

    def reposition_modes(self) -> list[tuple[str, str]]:
        if self.shape == "circle":
            return [("move_center", "Move Center"), ("move_radius", "Set Radius")]
        if self.shape == "oval":
            return [("move_center", "Move Center"), ("move_radii", "Resize Axes")]
        if self.shape == "foci_ellipse":
            return [
                ("move_center", "Move"),
                ("move_v0", "Move F1"),
                ("move_v1", "Move F2"),
                ("move_v2", "Set Edge"),
            ]
        if self.shape == "square":
            return [("move_center", "Move Center"), ("move_size", "Resize Side")]
        if self.shape == "triangle":
            return [
                ("move_center", "Move"),
                ("move_v0", "Move V1"),
                ("move_v1", "Move V2"),
                ("move_v2", "Move V3"),
            ]
        return [("move_center", "Move"), ("move_p0", "Move Corner 1"), ("move_p1", "Move Corner 2")]

    def snapshot(self) -> dict:
        return {
            "shape": self.shape,
            "p0": self.p0,
            "p1": self.p1,
            "p2": self.p2,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "fill_enabled": self.fill_enabled,
            "fill_color": self.fill_color,
            "fill_alpha": self.fill_alpha,
            "hatch": self.hatch,
            "hatch_density": self.hatch_density,
        }

    def _bounds(self) -> tuple[float, float, float, float]:
        return shape_bounds(self.shape, self.p0, self.p1)

    def apply(self):
        self._clear_artists()
        x0, y0, w, h = self._bounds()
        stroke_kw = {
            "edgecolor": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "facecolor": "none",
            "zorder": DEFAULT_MARKUP_ZORDER,
        }

        def _make_patch(**kw):
            if self.shape in ("rect", "square", "square_corners"):
                return mpatches.Rectangle((x0, y0), w, h, **kw)
            if self.shape in ("oval", "circle"):
                return mpatches.Ellipse((x0 + w * 0.5, y0 + h * 0.5), w, h, **kw)
            if self.shape == "foci_ellipse":
                cx, cy, a, b, angle_deg = self.foci_params()
                return mpatches.Ellipse((cx, cy), 2.0 * a, 2.0 * b, angle=angle_deg, **kw)
            return mpatches.Polygon(list(self.vertices), closed=True, **kw)

        with self._preserve_axes_limits():
            if self.fill_enabled:
                fc = self.fill_color or self.color
                fill_patch = _make_patch(
                    facecolor=fc,
                    edgecolor=fc if self.hatch else "none",
                    linewidth=0.0,
                    alpha=self.fill_alpha,
                    hatch=_hatch_spec(self.fill_enabled, self.hatch, self.hatch_density),
                    zorder=DEFAULT_MARKUP_ZORDER - 1.0,
                )
                fill_patch._pc_non_snappable = True
                self.axes.add_patch(fill_patch)
                self.artists.append(fill_patch)
            outline = _make_patch(**stroke_kw)
            outline._pc_non_snappable = True
            self.axes.add_patch(outline)
            self.artists.append(outline)

            # Invisible snappable geometry: edges/perimeter + corners/vertices + center (+ foci).
            if self.shape == "triangle":
                pts = [*self.vertices, self.vertices[0]]
            elif self.shape in ("rect", "square", "square_corners"):
                pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)]
            else:
                pts = self._perimeter_points()
            (snap_line,) = self.axes.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                linestyle="-",
                marker="o" if self.shape in ("rect", "square", "square_corners", "triangle") else "None",
                alpha=0.0,
                zorder=DEFAULT_MARKUP_ZORDER - 1.0,
            )
            snap_line._pc_markup = True
            snap_line._pc_invisible_snap = True
            self.artists.append(snap_line)

            cx_s, cy_s = self.center
            snap_pts = [(cx_s, cy_s)]
            if self.shape == "foci_ellipse":
                snap_pts.extend((self.p0, self.p1))
            (snap_center,) = self.axes.plot(
                [p[0] for p in snap_pts],
                [p[1] for p in snap_pts],
                linestyle="None",
                marker="o",
                alpha=0.0,
                zorder=DEFAULT_MARKUP_ZORDER - 1.0,
            )
            snap_center._pc_markup = True
            snap_center._pc_invisible_snap = True
            self.artists.append(snap_center)
        self._request_draw()

    def _screen_rect(self, canvas_h: float, dpr: float) -> QtCore.QRectF | None:
        x0, y0, w, h = self._bounds()
        p0 = data_to_qt(self.axes, x0, y0, canvas_h, dpr)
        p1 = data_to_qt(self.axes, x0 + w, y0 + h, canvas_h, dpr)
        if p0 is None or p1 is None:
            return None
        return QtCore.QRectF(
            min(p0[0], p1[0]),
            min(p0[1], p1[1]),
            max(1.0, abs(p1[0] - p0[0])),
            max(1.0, abs(p1[1] - p0[1])),
        )

    def _screen_triangle(self, canvas_h: float, dpr: float):
        pts = [data_to_qt(self.axes, v[0], v[1], canvas_h, dpr) for v in self.vertices]
        return pts if all(p is not None for p in pts) else None

    def _screen_foci_ring(self, canvas_h: float, dpr: float):
        pts = [data_to_qt(self.axes, p[0], p[1], canvas_h, dpr) for p in self._perimeter_points(65)]
        return pts if all(p is not None for p in pts) else None

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        if self.shape in ("foci_ellipse", "circle", "oval"):
            pts = self._screen_foci_ring(canvas_h, dpr)
            if pts is None:
                return None
            d = min(
                _point_to_segment_dist(x_qt, y_qt, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
                for i in range(len(pts) - 1)
            )
            if d <= radius_px:
                return d
            if self.fill_enabled:
                poly = QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in pts])
                if poly.containsPoint(QtCore.QPointF(x_qt, y_qt), QtCore.Qt.FillRule.OddEvenFill):
                    return radius_px * 0.8
            return None
        if self.shape == "triangle":
            pts = self._screen_triangle(canvas_h, dpr)
            if pts is None:
                return None
            d = min(
                _point_to_segment_dist(x_qt, y_qt, pts[i][0], pts[i][1], pts[(i + 1) % 3][0], pts[(i + 1) % 3][1])
                for i in range(3)
            )
            if d <= radius_px:
                return d
            if self.fill_enabled:
                poly = QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in pts])
                if poly.containsPoint(QtCore.QPointF(x_qt, y_qt), QtCore.Qt.FillRule.OddEvenFill):
                    return radius_px * 0.8
            return None
        rect = self._screen_rect(canvas_h, dpr)
        if rect is None:
            return None
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
        if not (l - radius_px <= x_qt <= r + radius_px and t - radius_px <= y_qt <= b + radius_px):
            return None
        d = min(
            _point_to_segment_dist(x_qt, y_qt, l, t, r, t),
            _point_to_segment_dist(x_qt, y_qt, r, t, r, b),
            _point_to_segment_dist(x_qt, y_qt, r, b, l, b),
            _point_to_segment_dist(x_qt, y_qt, l, b, l, t),
        )
        if d <= radius_px:
            return d
        if self.fill_enabled and rect.contains(x_qt, y_qt):
            return radius_px * 0.8
        return None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        tint = QtGui.QColor(244, 244, 245, 18) if is_dark else QtGui.QColor(24, 24, 27, 11)
        painter.setBrush(tint)
        painter.setPen(self._highlight_pen(is_dark, 1.2, dashed=True))
        if self.shape == "foci_ellipse":
            pts = self._screen_foci_ring(canvas_h, dpr)
            if pts is not None:
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in pts]))
            for fp in (self.p0, self.p1):
                qp = data_to_qt(self.axes, fp[0], fp[1], canvas_h, dpr)
                if qp is not None:
                    self._draw_highlight_handle(painter, qp, is_dark, 3.0)
        elif self.shape == "triangle":
            pts = self._screen_triangle(canvas_h, dpr)
            if pts is not None:
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in pts]))
                for pt in pts:
                    self._draw_highlight_handle(painter, pt, is_dark, 3.2)
        else:
            rect = self._screen_rect(canvas_h, dpr)
            if rect is not None:
                if self.shape in ("oval", "circle"):
                    painter.drawEllipse(rect)
                else:
                    painter.drawRoundedRect(rect, 1.0, 1.0)
        painter.restore()


class DiagonalMeasurementElement(MarkupElement):
    kind = "measure_d"
    display_name = "Diagonal Measurement"

    def __init__(
        self,
        axes,
        ref: tuple[float, float],
        study: tuple[float, float],
        color: str | None = None,
        linewidth: float = 0.75,
        fontsize: float = 8.0,
        decimals: int = 3,
        show_dx: bool = True,
        show_dy: bool = True,
        show_dist: bool = True,
        show_slope: bool = False,
        show_angle: bool = False,
        show_inv_dx: bool = False,
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        alpha: float = 1.0,
        arrowstyle: str = "-|>",
        show_pivots: bool = False,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.ref = (float(ref[0]), float(ref[1]))
        self.study = (float(study[0]), float(study[1]))
        self.linewidth = float(linewidth)
        self.fontsize = float(fontsize)
        self.decimals = int(decimals)
        self.show_dx = bool(show_dx)
        self.show_dy = bool(show_dy)
        self.show_dist = bool(show_dist)
        self.show_slope = bool(show_slope)
        self.show_angle = bool(show_angle)
        self.show_inv_dx = bool(show_inv_dx)
        self.show_pivots = bool(show_pivots)
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)
        self.arrowstyle = arrowstyle

    def metrics(self) -> dict[str, float | None]:
        dx = self.study[0] - self.ref[0]
        dy = self.study[1] - self.ref[1]
        dist = math.hypot(dx, dy)
        slope = None if abs(dx) <= 1e-15 else dy / dx
        angle = math.degrees(math.atan2(dy, dx))
        inv_dx = None if abs(dx) <= 1e-15 else 1.0 / dx
        return {"dx": dx, "dy": dy, "dist": dist, "slope": slope, "angle": angle, "inv_dx": inv_dx}

    def formatted_text(self) -> str:
        m = self.metrics()
        d = self.decimals
        lines = []
        if self.show_dx:
            lines.append(f"\u0394x = {m['dx']:+.{d}f}")
        if self.show_dy:
            lines.append(f"\u0394y = {m['dy']:+.{d}f}")
        if self.show_dist:
            lines.append(f"d  = {m['dist']:.{d}f}")
        if self.show_slope:
            lines.append("m  = \u221e" if m["slope"] is None else f"m  = {m['slope']:.{d}f}")
        if self.show_angle:
            lines.append(f"\u03b8  = {m['angle']:.1f}\u00b0")
        if self.show_inv_dx:
            lines.append("1/\u0394x = \u221e" if m["inv_dx"] is None else f"1/\u0394x = {m['inv_dx']:.{d}f}")
        return "\n".join(lines)

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move_ref", "Move Ref"), ("move_study", "Move Study")]

    def snapshot(self) -> dict:
        return {
            "ref": self.ref,
            "study": self.study,
            "color": self.color,
            "linewidth": self.linewidth,
            "fontsize": self.fontsize,
            "decimals": self.decimals,
            "show_dx": self.show_dx,
            "show_dy": self.show_dy,
            "show_dist": self.show_dist,
            "show_slope": self.show_slope,
            "show_angle": self.show_angle,
            "show_inv_dx": self.show_inv_dx,
            "show_pivots": self.show_pivots,
            "box_visible": self.box_visible,
            "box_outline": self.box_outline,
            "box_shape": self.box_shape,
            "box_linewidth": self.box_linewidth,
            "alpha": self.alpha,
            "arrowstyle": self.arrowstyle,
        }

    def apply(self):
        self._clear_artists()
        with self._preserve_axes_limits():
            (pts,) = self.axes.plot(
                [self.ref[0], self.study[0]],
                [self.ref[1], self.study[1]],
                linestyle="None",
                marker="o",
                markersize=3.5,
                color=self.color,
                alpha=self.alpha if self.show_pivots else 0.0,
                zorder=DEFAULT_MARKUP_ZORDER + 0.04,
            )
            pts._pc_markup = True
            pts._pc_invisible_snap = not self.show_pivots
            self.artists.append(pts)
            if self.ref != self.study and self.arrowstyle != "None":
                arrow = self.axes.annotate(
                    "",
                    xy=self.study,
                    xytext=self.ref,
                    xycoords="data",
                    textcoords="data",
                    annotation_clip=False,
                    arrowprops={
                        "arrowstyle": self.arrowstyle,
                        "color": self.color,
                        "linewidth": self.linewidth,
                        "alpha": self.alpha,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=DEFAULT_MARKUP_ZORDER + 0.05,
                )
                if arrow.arrow_patch is not None:
                    arrow.arrow_patch.set_clip_box(self.axes.bbox)
                    arrow.arrow_patch.set_clip_on(True)
                self.artists.append(arrow)
            text = self.formatted_text()
            if text:
                mid = (
                    scale_midpoint(self.axes, self.ref[0], self.study[0], is_x=True),
                    scale_midpoint(self.axes, self.ref[1], self.study[1], is_x=False),
                )
                bbox = (
                    build_label_bbox(self.axes, self.alpha, outline=self.box_outline, shape=self.box_shape, linewidth=self.box_linewidth)
                    if self.box_visible
                    else None
                )
                lbl = self.axes.annotate(
                    text,
                    xy=mid,
                    xycoords="data",
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    multialignment="left",
                    fontfamily="monospace",
                    color=self.color,
                    fontsize=self.fontsize,
                    alpha=self.alpha,
                    bbox=bbox,
                    parse_math=safe_parse_math(text, self.axes.figure),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(lbl)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        best = None
        if self.artists and isinstance(self.artists[-1], Text):
            td = _text_artist_hit(self.artists[-1], x_qt, y_qt, canvas_h, dpr)
            if td is not None and td <= radius_px:
                best = td
        p0 = data_to_qt(self.axes, self.ref[0], self.ref[1], canvas_h, dpr)
        p1 = data_to_qt(self.axes, self.study[0], self.study[1], canvas_h, dpr)
        if p0 is not None and p1 is not None:
            sd = _point_to_segment_dist(x_qt, y_qt, p0[0], p0[1], p1[0], p1[1])
            if sd <= radius_px and (best is None or sd < best):
                best = sd
        return best

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        p0 = data_to_qt(self.axes, self.ref[0], self.ref[1], canvas_h, dpr)
        p1 = data_to_qt(self.axes, self.study[0], self.study[1], canvas_h, dpr)
        if p0 is None or p1 is None:
            return
        painter.save()
        self._draw_highlight_halo_line(painter, QtCore.QLineF(p0[0], p0[1], p1[0], p1[1]), is_dark)
        self._draw_highlight_handle(painter, p0, is_dark, 3.5)
        self._draw_highlight_handle(painter, p1, is_dark, 3.5)
        painter.restore()


def _serialize_value(v):
    if isinstance(v, tuple):
        return [_serialize_value(i) for i in v]
    if isinstance(v, list):
        return [_serialize_value(i) for i in v]
    return v


def serialize_element(elem: MarkupElement) -> dict:
    return {"kind": elem.kind, "state": {k: _serialize_value(v) for k, v in elem.snapshot().items()}}


def deserialize_element(axes, record: dict) -> MarkupElement | None:
    kind = record.get("kind", "")
    st = dict(record.get("state") or {})
    if kind == "hline":
        return HLineElement(axes, **st)
    if kind == "vline":
        return VLineElement(axes, **st)
    if kind == "axline":
        return AxLineElement(axes, **st)
    if kind == "polyline":
        return PolylineElement(axes, **st)
    if kind == "point":
        return PointElement(axes, **st)
    if kind == "callout":
        return CalloutElement(axes, **st)
    if kind == "text":
        return TextElement(axes, **st)
    if kind in ("measure_v", "measure_h"):
        return MeasurementElement(axes, **st)
    if kind == "measure_d":
        return DiagonalMeasurementElement(axes, **st)
    if kind in ("hspan", "vspan"):
        return SpanElement(axes, **st)
    if kind.startswith("shape_"):
        return ShapeElement(axes, **st)
    return None


class MarkupStore:
    _MAX_UNDO = 50

    def __init__(self, on_change=None):
        self.elements: list[MarkupElement] = []
        self._undo_stack: list[tuple[str, object]] = []
        self._on_change = on_change

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def _notify(self):
        if self._on_change is not None:
            self._on_change()

    def _push_undo(self, kind: str, payload):
        self._undo_stack.append((kind, payload))
        if len(self._undo_stack) > self._MAX_UNDO:
            self._undo_stack.pop(0)

    def push_snapshot(self, elem: MarkupElement, backup: dict | None = None):
        self._push_undo("edit", (elem, backup if backup is not None else elem.snapshot()))

    def add(self, elem: MarkupElement):
        self.elements.append(elem)
        self._push_undo("add", elem)
        self._notify()

    def remove(self, elem: MarkupElement):
        changed = elem in self.elements
        if changed:
            idx = self.elements.index(elem)
            self.elements.pop(idx)
            self._push_undo("remove", [(idx, elem)])
        elem.remove()
        if changed:
            self._notify()

    def clear(self):
        if self.elements:
            self._push_undo("remove", list(enumerate(self.elements)))
        for elem in list(self.elements):
            elem.remove()
        if self.elements:
            self.elements.clear()
            self._notify()

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        kind, payload = self._undo_stack.pop()
        if kind == "remove":
            for idx, elem in sorted(payload, key=lambda pair: pair[0]):
                if elem not in self.elements:
                    self.elements.insert(min(idx, len(self.elements)), elem)
                elem.apply()
            self._notify()
            return True
        if kind == "add":
            if payload in self.elements:
                self.elements.remove(payload)
            payload.remove()
            self._notify()
            return True
        if kind == "edit":
            elem, snap = payload
            elem.restore(snap)
            elem.apply()
            self._notify()
            return True
        return False

    def hit_test(
        self, x_qt: float, y_qt: float, canvas_h: float, dpr: float, radius_px: float = 10.0
    ) -> MarkupElement | None:
        best_elem = None
        best_dist = float("inf")
        for elem in reversed(self.elements):
            dist = elem.hit_test(x_qt, y_qt, canvas_h, dpr, radius_px=radius_px)
            if dist is not None and dist < best_dist:
                best_dist = dist
                best_elem = elem
        return best_elem

    def release(self):
        self.elements.clear()
        self._undo_stack.clear()
        self._on_change = None
