from __future__ import annotations

from contextlib import contextmanager
import copy
import math

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.qt_compat import QtCore, QtGui
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from .spatial import ScaleTransform, plot_is_dark, scale_to_data

LINESTYLES = ("-", "--", ":", "-.")
MARKERS = ("o", "s", "^", "D", "x", "+", ".", "None")
ARROWSTYLES = ("->", "-|>", "-", "fancy", "None")
TAB10_COLORS: tuple[str, ...] = tuple(mcolors.TABLEAU_COLORS.values())
MEASURE_DISPLAY_MODES = (
    ("both", "Delta & %"),
    ("delta", "Delta only"),
    ("pct", "% only"),
)
BOX_SHAPES = (
    ("rounded", "Rounded"),
    ("square", "Square"),
    ("pill", "Pill"),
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
        if is_x:
            pts = ax.transScale.transform([[a, 1.0], [b, 1.0]])
            mid = 0.5 * (float(pts[0, 0]) + float(pts[1, 0]))
            res = float(ax.transScale.inverted().transform([[mid, pts[0, 1]]])[0, 0])
        else:
            pts = ax.transScale.transform([[1.0, a], [1.0, b]])
            mid = 0.5 * (float(pts[0, 1]) + float(pts[1, 1]))
            res = float(ax.transScale.inverted().transform([[pts[0, 0], mid]])[0, 1])
        if math.isfinite(res):
            return res
    except Exception:
        pass
    return 0.5 * (a + b)


def format_measurement_text(
    orientation: str,
    ref_val: float,
    study_val: float,
    decimals: int = 3,
    pct_decimals: int = 2,
    display_mode: str = "both",
    label_text: str = "",
) -> str:
    axis_sym = "\u0394y" if orientation == "vertical" else "\u0394x"
    d_str = f"{(study_val - ref_val):+.{decimals}f}"
    pct = None if abs(ref_val) <= 1e-15 else (study_val / ref_val - 1.0) * 100.0
    p_str = f"{pct:+.{pct_decimals}f}%" if pct is not None else "N/A"
    raw = label_text.strip()
    if raw:
        try:
            return raw.format(
                delta=d_str,
                pct=p_str,
                ref=f"{ref_val:.{decimals}f}",
                study=f"{study_val:.{decimals}f}",
            )
        except (KeyError, ValueError, IndexError):
            return label_text
    if display_mode == "delta":
        return f"{axis_sym} = {d_str}"
    if display_mode == "pct":
        return p_str
    prefix = f"{axis_sym} = "
    return f"{prefix}{d_str}\n{' ' * len(prefix)}{p_str}" if pct is not None else f"{prefix}{d_str}"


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
        return QtGui.QColor("#38BDF8") if is_dark else QtGui.QColor("#2563EB")


class HLineElement(MarkupElement):
    kind = "hline"
    display_name = "Horizontal Line"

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
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.y = float(y)
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.show_label = bool(show_label)
        self.decimals = int(decimals)
        self.label_text = str(label_text)

    def formatted_label(self) -> str:
        return self.label_text.strip() or f"y = {self.y:.{self.decimals}f}"

    def snapshot(self) -> dict:
        return {
            "y": self.y,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "show_label": self.show_label,
            "decimals": self.decimals,
            "label_text": self.label_text,
        }

    def apply(self):
        self._clear_artists()
        with self._preserve_axes_limits():
            line = self.axes.axhline(
                self.y,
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
                txt = self.axes.text(
                    0.99,
                    self.y,
                    label,
                    transform=self.axes.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    color=self.color,
                    fontsize=8.5,
                    alpha=self.alpha,
                    parse_math=safe_parse_math(label, self.axes.figure),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(txt)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None or not (st.ax_x0 - radius_px <= x_qt <= st.ax_x1 + radius_px):
            return None
        pt = data_to_qt(self.axes, 1.0, self.y, canvas_h, dpr)
        if pt is None or not (st.ax_y0 - radius_px <= pt[1] <= st.ax_y1 + radius_px):
            return None
        dist = abs(y_qt - pt[1])
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        pt = data_to_qt(self.axes, 1.0, self.y, canvas_h, dpr)
        if st is None or pt is None or not (st.ax_y0 <= pt[1] <= st.ax_y1):
            return
        painter.save()
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 3.0))
        painter.drawLine(QtCore.QLineF(st.ax_x0, pt[1], st.ax_x1, pt[1]))
        painter.restore()


class VLineElement(MarkupElement):
    kind = "vline"
    display_name = "Vertical Line"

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
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.x = float(x)
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.show_label = bool(show_label)
        self.decimals = int(decimals)
        self.label_text = str(label_text)

    def formatted_label(self) -> str:
        return self.label_text.strip() or f"x = {self.x:.{self.decimals}f}"

    def snapshot(self) -> dict:
        return {
            "x": self.x,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
            "show_label": self.show_label,
            "decimals": self.decimals,
            "label_text": self.label_text,
        }

    def apply(self):
        self._clear_artists()
        with self._preserve_axes_limits():
            line = self.axes.axvline(
                self.x,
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
                txt = self.axes.text(
                    self.x,
                    0.99,
                    label,
                    transform=self.axes.get_xaxis_transform(),
                    ha="left",
                    va="top",
                    color=self.color,
                    fontsize=8.5,
                    alpha=self.alpha,
                    parse_math=safe_parse_math(label, self.axes.figure),
                    zorder=DEFAULT_MARKUP_ZORDER + 0.1,
                )
                self.artists.append(txt)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None or not (st.ax_y0 - radius_px <= y_qt <= st.ax_y1 + radius_px):
            return None
        pt = data_to_qt(self.axes, self.x, 1.0, canvas_h, dpr)
        if pt is None or not (st.ax_x0 - radius_px <= pt[0] <= st.ax_x1 + radius_px):
            return None
        dist = abs(x_qt - pt[0])
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        pt = data_to_qt(self.axes, self.x, 1.0, canvas_h, dpr)
        if st is None or pt is None or not (st.ax_x0 <= pt[0] <= st.ax_x1):
            return
        painter.save()
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 3.0))
        painter.drawLine(QtCore.QLineF(pt[0], st.ax_y0, pt[0], st.ax_y1))
        painter.restore()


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
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.linewidth = float(linewidth)
        self.linestyle = linestyle

    def snapshot(self) -> dict:
        return {
            "p1": self.p1,
            "p2": self.p2,
            "color": self.color,
            "linewidth": self.linewidth,
            "linestyle": self.linestyle,
            "alpha": self.alpha,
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
        pts = self._screen_endpoints(canvas_h, dpr)
        if pts is None:
            return None
        dist = _point_to_segment_dist(x_qt, y_qt, *pts)
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        pts = self._screen_endpoints(canvas_h, dpr)
        if pts is None:
            return
        painter.save()
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 3.0))
        painter.drawLine(QtCore.QLineF(*pts))
        painter.restore()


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
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.points = [(float(x), float(y)) for x, y in points]
        self.linewidth = float(linewidth)
        self.linestyle = linestyle
        self.marker = marker
        self.markersize = float(markersize)
        self.closed = bool(closed)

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
        color = self._highlight_color(is_dark)
        painter.save()
        painter.setPen(QtGui.QPen(color, 3.0))
        painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts]))
        painter.setBrush(color)
        for x, y in pts:
            painter.drawEllipse(QtCore.QPointF(x, y), 3.5, 3.5)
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
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.x = float(x)
        self.y = float(y)
        self.marker = marker
        self.markersize = float(markersize)
        self.show_coords = bool(show_coords)
        self.decimals = int(decimals)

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
                    fontsize=8.5,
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
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 2.5))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QPointF(pt[0], pt[1]), self.markersize + 4.0, self.markersize + 4.0)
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
        fontsize: float = 9.5,
        color: str | None = None,
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        arrowstyle: str = "->",
        linewidth: float = 0.75,
        alpha: float = 1.0,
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
            try:
                return self.text.format(x=xs, y=ys)
            except (KeyError, ValueError, IndexError):
                return self.text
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
        color = self._highlight_color(is_dark)
        rect = _text_artist_qt_rect(self.artists[0], canvas_h, dpr) if self.artists else None
        painter.save()
        if self.arrowstyle != "None":
            seg = self._arrow_screen_segment(canvas_h, dpr)
            painter.setPen(QtGui.QPen(color, 2.5))
            if seg is not None:
                p_a, p_end = seg
                painter.drawLine(QtCore.QLineF(p_a[0], p_a[1], p_end[0], p_end[1]))
            p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
            if p_a is not None:
                painter.setBrush(color)
                painter.drawEllipse(QtCore.QPointF(p_a[0], p_a[1]), 4.5, 4.5)
        painter.setPen(QtGui.QPen(color, 2.0, QtCore.Qt.PenStyle.DashLine))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        if rect is not None:
            painter.drawRect(rect.adjusted(-2.0, -2.0, 2.0, 2.0))
        else:
            p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
            if p_t is not None:
                n_lines = max(1, self.formatted_text().count("\n") + 1)
                h = 18.0 * n_lines + 6.0
                painter.drawRect(QtCore.QRectF(p_t[0] - 4.0, p_t[1] - h + 4.0, 52.0, h))
        painter.restore()


class TextElement(MarkupElement):
    kind = "text"
    display_name = "Text Note"

    def __init__(
        self,
        axes,
        pos: tuple[float, float],
        text: str = "Note",
        fontsize: float = 10.0,
        color: str | None = None,
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        alpha: float = 1.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.pos = (float(pos[0]), float(pos[1]))
        self.text = str(text)
        self.fontsize = float(fontsize)
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)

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
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 2.0, QtCore.Qt.PenStyle.DashLine))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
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
        fontsize: float = 7.5,
        decimals: int = 3,
        pct_decimals: int = 2,
        display_mode: str = "both",
        box_visible: bool = True,
        box_outline: bool = False,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        label_text: str = "",
        alpha: float = 1.0,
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
        self.display_mode = display_mode if display_mode in ("both", "delta", "pct") else "both"
        self.box_visible = bool(box_visible)
        self.box_outline = bool(box_outline)
        self.box_shape = box_shape if box_shape in _BOXSTYLE_MAP else "rounded"
        self.box_linewidth = float(box_linewidth)
        self.label_text = str(label_text)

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
            display_mode=self.display_mode,
            label_text=self.label_text,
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
            "display_mode": self.display_mode,
            "box_visible": self.box_visible,
            "box_outline": self.box_outline,
            "box_shape": self.box_shape,
            "box_linewidth": self.box_linewidth,
            "label_text": self.label_text,
            "alpha": self.alpha,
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
            w_lw = max(0.5, self.linewidth * 0.65)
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
                alpha=self.alpha,
                zorder=DEFAULT_MARKUP_ZORDER + 0.02,
            )
            pts._pc_non_snappable = True
            self.artists.append(pts)

            if bar[0] != bar[1]:
                arrow = self.axes.annotate(
                    "",
                    xy=bar[1],
                    xytext=bar[0],
                    xycoords="data",
                    textcoords="data",
                    annotation_clip=False,
                    arrowprops={
                        "arrowstyle": "<->",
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

            offset = (8, 0) if vertical else (0, 8)
            ha = "left" if vertical else "center"
            va = "center" if vertical else "bottom"
            bbox = (
                build_label_bbox(self.axes, self.alpha, outline=self.box_outline, shape=self.box_shape, linewidth=self.box_linewidth)
                if self.box_visible
                else None
            )
            text = self.formatted_text()
            lbl = self.axes.annotate(
                text,
                xy=label_pos,
                xycoords="data",
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va=va,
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
        st = ScaleTransform.from_axes(self.axes, canvas_h, dpr)
        if st is None or not (
            st.ax_x0 - radius_px <= x_qt <= st.ax_x1 + radius_px
            and st.ax_y0 - radius_px <= y_qt <= st.ax_y1 + radius_px
        ):
            return None
        best = None
        if self.artists:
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
        color = self._highlight_color(is_dark)
        painter.save()
        painter.setPen(QtGui.QPen(color, 2.5))
        for seg in (bar, w1, w2):
            p0 = data_to_qt(self.axes, seg[0][0], seg[0][1], canvas_h, dpr)
            p1 = data_to_qt(self.axes, seg[1][0], seg[1][1], canvas_h, dpr)
            if p0 is not None and p1 is not None:
                painter.drawLine(QtCore.QLineF(p0[0], p0[1], p1[0], p1[1]))
        painter.setBrush(color)
        for pt_d in (self.ref, self.study):
            pq = data_to_qt(self.axes, pt_d[0], pt_d[1], canvas_h, dpr)
            if pq is not None:
                painter.drawEllipse(QtCore.QPointF(pq[0], pq[1]), 4.0, 4.0)
        painter.restore()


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
