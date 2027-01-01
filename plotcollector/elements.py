from contextlib import contextmanager
import copy
import math

import numpy as np
from matplotlib.backends.qt_compat import QtCore, QtGui

from .spatial import ScaleTransform, plot_is_dark

LINESTYLES = ("-", "--", ":", "-.")
MARKERS = ("o", "s", "^", "D", "x", "+", ".", "None")
ARROWSTYLES = ("->", "-|>", "-", "fancy")
DEFAULT_MARKUP_ZORDER = 10.0


def qt_to_data(ax, x_qt: float, y_qt: float, canvas_h: float, dpr: float) -> tuple[float, float] | None:
    st = ScaleTransform.from_axes(ax, canvas_h, dpr)
    if st is None:
        return None
    sx = (x_qt - st.bx) / st.sx
    sy = (y_qt - st.by) / st.sy
    if ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
        return float(sx), float(sy)
    pt = ax.transScale.inverted().transform([[sx, sy]])[0]
    if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
        return None
    return float(pt[0]), float(pt[1])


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


def _label_bbox(ax, alpha: float):
    is_dark = plot_is_dark(ax.figure, (ax,))
    return {
        "boxstyle": "round,pad=0.3",
        "facecolor": "#0F172A" if is_dark else "#FFFFFF",
        "edgecolor": "#475569" if is_dark else "#CBD5E1",
        "alpha": min(0.92, alpha),
        "linewidth": 0.8,
    }


def _text_artist_hit(artist, x_qt: float, y_qt: float, canvas_h: float, dpr: float, pad: float = 6.0):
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
        bbox = artist.get_window_extent(renderer=renderer)
    except Exception:
        return None
    x0 = float(bbox.x0) / dpr - pad
    x1 = float(bbox.x1) / dpr + pad
    y0 = float(canvas_h) - float(bbox.y1) / dpr - pad
    y1 = float(canvas_h) - float(bbox.y0) / dpr + pad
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
        return [("move", "Reposition")]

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
        linewidth: float = 1.5,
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
            self.artists.append(line)
            if self.show_label:
                txt = self.axes.text(
                    0.99,
                    self.y,
                    self.formatted_label(),
                    transform=self.axes.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    color=self.color,
                    fontsize=8.5,
                    alpha=self.alpha,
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
        linewidth: float = 1.5,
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
            self.artists.append(line)
            if self.show_label:
                txt = self.axes.text(
                    self.x,
                    0.99,
                    self.formatted_label(),
                    transform=self.axes.get_xaxis_transform(),
                    ha="left",
                    va="top",
                    color=self.color,
                    fontsize=8.5,
                    alpha=self.alpha,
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
        linewidth: float = 1.5,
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
        linewidth: float = 1.8,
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
        return [("move_vertex", "Move Vertex"), ("redraw", "Redraw Polyline")]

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
                    bbox=_label_bbox(self.axes, self.alpha),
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
        arrowstyle: str = "->",
        alpha: float = 1.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.anchor = (float(anchor[0]), float(anchor[1]))
        self.text_pos = (float(text_pos[0]), float(text_pos[1]))
        self.text = str(text)
        self.decimals = int(decimals)
        self.fontsize = float(fontsize)
        self.box_visible = bool(box_visible)
        self.arrowstyle = arrowstyle

    def reposition_modes(self) -> list[tuple[str, str]]:
        return [("move_label", "Move Label"), ("move_anchor", "Move Anchor")]

    def formatted_text(self) -> str:
        raw = self.text.strip()
        xs = f"{self.anchor[0]:.{self.decimals}f}"
        ys = f"{self.anchor[1]:.{self.decimals}f}"
        if not raw:
            return f"({xs}, {ys})"
        if "{x}" in raw or "{y}" in raw:
            try:
                return raw.format(x=xs, y=ys)
            except (KeyError, ValueError, IndexError):
                return raw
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
            "arrowstyle": self.arrowstyle,
            "alpha": self.alpha,
        }

    def apply(self):
        self._clear_artists()
        bbox = _label_bbox(self.axes, self.alpha) if self.box_visible else None
        ann = self.axes.annotate(
            self.formatted_text(),
            xy=self.anchor,
            xytext=self.text_pos,
            xycoords="data",
            textcoords="data",
            color=self.color,
            fontsize=self.fontsize,
            alpha=self.alpha,
            bbox=bbox,
            arrowprops={
                "arrowstyle": self.arrowstyle,
                "color": self.color,
                "alpha": self.alpha,
                "linewidth": 1.4,
            },
            zorder=DEFAULT_MARKUP_ZORDER,
        )
        self.artists.append(ann)
        self._request_draw()

    def hit_test(self, x_qt, y_qt, canvas_h, dpr, radius_px=10.0):
        best = None
        if self.artists:
            td = _text_artist_hit(self.artists[0], x_qt, y_qt, canvas_h, dpr)
            if td is not None and td <= radius_px:
                best = td
        p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
        p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
        if p_a is not None and p_t is not None:
            sd = _point_to_segment_dist(x_qt, y_qt, p_a[0], p_a[1], p_t[0], p_t[1])
            if sd <= radius_px and (best is None or sd < best):
                best = sd
        elif p_a is not None:
            ad = math.hypot(x_qt - p_a[0], y_qt - p_a[1])
            if ad <= radius_px and (best is None or ad < best):
                best = ad
        return best

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        p_a = data_to_qt(self.axes, self.anchor[0], self.anchor[1], canvas_h, dpr)
        p_t = data_to_qt(self.axes, self.text_pos[0], self.text_pos[1], canvas_h, dpr)
        color = self._highlight_color(is_dark)
        painter.save()
        painter.setPen(QtGui.QPen(color, 2.5))
        if p_a is not None and p_t is not None:
            painter.drawLine(QtCore.QLineF(p_a[0], p_a[1], p_t[0], p_t[1]))
        if p_a is not None:
            painter.setBrush(color)
            painter.drawEllipse(QtCore.QPointF(p_a[0], p_a[1]), 4.5, 4.5)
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
        alpha: float = 1.0,
    ):
        super().__init__(axes, color=color, alpha=alpha)
        self.pos = (float(pos[0]), float(pos[1]))
        self.text = str(text)
        self.fontsize = float(fontsize)
        self.box_visible = bool(box_visible)

    def snapshot(self) -> dict:
        return {
            "pos": self.pos,
            "text": self.text,
            "fontsize": self.fontsize,
            "color": self.color,
            "box_visible": self.box_visible,
            "alpha": self.alpha,
        }

    def apply(self):
        self._clear_artists()
        bbox = _label_bbox(self.axes, self.alpha) if self.box_visible else None
        txt = self.axes.text(
            self.pos[0],
            self.pos[1],
            self.text,
            color=self.color,
            fontsize=self.fontsize,
            alpha=self.alpha,
            bbox=bbox,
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
        dx = max(pt[0] - x_qt, 0.0, x_qt - (pt[0] + 40.0))
        dy = max((pt[1] - 18.0) - y_qt, 0.0, y_qt - pt[1])
        dist = math.hypot(dx, dy)
        return dist if dist <= radius_px else None

    def paint_highlight(self, painter, canvas_h, dpr, is_dark):
        pt = data_to_qt(self.axes, self.pos[0], self.pos[1], canvas_h, dpr)
        if pt is None:
            return
        painter.save()
        painter.setPen(QtGui.QPen(self._highlight_color(is_dark), 2.0, QtCore.Qt.PenStyle.DashLine))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRect(QtCore.QRectF(pt[0] - 4.0, pt[1] - 20.0, 48.0, 24.0))
        painter.restore()


class MarkupStore:
    def __init__(self):
        self.elements: list[MarkupElement] = []

    def add(self, elem: MarkupElement):
        self.elements.append(elem)

    def remove(self, elem: MarkupElement):
        if elem in self.elements:
            self.elements.remove(elem)
        elem.remove()

    def clear(self):
        for elem in list(self.elements):
            elem.remove()
        self.elements.clear()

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
