import sys

import numpy as np
from matplotlib.backends.qt_compat import QtCore, QtGui
from matplotlib.collections import PathCollection

from .spatial import (
    AxesSpatialCache,
    NO_LINE_STYLES,
    NO_MARKERS,
    ScaleTransform,
    axes_at_point,
    extract_artist_rgba,
    has_non_vector_artists,
    plot_is_dark,
)

DEFAULT_RADIUS = 92
ZOOM_LEVELS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
DEFAULT_ZOOM_INDEX = 3
VECTOR_DRAW_LIMIT = 1_500
WIN_SCAN_LCTRL = 29

_PEN_STYLE_MAP = {
    "--": QtCore.Qt.PenStyle.DashLine,
    ":": QtCore.Qt.PenStyle.DotLine,
    "-.": QtCore.Qt.PenStyle.DashDotLine,
    "dashed": QtCore.Qt.PenStyle.DashLine,
    "dotted": QtCore.Qt.PenStyle.DotLine,
    "dashdot": QtCore.Qt.PenStyle.DashDotLine,
}


def is_left_ctrl_event(event: QtGui.QKeyEvent) -> bool:
    if event.key() != QtCore.Qt.Key.Key_Control:
        return False
    if sys.platform == "win32":
        scan = event.nativeScanCode()
        if scan != 0:
            return scan == WIN_SCAN_LCTRL
        return True
    # X11 XK_Control_R == 0xFFE4
    if event.nativeVirtualKey() == 0xFFE4:
        return False
    return True


def _rgba_tuple_to_qcolor(rgba_u8) -> QtGui.QColor:
    return QtGui.QColor(rgba_u8[0], rgba_u8[1], rgba_u8[2], rgba_u8[3])


def _qt_pen_style(linestyle) -> QtCore.Qt.PenStyle:
    if isinstance(linestyle, str):
        return _PEN_STYLE_MAP.get(linestyle, QtCore.Qt.PenStyle.SolidLine)
    return QtCore.Qt.PenStyle.SolidLine


def _splat_points(painter, mx, my, cx, cy, radius, rgba_uniform=None, rgba_per_point=None):
    size = 2 * radius + 2
    ox = cx - radius
    oy = cy - radius
    ix = np.rint(mx - ox).astype(np.int32)
    iy = np.rint(my - oy).astype(np.int32)
    valid = (ix >= 1) & (ix < size - 1) & (iy >= 1) & (iy < size - 1)
    if not np.any(valid):
        return
    ix = ix[valid]
    iy = iy[valid]
    buf = np.zeros((size, size, 4), dtype=np.uint8)
    if rgba_per_point is not None:
        colors = rgba_per_point[valid]
        for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1), (0, 0)):
            buf[iy + dy, ix + dx] = colors
    else:
        col = np.asarray(rgba_uniform, dtype=np.uint8)
        for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1), (0, 0)):
            buf[iy + dy, ix + dx] = col
    image = QtGui.QImage(
        buf.data, size, size, size * 4, QtGui.QImage.Format.Format_RGBA8888
    )
    painter.drawImage(QtCore.QPointF(ox, oy), image)


def _pick_colors(colors, orig_idx, alpha):
    n_colors = len(colors)
    if n_colors == 0:
        return None, None
    if n_colors == 1:
        rgba = colors[0]
        if float(rgba[3]) == 0.0:
            return None, None
        a_val = float(rgba[3]) if alpha is None else float(alpha)
        u8 = (
            max(0, min(255, int(round(float(rgba[0]) * 255)))),
            max(0, min(255, int(round(float(rgba[1]) * 255)))),
            max(0, min(255, int(round(float(rgba[2]) * 255)))),
            max(0, min(255, int(round(a_val * 255)))),
        )
        return u8, None
    # Slice only visible points before checking transparency so 1M+ colormaps stay O(visible).
    picked = np.asarray(colors[orig_idx % n_colors], dtype=np.float64)
    if np.all(picked[:, 3] == 0.0):
        return None, None
    if alpha is not None:
        picked = picked.copy()
        picked[:, 3] = float(alpha)
    return None, np.clip(np.rint(picked * 255.0), 0, 255).astype(np.uint8)


def _draw_scatter_markers(
    painter,
    mx,
    my,
    cx,
    cy,
    radius,
    outline_color,
    rgba_uniform=None,
    rgba_per_point=None,
):
    count = len(mx)
    if count == 0:
        return
    if count > VECTOR_DRAW_LIMIT:
        _splat_points(
            painter,
            mx,
            my,
            cx,
            cy,
            radius,
            rgba_uniform=rgba_uniform,
            rgba_per_point=rgba_per_point,
        )
        return

    painter.save()
    outline_pen = QtGui.QPen(outline_color, 0.7)
    painter.setPen(outline_pen)
    if rgba_per_point is None:
        painter.setBrush(_rgba_tuple_to_qcolor(rgba_uniform))
        for x_val, y_val in zip(mx.tolist(), my.tolist()):
            painter.drawEllipse(QtCore.QPointF(x_val, y_val), 3.0, 3.0)
    else:
        for x_val, y_val, c in zip(mx.tolist(), my.tolist(), rgba_per_point.tolist()):
            painter.setBrush(QtGui.QColor(c[0], c[1], c[2], c[3]))
            painter.drawEllipse(QtCore.QPointF(x_val, y_val), 3.0, 3.0)
    painter.restore()


class MagnifierOverlay(QtCore.QObject):
    _index_ready = QtCore.Signal()

    def __init__(self, canvas, on_state_change=None, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        self._on_state_change = on_state_change
        self.radius = DEFAULT_RADIUS
        self._zoom_index = DEFAULT_ZOOM_INDEX
        self.active = False
        self.center: QtCore.QPointF | None = None
        self.extra_painters: list = []
        self._last_dirty: QtCore.QRect | None = None
        self._cursor_hidden = False
        self._saved_cursor: QtGui.QCursor | None = None
        self._spatial = AxesSpatialCache(on_ready=self._emit_index_ready)
        self._index_ready.connect(
            self._handle_index_ready, QtCore.Qt.ConnectionType.QueuedConnection
        )

    @property
    def zoom(self) -> float:
        return ZOOM_LEVELS[self._zoom_index]

    def _emit_index_ready(self):
        try:
            self._index_ready.emit()
        except RuntimeError:
            pass

    def _notify_state_change(self):
        if self._on_state_change is not None:
            self._on_state_change()

    def _handle_index_ready(self):
        self._notify_state_change()
        if self.active and self.center is not None:
            self._repaint_dirty(self.center)

    def _dirty_rect(self, center: QtCore.QPointF) -> QtCore.QRect:
        pad = self.radius + 10
        return QtCore.QRect(
            int(center.x()) - pad,
            int(center.y()) - pad,
            pad * 2 + 2,
            pad * 2 + 2,
        )

    def _repaint_dirty(self, center: QtCore.QPointF | None):
        if self._canvas is None:
            return
        dirty = self._dirty_rect(center) if center is not None else None
        if self._last_dirty is not None and dirty is not None:
            update_rect = self._last_dirty.united(dirty)
        else:
            update_rect = dirty if dirty is not None else self._last_dirty
        self._last_dirty = dirty
        if update_rect is not None:
            self._canvas.update(update_rect)

    def _hide_cursor(self):
        if self._on_state_change is not None:
            return
        if self._cursor_hidden or self._canvas is None:
            return
        if self._canvas.testAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor):
            self._saved_cursor = QtGui.QCursor(self._canvas.cursor())
        else:
            self._saved_cursor = None
        self._canvas.setCursor(QtCore.Qt.CursorShape.BlankCursor)
        self._cursor_hidden = True

    def _restore_cursor(self):
        if self._on_state_change is not None:
            return
        if not self._cursor_hidden or self._canvas is None:
            return
        if self._saved_cursor is not None:
            self._canvas.setCursor(self._saved_cursor)
        else:
            self._canvas.unsetCursor()
        self._saved_cursor = None
        self._cursor_hidden = False

    def activate(self, pos: QtCore.QPointF):
        self.center = QtCore.QPointF(pos)
        self.active = True
        self._hide_cursor()
        self._notify_state_change()
        self._repaint_dirty(self.center)

    def deactivate(self):
        was_active = self.active
        self.active = False
        self.center = None
        self._restore_cursor()
        if was_active:
            self._notify_state_change()
        if was_active or self._last_dirty is not None:
            self._repaint_dirty(None)

    def update_position(self, pos: QtCore.QPointF):
        if not self.active:
            return
        self.center = QtCore.QPointF(pos)
        self._repaint_dirty(self.center)

    def step_zoom(self, steps: int):
        if not steps:
            return
        new_index = max(0, min(len(ZOOM_LEVELS) - 1, self._zoom_index + steps))
        if new_index == self._zoom_index:
            return
        self._zoom_index = new_index
        self._notify_state_change()
        if self.active and self.center is not None:
            self._repaint_dirty(self.center)

    def on_figure_draw(self):
        self._spatial.on_figure_draw()
        if self.active and self.center is not None:
            self._repaint_dirty(self.center)

    def release(self):
        self.deactivate()
        self._on_state_change = None
        self.extra_painters.clear()
        self._spatial.release()
        self._canvas = None

    def _draw_raster_backdrop(
        self,
        painter: QtGui.QPainter,
        canvas_image: QtGui.QImage | None,
        cx: float,
        cy: float,
        radius: float,
        zoom: float,
        dpr: float,
        bg_color: QtGui.QColor,
    ):
        target_full = QtCore.QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
        painter.fillRect(target_full, bg_color)
        if canvas_image is None or canvas_image.isNull():
            return
        half_src = (radius / zoom) * dpr
        src_full = QtCore.QRectF(
            cx * dpr - half_src,
            cy * dpr - half_src,
            half_src * 2.0,
            half_src * 2.0,
        )
        img_rect = QtCore.QRectF(0.0, 0.0, float(canvas_image.width()), float(canvas_image.height()))
        src_clipped = src_full.intersected(img_rect)
        if src_clipped.isEmpty():
            return
        scale = zoom / dpr
        dst_rect = QtCore.QRectF(
            target_full.left() + (src_clipped.left() - src_full.left()) * scale,
            target_full.top() + (src_clipped.top() - src_full.top()) * scale,
            src_clipped.width() * scale,
            src_clipped.height() * scale,
        )
        painter.drawImage(dst_rect, canvas_image, src_clipped)

    def _draw_grid(
        self,
        painter: QtGui.QPainter,
        ax,
        st: ScaleTransform,
        cx: float,
        cy: float,
        zoom: float,
        mx0: float,
        my0: float,
        mx1: float,
        my1: float,
        is_dark: bool,
    ):
        x_grid = bool(getattr(ax.xaxis, "_major_tick_kw", {}).get("gridOn", False))
        y_grid = bool(getattr(ax.yaxis, "_major_tick_kw", {}).get("gridOn", False))
        if not x_grid and not y_grid:
            return
        grid_color = QtGui.QColor(255, 255, 255, 42) if is_dark else QtGui.QColor(15, 23, 42, 32)
        painter.save()
        painter.setPen(QtGui.QPen(grid_color, 1.0))
        if x_grid:
            ticks = np.asarray(ax.get_xticks(), dtype=np.float64)
            ticks = ticks[np.isfinite(ticks)]
            if len(ticks):
                if ax.get_xscale() != "linear":
                    zeros = np.zeros_like(ticks)
                    ticks = np.asarray(
                        ax.transScale.transform(np.column_stack((ticks, zeros))),
                        dtype=np.float64,
                    )[:, 0]
                    ticks = ticks[np.isfinite(ticks)]
                tx_qt = st.sx * ticks + st.bx
                tx_m = cx + (tx_qt - cx) * zoom
                lines = [
                    QtCore.QLineF(float(x), my0, float(x), my1)
                    for x in tx_m
                    if mx0 <= x <= mx1
                ]
                if lines:
                    painter.drawLines(lines)
        if y_grid:
            ticks = np.asarray(ax.get_yticks(), dtype=np.float64)
            ticks = ticks[np.isfinite(ticks)]
            if len(ticks):
                if ax.get_yscale() != "linear":
                    zeros = np.zeros_like(ticks)
                    ticks = np.asarray(
                        ax.transScale.transform(np.column_stack((zeros, ticks))),
                        dtype=np.float64,
                    )[:, 1]
                    ticks = ticks[np.isfinite(ticks)]
                ty_qt = st.sy * ticks + st.by
                ty_m = cy + (ty_qt - cy) * zoom
                lines = [
                    QtCore.QLineF(mx0, float(y), mx1, float(y))
                    for y in ty_m
                    if my0 <= y <= my1
                ]
                if lines:
                    painter.drawLines(lines)
        painter.restore()

    def _draw_dynamic_line(
        self,
        painter: QtGui.QPainter,
        line,
        canvas_height: float,
        dpr: float,
        cx: float,
        cy: float,
        zoom: float,
    ):
        try:
            if line.get_drawstyle() not in ("default", None):
                path = line.get_path()
                verts = np.asarray(path.vertices, dtype=np.float64)
                disp = line.get_transform().transform(verts)
            else:
                xy = np.asarray(line.get_xydata(), dtype=np.float64)
                if xy.ndim != 2 or xy.shape[0] < 2:
                    return
                disp = line.get_transform().transform(xy)
        except Exception:
            return
        if disp.ndim != 2 or disp.shape[0] < 2:
            return
        xq = disp[:, 0] / dpr
        yq = canvas_height - disp[:, 1] / dpr
        mx = cx + (xq - cx) * zoom
        my = cy + (yq - cy) * zoom
        finite = np.isfinite(mx) & np.isfinite(my)
        valid = finite[:-1] & finite[1:]
        if not np.any(valid):
            return
        rgba = extract_artist_rgba(line.get_color(), line.get_alpha())
        pen = QtGui.QPen(_rgba_tuple_to_qcolor(rgba), 1.3)
        pen.setStyle(_qt_pen_style(line.get_linestyle()))
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.save()
        painter.setPen(pen)
        lines = [
            QtCore.QLineF(float(mx[i]), float(my[i]), float(mx[i + 1]), float(my[i + 1]))
            for i in np.flatnonzero(valid).tolist()
        ]
        painter.drawLines(lines)
        painter.restore()

    def _draw_indexed_line(
        self,
        painter: QtGui.QPainter,
        line,
        idx,
        st: ScaleTransform,
        query_box,
        cx: float,
        cy: float,
        radius: float,
        zoom: float,
        outline_color: QtGui.QColor,
    ):
        sxmin, symin, sxmax, symax = query_box
        ls = line.get_linestyle()
        if ls not in NO_LINE_STYLES:
            x0, y0, x1, y1 = idx.query_segments(sxmin, symin, sxmax, symax)
            n_seg = len(x0)
            if n_seg:
                if n_seg > VECTOR_DRAW_LIMIT:
                    step = max(1, n_seg // VECTOR_DRAW_LIMIT)
                    if idx.mode in ("monotonic_asc", "monotonic_desc") and np.all(idx.valid_seg):
                        px = np.concatenate((x0[::step], x1[-1:]))
                        py = np.concatenate((y0[::step], y1[-1:]))
                        x0, y0, x1, y1 = px[:-1], py[:-1], px[1:], py[1:]
                    else:
                        x0 = x0[::step]
                        y0 = y0[::step]
                        x1 = x1[::step]
                        y1 = y1[::step]
                qx0, qy0 = st.scale_to_qt(x0, y0)
                qx1, qy1 = st.scale_to_qt(x1, y1)
                mx0 = cx + (qx0 - cx) * zoom
                my0 = cy + (qy0 - cy) * zoom
                mx1 = cx + (qx1 - cx) * zoom
                my1 = cy + (qy1 - cy) * zoom
                rgba = extract_artist_rgba(line.get_color(), line.get_alpha())
                pen = QtGui.QPen(_rgba_tuple_to_qcolor(rgba), 1.3)
                pen.setStyle(_qt_pen_style(ls))
                pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
                painter.save()
                painter.setPen(pen)
                lines = [
                    QtCore.QLineF(a, b, c, d)
                    for a, b, c, d in zip(
                        mx0.tolist(), my0.tolist(), mx1.tolist(), my1.tolist()
                    )
                ]
                painter.drawLines(lines)
                painter.restore()

        marker = line.get_marker()
        if marker not in NO_MARKERS:
            vx, vy = idx.query_vertices(sxmin, symin, sxmax, symax)
            if len(vx):
                qvx, qvy = st.scale_to_qt(vx, vy)
                mvx = cx + (qvx - cx) * zoom
                mvy = cy + (qvy - cy) * zoom
                rgba = extract_artist_rgba(line.get_markerfacecolor(), line.get_alpha())
                if rgba[3] == 0:
                    rgba = extract_artist_rgba(line.get_color(), line.get_alpha())
                _draw_scatter_markers(
                    painter,
                    mvx,
                    mvy,
                    cx,
                    cy,
                    radius,
                    outline_color,
                    rgba_uniform=rgba,
                )

    def _draw_scatter(
        self,
        painter: QtGui.QPainter,
        col,
        idx,
        st: ScaleTransform,
        query_box,
        cx: float,
        cy: float,
        radius: float,
        zoom: float,
        outline_color: QtGui.QColor,
    ):
        sxmin, symin, sxmax, symax = query_box
        px, py, orig_idx = idx.query_points(sxmin, symin, sxmax, symax)
        if len(px) == 0:
            return
        qx, qy = st.scale_to_qt(px, py)
        mx = cx + (qx - cx) * zoom
        my = cy + (qy - cy) * zoom

        alpha = col.get_alpha()
        rgba_uniform, rgba_per_point = _pick_colors(col.get_facecolors(), orig_idx, alpha)
        if rgba_uniform is None and rgba_per_point is None:
            rgba_uniform, rgba_per_point = _pick_colors(col.get_edgecolors(), orig_idx, alpha)
        if rgba_uniform is None and rgba_per_point is None:
            rgba_uniform = extract_artist_rgba((0.12, 0.47, 0.71, 1.0), alpha)

        _draw_scatter_markers(
            painter,
            mx,
            my,
            cx,
            cy,
            radius,
            outline_color,
            rgba_uniform=rgba_uniform,
            rgba_per_point=rgba_per_point,
        )

    def paint(
        self,
        painter: QtGui.QPainter,
        canvas_image: QtGui.QImage | None,
        figure,
        canvas_size: QtCore.QSize,
        dpr: float,
    ):
        if not self.active or self.center is None or figure is None:
            return
        cx = float(self.center.x())
        cy = float(self.center.y())
        radius = float(self.radius)
        radius_i = int(self.radius)
        zoom = self.zoom
        canvas_h = float(canvas_size.height())

        axes_list = axes_at_point(figure, cx, cy, canvas_h, dpr)
        is_dark = plot_is_dark(figure, axes_list)
        fig_bg_color = _rgba_tuple_to_qcolor(extract_artist_rgba(figure.get_facecolor()))
        outline_color = (
            QtGui.QColor(255, 255, 255, 95) if is_dark else QtGui.QColor(15, 23, 42, 90)
        )

        # Gather transform, artist indices, and pending state per hovered axes.
        axes_infos = []
        need_raster = not axes_list
        for ax in axes_list:
            st = ScaleTransform.from_axes(ax, canvas_h, dpr)
            non_vec = (st is None) or has_non_vector_artists(ax)
            entries = []
            any_pending = False
            if st is not None:
                for line in ax.get_lines():
                    if not line.get_visible():
                        continue
                    idx, pending = self._spatial.get_line_index(ax, line)
                    if pending:
                        any_pending = True
                    entries.append(("line", line.get_zorder(), line, idx))
                for col in ax.collections:
                    if not col.get_visible():
                        continue
                    if isinstance(col, PathCollection) and col.get_offset_transform() == ax.transData:
                        idx, pending = self._spatial.get_scatter_index(ax, col)
                        if pending:
                            any_pending = True
                        entries.append(("scatter", col.get_zorder(), col, idx))
                entries.sort(key=lambda item: item[1])
            if non_vec or any_pending:
                need_raster = True
            axes_infos.append((ax, st, non_vec, any_pending, entries))

        if not need_raster and axes_infos:
            # Ensure the lens circle stays inside the union of clean axes rects;
            # otherwise show the raster backdrop for ticks/labels/margins outside.
            l_left = cx - radius / zoom
            l_right = cx + radius / zoom
            l_top = cy - radius / zoom
            l_bottom = cy + radius / zoom
            covered = any(
                st is not None
                and st.ax_x0 <= l_left
                and st.ax_x1 >= l_right
                and st.ax_y0 <= l_top
                and st.ax_y1 >= l_bottom
                for _ax, st, _nv, _ap, _en in axes_infos
            )
            if not covered:
                need_raster = True

        clip_path = QtGui.QPainterPath()
        clip_path.addEllipse(QtCore.QPointF(cx, cy), radius, radius)

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setClipPath(clip_path)

        if need_raster:
            self._draw_raster_backdrop(
                painter, canvas_image, cx, cy, radius, zoom, dpr, fig_bg_color
            )

        for ax, st, non_vec, any_pending, entries in axes_infos:
            if st is None:
                continue
            mx0 = cx + (st.ax_x0 - cx) * zoom
            my0 = cy + (st.ax_y0 - cy) * zoom
            mx1 = cx + (st.ax_x1 - cx) * zoom
            my1 = cy + (st.ax_y1 - cy) * zoom
            ax_rect = QtCore.QRectF(mx0, my0, mx1 - mx0, my1 - my0)

            painter.save()
            painter.setClipRect(ax_rect, QtCore.Qt.ClipOperation.IntersectClip)

            if not non_vec and not any_pending:
                ax_bg = _rgba_tuple_to_qcolor(extract_artist_rgba(ax.get_facecolor()))
                painter.fillRect(ax_rect, ax_bg)
                self._draw_grid(painter, ax, st, cx, cy, zoom, mx0, my0, mx1, my1, is_dark)

            pad_qt = (radius + 4.0) / zoom
            query_box = st.qt_box_to_scale(
                cx - pad_qt, cy - pad_qt, cx + pad_qt, cy + pad_qt
            )
            for kind, _zorder, artist, idx in entries:
                if kind == "line":
                    if idx is None:
                        if not any_pending:
                            self._draw_dynamic_line(
                                painter, artist, canvas_h, dpr, cx, cy, zoom
                            )
                    else:
                        self._draw_indexed_line(
                            painter,
                            artist,
                            idx,
                            st,
                            query_box,
                            cx,
                            cy,
                            radius_i,
                            zoom,
                            outline_color,
                        )
                elif kind == "scatter" and idx is not None:
                    self._draw_scatter(
                        painter,
                        artist,
                        idx,
                        st,
                        query_box,
                        cx,
                        cy,
                        radius_i,
                        zoom,
                        outline_color,
                    )

            painter.restore()
            frame_color = (
                QtGui.QColor(226, 232, 240, 140)
                if is_dark
                else QtGui.QColor(15, 23, 42, 120)
            )
            painter.save()
            painter.setPen(QtGui.QPen(frame_color, 1.0))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(ax_rect)
            painter.restore()

        for fn in list(self.extra_painters):
            fn(painter, self.center, zoom, radius)

        painter.restore()

        # Lens chrome: shadow ring, crisp rim, open-center reticle, and zoom pill.
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        shadow_pen = QtGui.QPen(QtGui.QColor(0, 0, 0, 55 if not is_dark else 110), 4.0)
        painter.setPen(shadow_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QtCore.QPointF(cx, cy), radius + 1.5, radius + 1.5)

        rim_color = QtGui.QColor("#E2E8F0") if is_dark else QtGui.QColor("#0F172A")
        painter.setPen(QtGui.QPen(rim_color, 1.5))
        painter.drawEllipse(QtCore.QPointF(cx, cy), radius, radius)

        # Open-center reticle with a 3 px gap so the target point stays uncovered.
        reticle_color = (
            QtGui.QColor(241, 245, 249, 210) if is_dark else QtGui.QColor(15, 23, 42, 200)
        )
        painter.setPen(QtGui.QPen(reticle_color, 1.1))
        gap = 3.0
        arm = 8.0
        painter.drawLines(
            [
                QtCore.QLineF(cx - gap - arm, cy, cx - gap, cy),
                QtCore.QLineF(cx + gap, cy, cx + gap + arm, cy),
                QtCore.QLineF(cx, cy - gap - arm, cx, cy - gap),
                QtCore.QLineF(cx, cy + gap, cx, cy + gap + arm),
            ]
        )

        # Compact zoom pill inside bottom rim, clamped vertically near bottom edge.
        label = f"{zoom:g}\u00d7"
        font = QtGui.QFont()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        text_w = (
            fm.horizontalAdvance(label)
            if hasattr(fm, "horizontalAdvance")
            else fm.width(label)
        )
        pill_w = max(32.0, float(text_w) + 12.0)
        pill_h = 18.0
        pill_y = cy + radius - pill_h - 8.0
        pill_y = min(pill_y, canvas_h - pill_h - 4.0)
        pill_rect = QtCore.QRectF(cx - pill_w / 2.0, pill_y, pill_w, pill_h)
        pill_bg = QtGui.QColor(248, 250, 252, 230) if is_dark else QtGui.QColor(15, 23, 42, 225)
        pill_fg = QtGui.QColor("#0F172A") if is_dark else QtGui.QColor("#FFFFFF")
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(pill_bg)
        painter.drawRoundedRect(pill_rect, 9.0, 9.0)
        painter.setPen(pill_fg)
        painter.drawText(pill_rect, QtCore.Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()
