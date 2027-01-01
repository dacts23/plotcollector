from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
from matplotlib.backends.qt_compat import QtCore, QtGui
from matplotlib.lines import AxLine

from .snap import SNAP_RADIUS_PX, SnapResult, _tier_radii, cycle_snap_mode, find_snap
from .spatial import (
    NO_LINE_STYLES,
    ScaleTransform,
    axis_scale_transform,
    axes_at_point,
    dynamic_line_qt_points,
    plot_is_dark,
)
from .theme import text_width

_SNAP_LABELS = {
    "intersection": "Intersection",
    "scatter": "Scatter",
    "line_vertex": "Vertex",
    "line": "Line",
}
_SNAP_BADGE_COLORS = {
    "ALL": "#4F46E5",
    "LINE": "#059669",
    "SCATTER": "#2563EB",
    "OFF": "#64748B",
}


def _draw_snap_glyph(
    painter: QtGui.QPainter,
    x: float,
    y: float,
    kind: str,
    is_dark: bool,
    in_lens: bool = False,
):
    painter.save()
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)

    halo = (
        QtGui.QColor(255, 255, 255, 210)
        if is_dark
        else QtGui.QColor(11, 15, 25, 210)
    )
    fg_width = 2.2 if in_lens else 1.8
    halo_width = 3.6
    center = QtCore.QPointF(x, y)

    if kind == "intersection":
        color = QtGui.QColor("#F59E0B") if is_dark else QtGui.QColor("#FF6B00" if in_lens else "#D97706")
        r = 8.0 if in_lens else 6.5
        a = 6.5 if in_lens else 5.5
        cross = [
            QtCore.QLineF(x - a, y - a, x + a, y + a),
            QtCore.QLineF(x - a, y + a, x + a, y - a),
        ]
        if in_lens:
            painter.setPen(QtGui.QPen(halo, halo_width))
            painter.drawEllipse(center, r, r)
            painter.drawLines(cross)
        painter.setPen(QtGui.QPen(color, fg_width))
        painter.drawEllipse(center, r, r)
        painter.drawLines(cross)
    elif kind == "scatter":
        color = QtGui.QColor("#38BDF8") if is_dark else QtGui.QColor("#2563EB")
        r = 6.5 if in_lens else 5.5
        dot_r = 2.0 if in_lens else 1.5
        if in_lens:
            painter.setPen(QtGui.QPen(halo, halo_width))
            painter.drawEllipse(center, r, r)
        painter.setPen(QtGui.QPen(color, fg_width))
        painter.drawEllipse(center, r, r)
        painter.setBrush(color)
        painter.drawEllipse(center, dot_r, dot_r)
    elif kind == "line_vertex":
        color = QtGui.QColor("#34D399") if is_dark else QtGui.QColor("#059669")
        hs = 5.5 if in_lens else 4.5
        rect = QtCore.QRectF(x - hs, y - hs, hs * 2.0, hs * 2.0)
        if in_lens:
            painter.setPen(QtGui.QPen(halo, halo_width))
            painter.drawRect(rect)
        painter.setPen(QtGui.QPen(color, fg_width))
        painter.drawRect(rect)
    else:
        color = QtGui.QColor("#34D399") if is_dark else QtGui.QColor("#059669")
        d = 6.5 if in_lens else 5.5
        poly = QtGui.QPolygonF(
            [
                QtCore.QPointF(x, y - d),
                QtCore.QPointF(x + d, y),
                QtCore.QPointF(x, y + d),
                QtCore.QPointF(x - d, y),
            ]
        )
        if in_lens:
            painter.setPen(QtGui.QPen(halo, halo_width))
            painter.drawPolygon(poly)
        painter.setPen(QtGui.QPen(color, fg_width))
        painter.drawPolygon(poly)
    painter.restore()


class ToolOverlay(QtCore.QObject):
    stateChanged = QtCore.Signal()
    snapChanged = QtCore.Signal()

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        self.active: bool = False
        self.show_crosshair: bool = True
        self.tool_name: str = ""
        self.instruction: str = ""
        self.snap_mode: str = "ALL"
        self.cursor_pos: QtCore.QPointF | None = None
        self.snap_result: SnapResult | None = None
        self.in_axes: bool = False
        self.hud_rect: QtCore.QRectF = QtCore.QRectF()
        self.extra_canvas_painters: list = []
        self.axis_lock: tuple[object, str, float] | None = None
        self.constrained_pos: QtCore.QPointF | None = None
        self._last_zoom: float = 1.0

        magnifier = getattr(canvas, "magnifier", None)
        if magnifier is not None:
            magnifier.extra_painters.append(self.paint_in_lens)

    def activate(
        self,
        tool_name: str = "Snap Inspect",
        instruction: str = "Move cursor to snap to lines, scatter points, or intersections",
        show_crosshair: bool = True,
    ):
        self.active = True
        self.show_crosshair = bool(show_crosshair)
        self.tool_name = tool_name
        self.instruction = instruction
        self.refresh_snap()
        self.stateChanged.emit()
        if self._canvas is not None:
            self._canvas.update()

    def deactivate(self):
        was_active = self.active
        self.active = False
        self.show_crosshair = True
        self.snap_result = None
        self.in_axes = False
        self.hud_rect = QtCore.QRectF()
        self.axis_lock = None
        self.constrained_pos = None
        if was_active:
            self.stateChanged.emit()
            if self._canvas is not None:
                self._canvas.update()

    def set_snap_mode(self, mode: str):
        if mode not in _SNAP_BADGE_COLORS:
            return
        self.snap_mode = mode
        if self.active:
            self.snap_result = None
            self.refresh_snap()
            self.stateChanged.emit()
            if self._canvas is not None:
                self._canvas.update()

    def cycle_snap_mode(self, step: int = 1):
        self.set_snap_mode(cycle_snap_mode(self.snap_mode, step))

    def update_cursor(self, pos: QtCore.QPointF | None):
        self.cursor_pos = QtCore.QPointF(pos) if pos is not None else None
        if not self.active:
            return
        self.refresh_snap()
        self.snapChanged.emit()
        if self._canvas is not None:
            self._canvas.update()

    def _apply_axis_lock(self, cx: float, cy: float, canvas_h: float, dpr: float) -> tuple[float, float]:
        if self.axis_lock is None:
            return cx, cy
        lock_ax, lock_axis, lock_val = self.axis_lock
        st = ScaleTransform.from_axes(lock_ax, canvas_h, dpr)
        if st is None:
            return cx, cy
        try:
            is_x = lock_axis == "x"
            s = float(axis_scale_transform(lock_ax, is_x, lock_val))
            if math.isfinite(s):
                if is_x:
                    cx = float(st.sx * s + st.bx)
                else:
                    cy = float(st.sy * s + st.by)
        except Exception:
            pass
        return cx, cy

    @staticmethod
    def _intersect_line_with_axis_lock(line, lock_ax, lock_axis: str, lock_val: float, eff_cx: float, eff_cy: float, canvas_h: float, dpr: float, spatial_cache):
        st = ScaleTransform.from_axes(lock_ax, canvas_h, dpr)
        if st is None:
            return None
        try:
            lock_s = float(axis_scale_transform(lock_ax, lock_axis == "x", lock_val))
        except Exception:
            return None
        if not math.isfinite(lock_s):
            return None

        idx, pending = spatial_cache.get_line_index(lock_ax, line)
        if pending:
            return None
        if idx is not None and len(idx.x) >= 2:
            s_arr = idx.x if lock_axis == "x" else idx.y
            o_arr = idx.y if lock_axis == "x" else idx.x
            s0, s1 = s_arr[:-1], s_arr[1:]
            o0, o1 = o_arr[:-1], o_arr[1:]
            valid = idx.valid_seg & ((s0 - lock_s) * (s1 - lock_s) <= 0.0) & (np.abs(s1 - s0) > 1e-15)
            hit_i = np.flatnonzero(valid)
            if len(hit_i) == 0:
                return None
            t = (lock_s - s0[hit_i]) / (s1[hit_i] - s0[hit_i])
            other_s = o0[hit_i] + t * (o1[hit_i] - o0[hit_i])
            other_qt = (st.sy * other_s + st.by) if lock_axis == "x" else (st.sx * other_s + st.bx)
            target_qt = eff_cy if lock_axis == "x" else eff_cx
            best_k = int(np.argmin(np.abs(other_qt - target_qt)))
            best_other_s = float(other_s[best_k])
            best_other_qt = float(other_qt[best_k])
        else:
            # Dynamic line (e.g. axline / axhline / axvline / steps drawstyle)
            pts = dynamic_line_qt_points(line, canvas_h, dpr)
            if pts is None:
                return None
            qx, qy = pts
            finite = np.isfinite(qx) & np.isfinite(qy)
            valid = finite[:-1] & finite[1:]
            if not np.any(valid):
                return None
            c_arr = qx if lock_axis == "x" else qy
            o_qt_arr = qy if lock_axis == "x" else qx
            lock_qt = eff_cx if lock_axis == "x" else eff_cy
            if len(qx) == 2:
                dc = c_arr[1] - c_arr[0]
                if abs(dc) <= 1e-12:
                    return None
                t_d = (lock_qt - c_arr[0]) / dc
                if not isinstance(line, AxLine) and (t_d < 0.0 or t_d > 1.0):
                    return None
                best_other_qt = float(o_qt_arr[0] + t_d * (o_qt_arr[1] - o_qt_arr[0]))
            else:
                c0, c1 = c_arr[:-1], c_arr[1:]
                o0, o1 = o_qt_arr[:-1], o_qt_arr[1:]
                cross = valid & ((c0 - lock_qt) * (c1 - lock_qt) <= 0.0) & (np.abs(c1 - c0) > 1e-12)
                hit_i = np.flatnonzero(cross)
                if len(hit_i) == 0:
                    return None
                t_d = (lock_qt - c0[hit_i]) / (c1[hit_i] - c0[hit_i])
                other_qt = o0[hit_i] + t_d * (o1[hit_i] - o0[hit_i])
                target_qt = eff_cy if lock_axis == "x" else eff_cx
                best_k = int(np.argmin(np.abs(other_qt - target_qt)))
                best_other_qt = float(other_qt[best_k])
            best_other_s = (
                (best_other_qt - st.by) / st.sy
                if lock_axis == "x"
                else (best_other_qt - st.bx) / st.sx
            )

        if abs(best_other_qt - (eff_cy if lock_axis == "x" else eff_cx)) > 48.0:
            return None
        try:
            other_data = float(
                axis_scale_transform(lock_ax, lock_axis != "x", best_other_s, inverse=True)
            )
            if math.isfinite(other_data):
                if lock_axis == "x":
                    return eff_cx, best_other_qt, lock_val, other_data
                return best_other_qt, eff_cy, other_data, lock_val
        except Exception:
            return None
        return None

    def refresh_snap(self):
        if (
            not self.active
            or self.cursor_pos is None
            or self._canvas is None
            or self._canvas.figure is None
        ):
            self.snap_result = None
            self.constrained_pos = None
            self.in_axes = False
            return
        dpr = float(self._canvas.device_pixel_ratio)
        size = self._canvas.size()
        canvas_h = float(size.height())
        cx = float(self.cursor_pos.x())
        cy = float(self.cursor_pos.y())
        eff_cx, eff_cy = self._apply_axis_lock(cx, cy, canvas_h, dpr)
        self.constrained_pos = QtCore.QPointF(eff_cx, eff_cy)
        axes_list = axes_at_point(self._canvas.figure, eff_cx, eff_cy, canvas_h, dpr)
        self.in_axes = bool(axes_list)
        if not self.show_crosshair:
            self.snap_result = None
            return
        magnifier = getattr(self._canvas, "magnifier", None)
        if magnifier is None:
            self.snap_result = None
            return
        zoom = magnifier.zoom if magnifier.active else 1.0
        prev = self.snap_result if zoom == self._last_zoom else None
        self._last_zoom = zoom
        res = find_snap(
            self._canvas.figure,
            eff_cx,
            eff_cy,
            size,
            dpr,
            magnifier._spatial,
            mode=self.snap_mode,
            zoom=zoom,
            prev_snap=prev,
        )
        if self.axis_lock is not None and res is not None and res.axes is self.axis_lock[0]:
            lock_ax, lock_axis, lock_val = self.axis_lock
            if res.kind == "line":
                exact = self._intersect_line_with_axis_lock(
                    res.artist, lock_ax, lock_axis, lock_val, eff_cx, eff_cy, canvas_h, dpr, magnifier._spatial
                )
                if exact is not None:
                    res = replace(
                        res,
                        x_qt=exact[0],
                        y_qt=exact[1],
                        x_data=exact[2],
                        y_data=exact[3],
                        distance_px=math.hypot(exact[0] - eff_cx, exact[1] - eff_cy),
                    )
                else:
                    res = None
            else:
                lock_err_px = abs(res.x_qt - eff_cx) if lock_axis == "x" else abs(res.y_qt - eff_cy)
                if lock_err_px > 1.0:
                    best = None
                    if self.snap_mode in ("ALL", "LINE"):
                        r_line = _tier_radii(zoom, SNAP_RADIUS_PX)[5]
                        for line in lock_ax.get_lines():
                            if not line.get_visible() or getattr(line, "_pc_non_snappable", False):
                                continue
                            if line.get_linestyle() in NO_LINE_STYLES:
                                continue
                            exact = self._intersect_line_with_axis_lock(
                                line, lock_ax, lock_axis, lock_val, eff_cx, eff_cy, canvas_h, dpr, magnifier._spatial
                            )
                            if exact is None:
                                continue
                            dist = math.hypot(exact[0] - eff_cx, exact[1] - eff_cy)
                            if dist <= r_line and (best is None or dist < best.distance_px):
                                best = SnapResult(
                                    kind="line",
                                    x_qt=exact[0],
                                    y_qt=exact[1],
                                    x_data=exact[2],
                                    y_data=exact[3],
                                    axes=lock_ax,
                                    distance_px=dist,
                                    artist=line,
                                    is_markup=bool(getattr(line, "_pc_markup", False)),
                                )
                    res = best
        self.snap_result = res

    def release(self):
        magnifier = getattr(self._canvas, "magnifier", None)
        if magnifier is not None and self.paint_in_lens in magnifier.extra_painters:
            magnifier.extra_painters.remove(self.paint_in_lens)
        self.extra_canvas_painters.clear()
        self.active = False
        self.snap_result = None
        self.axis_lock = None
        self.constrained_pos = None
        self.in_axes = False
        self._canvas = None

    def paint_in_lens(
        self,
        painter: QtGui.QPainter,
        center: QtCore.QPointF,
        zoom: float,
        radius: float,
    ):
        if (
            not self.active
            or not self.show_crosshair
            or self.snap_result is None
            or self._canvas is None
            or self._canvas.figure is None
        ):
            return
        snap = self.snap_result
        cx = float(center.x())
        cy = float(center.y())
        mx = cx + (snap.x_qt - cx) * zoom
        my = cy + (snap.y_qt - cy) * zoom
        is_dark = plot_is_dark(self._canvas.figure, (snap.axes,))

        # Subtle lock crosshair inside the magnified lens
        line_color = (
            QtGui.QColor(248, 250, 252, 130)
            if is_dark
            else QtGui.QColor(15, 23, 42, 115)
        )
        painter.save()
        pen = QtGui.QPen(line_color, 1.0, QtCore.Qt.PenStyle.DashLine)
        painter.setPen(pen)
        gap = 7.0
        painter.drawLines(
            [
                QtCore.QLineF(cx - radius, my, mx - gap, my),
                QtCore.QLineF(mx + gap, my, cx + radius, my),
                QtCore.QLineF(mx, cy - radius, mx, my - gap),
                QtCore.QLineF(mx, my + gap, mx, cy + radius),
            ]
        )
        painter.restore()
        _draw_snap_glyph(painter, mx, my, snap.kind, is_dark, in_lens=True)

    def _paint_hud(
        self,
        painter: QtGui.QPainter,
        canvas_size: QtCore.QSize,
        is_dark: bool,
    ):
        # High-contrast adaptive card: inky black on light plots, white on dark plots.
        if is_dark:
            bg = QtGui.QColor(250, 252, 255, 242)
            border = QtGui.QColor(203, 213, 225, 230)
            fg_primary = QtGui.QColor("#0F172A")
            fg_secondary = QtGui.QColor("#334155")
            fg_hint = QtGui.QColor("#64748B")
        else:
            bg = QtGui.QColor(11, 15, 25, 236)
            border = QtGui.QColor(30, 41, 59, 220)
            fg_primary = QtGui.QColor("#F8FAFC")
            fg_secondary = QtGui.QColor("#CBD5E1")
            fg_hint = QtGui.QColor("#94A3B8")

        title_font = QtGui.QFont()
        title_font.setPointSize(9)
        title_font.setBold(True)
        body_font = QtGui.QFont()
        body_font.setPointSize(8)
        badge_font = QtGui.QFont()
        badge_font.setPointSize(7)
        badge_font.setBold(True)

        fm_title = QtGui.QFontMetrics(title_font)
        fm_body = QtGui.QFontMetrics(body_font)
        fm_badge = QtGui.QFontMetrics(badge_font)

        badge_text = f"SNAP: {self.snap_mode}" if self.show_crosshair else ""
        hint_text = (
            "Tab  Snap   \u00b7   LCtrl  Zoom   \u00b7   Esc  Exit"
            if self.show_crosshair
            else "LCtrl  Zoom   \u00b7   Esc  Exit"
        )

        status_text = ""
        if self.show_crosshair and self.snap_result is not None:
            snap = self.snap_result
            label = _SNAP_LABELS.get(snap.kind, snap.kind.title())
            coord = snap.format_coord()
            status_text = f"Locked: {label}  ({coord})" if coord else f"Locked: {label}"

        badge_w = (text_width(fm_badge, badge_text) + 14.0) if badge_text else 0.0
        header_w = text_width(fm_title, self.tool_name) + (14.0 + badge_w if badge_text else 0.0)
        body_w = text_width(fm_body, self.instruction)
        status_w = text_width(fm_body, status_text) if status_text else 0.0
        hint_w = text_width(fm_body, hint_text)

        pad_x = 12.0
        pad_y = 10.0
        card_w = min(
            max(220.0, header_w, body_w, status_w, hint_w) + pad_x * 2.0,
            max(220.0, float(canvas_size.width()) - 24.0),
        )
        line_h = float(fm_body.height())
        title_h = max(float(fm_title.height()), 18.0)
        card_h = pad_y * 2.0 + title_h + 6.0 + line_h + 6.0 + line_h
        if status_text:
            card_h += line_h + 4.0

        margin = 12.0
        rect = QtCore.QRectF(
            float(canvas_size.width()) - card_w - margin,
            margin,
            card_w,
            card_h,
        )
        self.hud_rect = rect

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(border, 1.0))
        painter.drawRoundedRect(rect, 8.0, 8.0)

        # Header: tool name + snap badge
        y = rect.top() + pad_y
        painter.setFont(title_font)
        painter.setPen(fg_primary)
        painter.drawText(
            QtCore.QRectF(
                rect.left() + pad_x,
                y,
                card_w - pad_x * 2.0 - (badge_w + 8.0 if badge_text else 0.0),
                title_h,
            ),
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
            self.tool_name,
        )

        if badge_text:
            badge_rect = QtCore.QRectF(
                rect.right() - pad_x - badge_w,
                y + (title_h - 17.0) / 2.0,
                badge_w,
                17.0,
            )
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(_SNAP_BADGE_COLORS.get(self.snap_mode, "#4F46E5")))
            painter.drawRoundedRect(badge_rect, 8.5, 8.5)
            painter.setFont(badge_font)
            painter.setPen(QtGui.QColor("#FFFFFF"))
            painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge_text)

        # Instruction
        max_text_w = int(max(40.0, card_w - pad_x * 2.0))
        y += title_h + 6.0
        painter.setFont(body_font)
        painter.setPen(fg_secondary)
        painter.drawText(
            QtCore.QRectF(rect.left() + pad_x, y, card_w - pad_x * 2.0, line_h),
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
            fm_body.elidedText(self.instruction, QtCore.Qt.TextElideMode.ElideRight, max_text_w),
        )
        y += line_h

        # Optional snapped readout
        if status_text:
            y += 4.0
            painter.setPen(QtGui.QColor("#0284C7") if is_dark else QtGui.QColor("#38BDF8"))
            painter.drawText(
                QtCore.QRectF(rect.left() + pad_x, y, card_w - pad_x * 2.0, line_h),
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                fm_body.elidedText(status_text, QtCore.Qt.TextElideMode.ElideRight, max_text_w),
            )
            y += line_h

        # Key hints footer
        y += 6.0
        painter.setPen(fg_hint)
        painter.drawText(
            QtCore.QRectF(rect.left() + pad_x, y, card_w - pad_x * 2.0, line_h),
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
            hint_text,
        )
        painter.restore()

    def paint(
        self,
        painter: QtGui.QPainter,
        figure,
        canvas_size: QtCore.QSize,
        dpr: float,
    ):
        if not self.active or figure is None:
            return
        canvas_h = float(canvas_size.height())
        snap = self.snap_result
        target_ax = snap.axes if snap is not None else None
        axes_list = []
        if target_ax is not None:
            axes_list = [target_ax]
        elif self.cursor_pos is not None:
            axes_list = axes_at_point(
                figure, float(self.cursor_pos.x()), float(self.cursor_pos.y()), canvas_h, dpr
            )
        is_dark = plot_is_dark(figure, axes_list)

        # 1. Full-axes crosshair & snap glyph
        base_pos = self.constrained_pos or self.cursor_pos
        if self.show_crosshair and base_pos is not None:
            tx = snap.x_qt if snap is not None else float(base_pos.x())
            ty = snap.y_qt if snap is not None else float(base_pos.y())
            ax_for_cross = target_ax if target_ax is not None else (axes_list[-1] if axes_list else None)
            if ax_for_cross is not None:
                st = ScaleTransform.from_axes(ax_for_cross, canvas_h, dpr)
                if st is not None:
                    alpha = 185 if snap is not None else 120
                    cross_color = (
                        QtGui.QColor(241, 245, 249, alpha)
                        if is_dark
                        else QtGui.QColor(15, 23, 42, alpha)
                    )
                    painter.save()
                    painter.setClipRect(
                        QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0)
                    )
                    pen = QtGui.QPen(cross_color, 1.0, QtCore.Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    gap = 6.0
                    painter.drawLines(
                        [
                            QtCore.QLineF(st.ax_x0, ty, tx - gap, ty),
                            QtCore.QLineF(tx + gap, ty, st.ax_x1, ty),
                            QtCore.QLineF(tx, st.ax_y0, tx, ty - gap),
                            QtCore.QLineF(tx, ty + gap, tx, st.ax_y1),
                        ]
                    )
                    painter.restore()
            if snap is not None:
                if snap.kind == "intersection" and snap.distance_px > 4.0:
                    tether_color = (
                        QtGui.QColor(245, 158, 11, 140)
                        if is_dark
                        else QtGui.QColor(255, 107, 0, 140)
                    )
                    painter.save()
                    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
                    painter.setPen(QtGui.QPen(tether_color, 1.0, QtCore.Qt.PenStyle.DashLine))
                    painter.drawLine(
                        QtCore.QLineF(
                            float(base_pos.x()),
                            float(base_pos.y()),
                            tx,
                            ty,
                        )
                    )
                    painter.restore()
                _draw_snap_glyph(painter, tx, ty, snap.kind, is_dark)

        # 2. Extra canvas painters (Phase 3/4 live rubber-band geometry)
        for fn in list(self.extra_canvas_painters):
            fn(painter, figure, canvas_size, dpr)

        # 3. Adaptive top-right HUD card
        self._paint_hud(painter, canvas_size, is_dark)
