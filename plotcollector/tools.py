from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import time

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from .editor import ElementEditorDialog
from .elements import (
    AxLineElement,
    CalloutElement,
    HLineElement,
    MarkupElement,
    MarkupStore,
    MeasurementElement,
    PointElement,
    PolylineElement,
    TextElement,
    VLineElement,
    build_label_bbox,
    clip_segment_to_rect_edge,
    data_to_qt,
    default_markup_color,
    format_measurement_text,
    qt_to_data,
    scale_midpoint,
)
from .spatial import ScaleTransform, axes_at_point, plot_is_dark, qt_pen_style
from .theme import THEMES, make_svg_icon


@dataclass(frozen=True)
class _LabelSprite:
    image: QtGui.QImage
    anchor_dx_qt: float
    anchor_dy_qt: float
    box_rect_rel_qt: QtCore.QRectF


class _MplLabelSpriteCache:
    _MAX_ENTRIES = 16
    _BASE_W = 512
    _BASE_H = 160
    _MAX_W = 2048
    _MAX_H = 1024
    _THROTTLE_S = 0.033

    def __init__(self, on_flush=None, parent=None):
        self._cache: OrderedDict[tuple, _LabelSprite] = OrderedDict()
        self._renderer: RendererAgg | None = None
        self._renderer_dpi: float = 0.0
        self._r_w: int = self._BASE_W
        self._r_h: int = self._BASE_H
        self._dirty_slice: tuple[int, int, int, int] | None = None
        self._last_render_t: float = 0.0
        self._last_throttle_sprite: dict[str, _LabelSprite] = {}
        self._flush_timer = QtCore.QTimer(parent)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(35)
        if on_flush is not None:
            self._flush_timer.timeout.connect(on_flush)

    def clear_throttle(self):
        self._flush_timer.stop()
        self._last_throttle_sprite.clear()

    def clear(self):
        self.clear_throttle()
        self._cache.clear()
        self._renderer = None
        self._renderer_dpi = 0.0
        self._dirty_slice = None

    def _ensure_renderer(self, dpi: float, w: int | None = None, h: int | None = None) -> RendererAgg:
        tw = w if w is not None else self._r_w
        th = h if h is not None else self._r_h
        if self._renderer is None or abs(self._renderer_dpi - dpi) > 1e-3 or self._r_w != tw or self._r_h != th:
            self._r_w = tw
            self._r_h = th
            self._renderer_dpi = dpi
            self._renderer = RendererAgg(tw, th, dpi)
            self._dirty_slice = None
        return self._renderer

    def get(
        self,
        ax,
        figure,
        dpr: float,
        text: str,
        fontsize: float,
        color: str,
        alpha: float,
        is_dark: bool,
        box_visible: bool = True,
        box_outline: bool = True,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        ha: str = "left",
        va: str = "baseline",
        multialignment: str = "left",
        fontfamily: str | None = None,
        throttle_key: str | None = None,
        bypass_throttle: bool = False,
    ) -> _LabelSprite | None:
        if not text:
            return None
        dpi = float(figure.dpi)
        key = (
            text,
            round(float(fontsize), 2),
            str(color),
            round(float(alpha), 2),
            bool(box_visible),
            bool(box_outline),
            str(box_shape),
            round(float(box_linewidth), 2),
            bool(is_dark),
            ha,
            va,
            multialignment,
            fontfamily,
            round(dpi, 2),
            round(float(dpr), 3),
        )
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            if throttle_key is not None:
                self._last_throttle_sprite[throttle_key] = hit
            return hit

        now = time.monotonic()
        if (
            throttle_key is not None
            and not bypass_throttle
            and throttle_key in self._last_throttle_sprite
            and (now - self._last_render_t) < self._THROTTLE_S
        ):
            if not self._flush_timer.isActive():
                self._flush_timer.start()
            return self._last_throttle_sprite[throttle_key]

        sprite = self._render(
            ax, figure, dpr, dpi, text, fontsize, color, alpha, box_visible, box_outline, box_shape, box_linewidth, ha, va, multialignment, fontfamily
        )
        if sprite is None:
            return None
        self._last_render_t = now
        self._cache[key] = sprite
        self._cache.move_to_end(key)
        while len(self._cache) > self._MAX_ENTRIES:
            self._cache.popitem(last=False)
        if throttle_key is not None:
            self._last_throttle_sprite[throttle_key] = sprite
        return sprite

    def _render(
        self,
        ax,
        figure,
        dpr: float,
        dpi: float,
        text: str,
        fontsize: float,
        color: str,
        alpha: float,
        box_visible: bool,
        box_outline: bool,
        box_shape: str,
        box_linewidth: float,
        ha: str,
        va: str,
        multialignment: str,
        fontfamily: str | None = None,
    ) -> _LabelSprite | None:
        bbox = build_label_bbox(ax, alpha, outline=box_outline, shape=box_shape, linewidth=box_linewidth) if box_visible else None
        for _attempt in range(2):
            r = self._ensure_renderer(dpi)
            w, h = self._r_w, self._r_h
            buf = np.asarray(r.buffer_rgba())
            if self._dirty_slice is not None:
                dr0, dr1, dc0, dc1 = self._dirty_slice
                buf[dr0:dr1, dc0:dc1] = 0
                self._dirty_slice = None
            else:
                r.clear()

            ax_px = w * 0.5
            ay_px = h * 0.5
            artist = Text(
                ax_px,
                ay_px,
                text,
                color=color,
                fontsize=fontsize,
                alpha=alpha,
                ha=ha,
                va=va,
                multialignment=multialignment,
                bbox=bbox,
                **({"fontfamily": fontfamily} if fontfamily is not None else {}),
            )
            artist.set_figure(figure)
            artist.set_transform(IdentityTransform())
            try:
                artist.draw(r)
            except ValueError:
                # Guard half-typed invalid $...$ mathtext while editing.
                artist.set_text(text.replace("$", r"\$"))
                artist.draw(r)

            patch = artist.get_bbox_patch()
            bb = (patch if patch is not None else artist).get_window_extent(r)
            if bb.width <= 0 or bb.height <= 0:
                return None
            touches_edge = bb.x0 <= 2 or bb.y0 <= 2 or bb.x1 >= w - 2 or bb.y1 >= h - 2
            if touches_edge and (w < self._MAX_W or h < self._MAX_H):
                new_w = min(self._MAX_W, max(w * 2, int(math.ceil(bb.width)) + 64))
                new_h = min(self._MAX_H, max(h * 2, int(math.ceil(bb.height)) + 64))
                if new_w != w or new_h != h:
                    self._ensure_renderer(dpi, new_w, new_h)
                    continue

            pad_px = max(2, int(math.ceil(0.5 * box_linewidth * dpi / 72.0)) + 1)
            col0 = max(0, int(math.floor(bb.x0)) - pad_px)
            col1 = min(w, int(math.ceil(bb.x1)) + pad_px)
            row0 = max(0, h - int(math.ceil(bb.y1)) - pad_px)
            row1 = min(h, h - int(math.floor(bb.y0)) + pad_px)
            if col1 <= col0 or row1 <= row0:
                return None

            self._dirty_slice = (row0, row1, col0, col1)
            crop = np.ascontiguousarray(buf[row0:row1, col0:col1])
            ch, cw = crop.shape[:2]
            qimg = QtGui.QImage(crop.data, cw, ch, cw * 4, QtGui.QImage.Format.Format_RGBA8888).copy()
            qimg.setDevicePixelRatio(dpr)

            anchor_dx_qt = (col0 - ax_px) / dpr
            anchor_dy_qt = (row0 - (h - ay_px)) / dpr
            box_rect_rel_qt = QtCore.QRectF(
                (float(bb.x0) - ax_px) / dpr,
                (ay_px - float(bb.y1)) / dpr,
                (float(bb.x1) - float(bb.x0)) / dpr,
                (float(bb.y1) - float(bb.y0)) / dpr,
            )
            return _LabelSprite(
                image=qimg,
                anchor_dx_qt=anchor_dx_qt,
                anchor_dy_qt=anchor_dy_qt,
                box_rect_rel_qt=box_rect_rel_qt,
            )
        return None

_TOOL_META = {
    "inspect": ("Snap Inspect", "Move cursor to snap to lines, scatter points, or intersections"),
    "hline": ("Horizontal Line", "Click to place horizontal line"),
    "vline": ("Vertical Line", "Click to place vertical line"),
    "axline": ("Infinite Line", "Click 1/2: Pick first point"),
    "polyline": ("Polyline", "Click to add vertices \u00b7 Enter or double-click to finish"),
    "point": ("Point", "Click to place point"),
    "callout": ("Callout Annotation", "Click 1/2: Pick anchor point"),
    "text": ("Text Note", "Click to place text note"),
    "measure_v": ("Vertical Measurement", "Click 1/3: Pick reference point"),
    "measure_h": ("Horizontal Measurement", "Click 1/3: Pick reference point"),
    "edit": ("Edit Element", "Hover & click any markup to edit \u00b7 Del to delete"),
}


class ToolController(QtCore.QObject):
    modeChanged = QtCore.Signal()

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        self.store = MarkupStore(on_change=self.modeChanged.emit)
        self.mode: str | None = None
        self._points: list[tuple[float, float]] = []
        self._anchor_axes = None
        self._hovered_element: MarkupElement | None = None
        self._reposition_target: MarkupElement | None = None
        self._reposition_kind: str | None = None
        self._reposition_backup: dict | None = None
        self._reposition_vertex_idx: int | None = None
        self._axis_locked: bool = True
        self._in_cancel = False
        self._last_preview_snap_key = None
        self._sprite_cache = _MplLabelSpriteCache(
            on_flush=canvas.update if canvas is not None else None,
            parent=canvas,
        )

        overlay = getattr(canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.extra_canvas_painters.append(self.paint_preview)

    def _clear_state(self):
        self.mode = None
        self._points.clear()
        self._anchor_axes = None
        self._hovered_element = None
        self._reposition_target = None
        self._reposition_kind = None
        self._reposition_backup = None
        self._reposition_vertex_idx = None
        self._axis_locked = True
        self._sprite_cache.clear_throttle()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.axis_lock = None
            overlay.constrained_pos = None

    def can_toggle_axis_lock(self) -> bool:
        return self.mode in ("measure_v", "measure_h") and len(self._points) == 1

    def _sync_measure_axis_lock(self):
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is None or not self.can_toggle_axis_lock():
            return
        if self._axis_locked and self._anchor_axes is not None:
            if self.mode == "measure_v":
                overlay.axis_lock = (self._anchor_axes, "x", self._points[0][0])
                overlay.instruction = "Click 2/3: Pick study point  \u00b7  Locked vertical (Space: unlock)"
            else:
                overlay.axis_lock = (self._anchor_axes, "y", self._points[0][1])
                overlay.instruction = "Click 2/3: Pick study point  \u00b7  Locked horizontal (Space: unlock)"
        else:
            overlay.axis_lock = None
            overlay.instruction = "Click 2/3: Pick study point  \u00b7  Free (Space: lock)"
        overlay.refresh_snap()
        if self._canvas is not None:
            self._canvas.update()

    def toggle_axis_lock(self) -> bool:
        if not self.can_toggle_axis_lock():
            return False
        self._axis_locked = not self._axis_locked
        self._sync_measure_axis_lock()
        return True

    def start_tool(self, mode: str):
        if self.mode == "reposition" and self._reposition_target is not None:
            self._restore_reposition()
        self._clear_state()
        title, instruction = _TOOL_META.get(mode, (mode.title(), ""))
        self.mode = mode
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.activate(title, instruction, show_crosshair=(mode != "edit"))
        self.modeChanged.emit()

    def start_reposition(self, element: MarkupElement, reposition_kind: str):
        if self.mode == "reposition" and self._reposition_target is not None:
            self._restore_reposition()
        self._clear_state()
        self._reposition_target = element
        self._reposition_kind = reposition_kind
        self._reposition_backup = element.snapshot()
        self._anchor_axes = element.axes
        self.mode = "reposition"
        element.set_dimmed(True)

        prompts = {
            "move": f"Click new position for {element.display_name}",
            "move_label": "Click new position for callout label",
            "move_anchor": "Click new anchor point for callout",
            "move_vertex": "Click near a vertex to pick it, then click its new location",
            "delete_vertex": "Click near a vertex to delete it (Ctrl+Z to undo)",
            "redraw": "Click new vertices \u00b7 Enter or double-click to finish",
            "move_bar": "Click to position dimension bar",
            "move_ref": "Click new reference point (Pt 1)",
            "move_study": "Click new study point (Pt 2)",
        }
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.activate(
                f"Reposition {element.display_name}",
                prompts.get(reposition_kind, "Click new position"),
            )
        self.modeChanged.emit()

    def _restore_reposition(self):
        if self._reposition_target is not None and self._reposition_backup is not None:
            self._reposition_target.restore(self._reposition_backup)
            self._reposition_target.apply()

    def cancel(self):
        if self._in_cancel:
            return
        self._in_cancel = True
        try:
            if self.mode == "reposition":
                self._restore_reposition()
            self._clear_state()
            overlay = getattr(self._canvas, "tool_overlay", None)
            if overlay is not None and overlay.active:
                overlay.deactivate()
            self.modeChanged.emit()
        finally:
            self._in_cancel = False

    def _finish_tool(self):
        self._clear_state()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and overlay.active:
            self._in_cancel = True
            try:
                overlay.deactivate()
            finally:
                self._in_cancel = False
        self.modeChanged.emit()

    def _finish_reposition_edit(self, elem: MarkupElement):
        if self._reposition_backup is not None and elem.snapshot() != self._reposition_backup:
            self.store.push_snapshot(elem, self._reposition_backup)
        self._finish_tool()

    def on_overlay_deactivated(self):
        if self._in_cancel or self.mode is None:
            return
        if self.mode == "reposition":
            self._restore_reposition()
        self._clear_state()
        self.modeChanged.emit()

    def _set_instruction(self, text: str):
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.instruction = text
            if self._canvas is not None:
                self._canvas.update()

    def resolve_point(self, pos_qt: QtCore.QPointF, lock_axes=None):
        if self._canvas is None or self._canvas.figure is None:
            return None
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and overlay.active and overlay.show_crosshair:
            if (
                overlay.cursor_pos is None
                or math.hypot(
                    float(pos_qt.x()) - float(overlay.cursor_pos.x()),
                    float(pos_qt.y()) - float(overlay.cursor_pos.y()),
                )
                > 0.5
            ):
                overlay.update_cursor(pos_qt)
        snap = overlay.snap_result if overlay is not None else None
        if snap is not None and (lock_axes is None or snap.axes is lock_axes):
            ax, xd, yd = snap.axes, snap.x_data, snap.y_data
        else:
            eff_pos = (
                overlay.constrained_pos
                if (overlay is not None and overlay.axis_lock is not None and overlay.constrained_pos is not None)
                else pos_qt
            )
            canvas_h = float(self._canvas.height())
            dpr = float(self._canvas.device_pixel_ratio)
            if lock_axes is not None:
                ax = lock_axes
            else:
                axes_list = axes_at_point(
                    self._canvas.figure, float(eff_pos.x()), float(eff_pos.y()), canvas_h, dpr
                )
                if not axes_list:
                    return None
                ax = axes_list[-1]
            data = qt_to_data(ax, float(eff_pos.x()), float(eff_pos.y()), canvas_h, dpr)
            if data is None:
                return None
            xd, yd = data[0], data[1]

        if overlay is not None and overlay.axis_lock is not None and ax is overlay.axis_lock[0]:
            _lax, lock_axis, lock_val = overlay.axis_lock
            if lock_axis == "x":
                xd = lock_val
            else:
                yd = lock_val
        return ax, xd, yd

    def _hit_test(self, pos_qt: QtCore.QPointF) -> MarkupElement | None:
        if self._canvas is None:
            return None
        return self.store.hit_test(
            float(pos_qt.x()),
            float(pos_qt.y()),
            float(self._canvas.height()),
            float(self._canvas.device_pixel_ratio),
        )

    def _nearest_vertex(self, elem: PolylineElement, pos_qt: QtCore.QPointF) -> int:
        return elem.nearest_vertex_index(
            float(pos_qt.x()),
            float(pos_qt.y()),
            float(self._canvas.height()),
            float(self._canvas.device_pixel_ratio),
        )

    def on_mouse_move(self, pos_qt: QtCore.QPointF):
        if self.mode != "edit" or self._canvas is None:
            return
        hit = self._hit_test(pos_qt)
        if hit is not self._hovered_element:
            self._hovered_element = hit
            self._canvas.update()

    def _handle_reposition_click(self, pos_qt: QtCore.QPointF) -> bool:
        elem = self._reposition_target
        kind = self._reposition_kind
        if elem is None:
            self._finish_tool()
            return True

        if kind == "delete_vertex" and isinstance(elem, PolylineElement):
            if len(elem.points) <= 2:
                self._restore_reposition()
                self._finish_tool()
                return True
            elem.points.pop(self._nearest_vertex(elem, pos_qt))
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if kind == "move_vertex" and isinstance(elem, PolylineElement):
            if self._reposition_vertex_idx is None:
                self._reposition_vertex_idx = self._nearest_vertex(elem, pos_qt)
                self._set_instruction(
                    f"Vertex {self._reposition_vertex_idx + 1} selected \u00b7 Click new position"
                )
                return True
            resolved = self.resolve_point(pos_qt, lock_axes=elem.axes)
            if resolved is not None:
                _ax, xd, yd = resolved
                elem.points[self._reposition_vertex_idx] = (xd, yd)
                elem.apply()
            self._finish_reposition_edit(elem)
            return True

        resolved = self.resolve_point(pos_qt, lock_axes=elem.axes)
        if resolved is None:
            return True
        _ax, xd, yd = resolved

        if kind == "redraw" and isinstance(elem, PolylineElement):
            self._points.append((xd, yd))
            self._set_instruction(
                f"{len(self._points)} pts \u00b7 Click next \u00b7 Enter or double-click to finish"
            )
            return True

        if kind == "move_label" and isinstance(elem, CalloutElement):
            elem.text_pos = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if kind == "move_anchor" and isinstance(elem, CalloutElement):
            elem.anchor = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if isinstance(elem, MeasurementElement):
            if kind == "move_bar":
                elem.bar_pos = xd if elem.orientation == "vertical" else yd
            elif kind == "move_ref":
                elem.ref = (xd, yd)
            elif kind == "move_study":
                elem.study = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if isinstance(elem, HLineElement):
            elem.y = yd
            elem.apply()
            self._finish_reposition_edit(elem)
        elif isinstance(elem, VLineElement):
            elem.x = xd
            elem.apply()
            self._finish_reposition_edit(elem)
        elif isinstance(elem, PointElement):
            elem.x, elem.y = xd, yd
            elem.apply()
            self._finish_reposition_edit(elem)
        elif isinstance(elem, TextElement):
            elem.pos = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
        elif isinstance(elem, AxLineElement):
            if not self._points:
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Pick second point for infinite line")
            else:
                elem.p1 = self._points[0]
                elem.p2 = (xd, yd)
                elem.apply()
                self._finish_reposition_edit(elem)
        else:
            self._finish_tool()
        return True

    def on_left_click(self, pos_qt: QtCore.QPointF) -> bool:
        if self.mode in (None, "inspect"):
            return False

        if self.mode == "edit":
            hit = self._hit_test(pos_qt)
            if hit is not None:
                self._hovered_element = None
                self.open_editor(hit)
            return True

        if self.mode == "reposition":
            return self._handle_reposition_click(pos_qt)

        resolved = self.resolve_point(pos_qt, lock_axes=self._anchor_axes)
        if resolved is None:
            return True
        ax, xd, yd = resolved

        if self.mode == "hline":
            elem = HLineElement(ax, yd)
            elem.apply()
            self.store.add(elem)
            self._finish_tool()
        elif self.mode == "vline":
            elem = VLineElement(ax, xd)
            elem.apply()
            self.store.add(elem)
            self._finish_tool()
        elif self.mode == "point":
            elem = PointElement(ax, xd, yd)
            elem.apply()
            self.store.add(elem)
            self._finish_tool()
        elif self.mode == "text":
            elem = TextElement(ax, (xd, yd))
            elem.apply()
            self._finish_tool()
            dlg = ElementEditorDialog(elem, parent=self._canvas)
            dlg.exec()
            if dlg.action in ("cancel", "delete"):
                elem.remove()
            else:
                self.store.add(elem)
                if dlg.action == "reposition" and dlg.reposition_mode:
                    self.start_reposition(elem, dlg.reposition_mode)
        elif self.mode == "axline":
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Pick second point")
            else:
                elem = AxLineElement(self._anchor_axes, self._points[0], (xd, yd))
                elem.apply()
                self.store.add(elem)
                self._finish_tool()
        elif self.mode == "polyline":
            if not self._points:
                self._anchor_axes = ax
            self._points.append((xd, yd))
            self._set_instruction(
                f"{len(self._points)} pts \u00b7 Click next \u00b7 Enter or double-click to finish"
            )
        elif self.mode == "callout":
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Position callout label")
            else:
                elem = CalloutElement(self._anchor_axes, self._points[0], (xd, yd))
                elem.apply()
                self.store.add(elem)
                self._finish_tool()
        elif self.mode in ("measure_v", "measure_h"):
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                self._axis_locked = True
                self._sync_measure_axis_lock()
            elif len(self._points) == 1:
                self._points.append((xd, yd))
                overlay = getattr(self._canvas, "tool_overlay", None)
                if overlay is not None:
                    overlay.axis_lock = None
                    overlay.refresh_snap()
                self._set_instruction("Click 3/3: Position dimension bar")
            else:
                orientation = "vertical" if self.mode == "measure_v" else "horizontal"
                bar_pos = xd if orientation == "vertical" else yd
                elem = MeasurementElement(
                    self._anchor_axes, orientation, self._points[0], self._points[1], bar_pos
                )
                elem.apply()
                self.store.add(elem)
                self._finish_tool()
        return True

    def _commit_polyline(self) -> bool:
        pts = list(self._points)
        if len(pts) >= 2 and pts[-1] == pts[-2]:
            pts.pop()
        if len(pts) < 2:
            return False
        if self.mode == "reposition" and isinstance(self._reposition_target, PolylineElement):
            self._reposition_target.points = pts
            self._reposition_target.apply()
            self._finish_reposition_edit(self._reposition_target)
            return True
        elem = PolylineElement(self._anchor_axes, pts)
        elem.apply()
        self.store.add(elem)
        self._finish_tool()
        return True

    def on_double_click(self, pos_qt: QtCore.QPointF) -> bool:
        if self.mode == "polyline" or (
            self.mode == "reposition" and self._reposition_kind == "redraw"
        ):
            return self._commit_polyline()
        return False

    def on_confirm(self) -> bool:
        if self.mode == "polyline" or (
            self.mode == "reposition" and self._reposition_kind == "redraw"
        ):
            return self._commit_polyline()
        return False

    def on_delete_key(self) -> bool:
        if self.mode == "edit" and self._hovered_element is not None:
            self.store.remove(self._hovered_element)
            self._hovered_element = None
            self._canvas.update()
            return True
        return False

    def open_editor(self, element: MarkupElement):
        backup = element.snapshot()
        dlg = ElementEditorDialog(element, parent=self._canvas)
        dlg.exec()
        if dlg.action in ("ok", "reposition") and element.snapshot() != backup:
            self.store.push_snapshot(element, backup)
        if dlg.action == "delete":
            self.store.remove(element)
        elif dlg.action == "reposition" and dlg.reposition_mode:
            self.start_reposition(element, dlg.reposition_mode)
        if self._canvas is not None:
            self._canvas.update()

    def _confirm_remove(self, element: MarkupElement):
        reply = QtWidgets.QMessageBox.question(
            self._canvas,
            "Delete Element",
            f"Delete this {element.display_name.lower()}?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            self.store.remove(element)

    def build_context_menu(self, pos_qt: QtCore.QPointF, parent=None) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(parent)
        win = parent.window() if parent is not None else None
        theme_name = getattr(win, "_theme", "light")
        if theme_name not in THEMES:
            theme_name = "light"
        fg = THEMES[theme_name]["text_secondary"]
        danger = "#F87171" if theme_name == "dark" else "#DC2626"

        def _icon(name: str, color: str = fg) -> QtGui.QIcon:
            return make_svg_icon(name, color, size=15)

        if self.mode == "polyline" and len(self._points) >= 2:
            act_fin = menu.addAction(_icon("check"), "Finish")
            act_fin.triggered.connect(self._commit_polyline)
            act_cancel = menu.addAction(_icon("close"), "Cancel")
            act_cancel.triggered.connect(self.cancel)
            menu.addSeparator()

        hit = self._hit_test(pos_qt)
        if hit is not None:
            act_edit = menu.addAction(_icon("edit"), "Edit\u2026")
            act_edit.triggered.connect(lambda _c=False, e=hit: self.open_editor(e))
            for mode_key, label in hit.reposition_modes():
                if (
                    mode_key == "delete_vertex"
                    and isinstance(hit, PolylineElement)
                    and len(hit.points) <= 2
                ):
                    continue
                icon_obj = _icon("delete_vertex") if mode_key == "delete_vertex" else _icon("move")
                act_rep = menu.addAction(icon_obj, label)
                act_rep.triggered.connect(
                    lambda _c=False, e=hit, mk=mode_key: self.start_reposition(e, mk)
                )
            act_del = menu.addAction(_icon("trash", danger), "Delete")
            act_del.triggered.connect(lambda _c=False, e=hit: self._confirm_remove(e))
            menu.addSeparator()

        const_menu = menu.addMenu(_icon("construction"), "Construction")
        for mode, icon_name, label in (
            ("hline", "hline", "Horizontal"),
            ("vline", "vline", "Vertical"),
            ("axline", "axline", "Infinite"),
            ("polyline", "polyline", "Polyline"),
            ("point", "point", "Point"),
        ):
            act = const_menu.addAction(_icon(icon_name), label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        ann_menu = menu.addMenu(_icon("annotation"), "Annotation")
        for mode, icon_name, label in (
            ("callout", "callout", "Callout"),
            ("text", "text", "Text"),
        ):
            act = ann_menu.addAction(_icon(icon_name), label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        meas_menu = menu.addMenu(_icon("measure"), "Measure")
        for mode, icon_name, label in (
            ("measure_v", "measure_v", "Vertical (\u0394y)"),
            ("measure_h", "measure_h", "Horizontal (\u0394x)"),
        ):
            act = meas_menu.addAction(_icon(icon_name), label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        menu.addSeparator()
        act_edit_mode = menu.addAction(_icon("select"), "Edit")
        act_edit_mode.triggered.connect(lambda: self.start_tool("edit"))

        return menu

    def paint_preview(
        self,
        painter: QtGui.QPainter,
        figure,
        canvas_size: QtCore.QSize,
        dpr: float,
    ):
        if self.mode is None or self._canvas is None:
            return
        canvas_h = float(canvas_size.height())
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is None:
            return

        if self.mode == "edit":
            if self._hovered_element is not None:
                is_dark = plot_is_dark(figure, (self._hovered_element.axes,))
                self._hovered_element.paint_highlight(painter, canvas_h, dpr, is_dark)
            return

        pos = overlay.constrained_pos or overlay.cursor_pos
        if pos is None:
            return
        snap = overlay.snap_result
        tx = snap.x_qt if snap is not None else float(pos.x())
        ty = snap.y_qt if snap is not None else float(pos.y())
        ax = self._anchor_axes or (snap.axes if snap is not None else None)
        if ax is None:
            axes_list = axes_at_point(figure, tx, ty, canvas_h, dpr)
            if not axes_list:
                return
            ax = axes_list[-1]
        st = ScaleTransform.from_axes(ax, canvas_h, dpr)
        if st is None:
            return

        is_dark = plot_is_dark(figure, (ax,))
        default_col = default_markup_color(ax)
        pt_to_px = float(figure.dpi) / (72.0 * max(1e-6, float(dpr)))
        snap_key = (snap.kind, round(snap.x_data, 9), round(snap.y_data, 9)) if snap is not None else None
        bypass_throttle = snap_key != self._last_preview_snap_key
        self._last_preview_snap_key = snap_key

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0))

        kind = self.mode
        elem = self._reposition_target
        if kind == "reposition" and elem is not None:
            rk = self._reposition_kind
            gc = self._ghost_color(elem.color, elem.alpha)
            if isinstance(elem, HLineElement):
                painter.setPen(QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle)))
                painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
                if elem.show_label:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    lbl = elem.label_text.strip() or (
                        f"y = {cur_d[1]:.{elem.decimals}f}" if cur_d is not None else elem.formatted_label()
                    )
                    lx = st.ax_x0 + 0.99 * (st.ax_x1 - st.ax_x0)
                    self._draw_ghost_text_sprite(
                        painter, ax, figure, dpr, lx, ty, lbl, 8.5, elem.color, elem.alpha, is_dark,
                        box_visible=False, ha="right", va="bottom", throttle_key="hline", bypass_throttle=bypass_throttle,
                    )
            elif isinstance(elem, VLineElement):
                painter.setPen(QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle)))
                painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
                if elem.show_label:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    lbl = elem.label_text.strip() or (
                        f"x = {cur_d[0]:.{elem.decimals}f}" if cur_d is not None else elem.formatted_label()
                    )
                    ly = st.ax_y1 - 0.99 * (st.ax_y1 - st.ax_y0)
                    self._draw_ghost_text_sprite(
                        painter, ax, figure, dpr, tx, ly, lbl, 8.5, elem.color, elem.alpha, is_dark,
                        box_visible=False, ha="left", va="top", throttle_key="vline", bypass_throttle=bypass_throttle,
                    )
            elif isinstance(elem, PointElement):
                marker = elem.marker if elem.marker != "None" else "o"
                self._draw_ghost_marker(painter, tx, ty, marker, elem.markersize, gc, pt_to_px=pt_to_px)
                if elem.show_coords:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    if cur_d is not None:
                        lbl = f"({cur_d[0]:.{elem.decimals}f}, {cur_d[1]:.{elem.decimals}f})"
                        self._draw_ghost_text_sprite(
                            painter, ax, figure, dpr, tx + 8.0 * pt_to_px, ty - 8.0 * pt_to_px, lbl, 8.5, elem.color, elem.alpha, is_dark,
                            box_visible=True, ha="left", va="baseline", throttle_key="point", bypass_throttle=bypass_throttle,
                        )
            elif isinstance(elem, TextElement):
                self._draw_ghost_text_sprite(
                    painter, ax, figure, dpr, tx, ty, elem.text, elem.fontsize, elem.color, elem.alpha, is_dark,
                    box_visible=elem.box_visible, box_outline=elem.box_outline, box_shape=elem.box_shape,
                    box_linewidth=elem.box_linewidth, ha="left", va="baseline",
                )
            elif isinstance(elem, CalloutElement) and rk in ("move_label", "move_anchor"):
                if rk == "move_label":
                    ap = data_to_qt(ax, elem.anchor[0], elem.anchor[1], canvas_h, dpr)
                    tp = (tx, ty)
                    text = elem.formatted_text()
                    tkey = None
                else:
                    ap = (tx, ty)
                    tp = data_to_qt(ax, elem.text_pos[0], elem.text_pos[1], canvas_h, dpr)
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    text = elem.formatted_text(anchor=cur_d) if cur_d is not None else elem.formatted_text()
                    tkey = "callout_anchor"
                if ap is not None and tp is not None:
                    sp = self._sprite_cache.get(
                        ax, figure, dpr, text, elem.fontsize, elem.color, elem.alpha, is_dark,
                        box_visible=elem.box_visible, box_outline=elem.box_outline, box_shape=elem.box_shape,
                        box_linewidth=elem.box_linewidth, ha="left", va="baseline",
                        throttle_key=tkey, bypass_throttle=bypass_throttle,
                    )
                    if elem.arrowstyle != "None" and sp is not None:
                        box_rect = sp.box_rect_rel_qt.translated(tp[0], tp[1])
                        tail = clip_segment_to_rect_edge(ap, box_rect)
                        if tail is not None:
                            self._draw_ghost_arrow(
                                painter, ap, tail, gc, elem.linewidth, elem.arrowstyle,
                                pt_to_px=pt_to_px, mutation_scale=elem.fontsize, shrink=2.0 * pt_to_px,
                            )
                    if sp is not None:
                        self._blit_sprite(painter, sp, tp[0], tp[1], dpr)
            elif isinstance(elem, AxLineElement) and self._points:
                painter.setPen(QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle)))
                self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
                p1_qt = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if p1_qt is not None:
                    self._draw_ghost_marker(painter, p1_qt[0], p1_qt[1], "o", 5.0, gc, pt_to_px=pt_to_px)
            elif isinstance(elem, PolylineElement) and rk == "delete_vertex":
                vi = elem.nearest_vertex_index(tx, ty, canvas_h, dpr)
                if 0 <= vi < len(elem.points):
                    vq = data_to_qt(ax, elem.points[vi][0], elem.points[vi][1], canvas_h, dpr)
                    if vq is not None:
                        del_col = QtGui.QColor("#F87171") if is_dark else QtGui.QColor("#DC2626")
                        painter.setPen(QtGui.QPen(del_col, 2.0))
                        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                        hr = max(6.0, 0.5 * elem.markersize * pt_to_px + 3.0)
                        painter.drawEllipse(QtCore.QPointF(vq[0], vq[1]), hr, hr)
                        painter.drawLine(QtCore.QLineF(vq[0] - 4.0, vq[1] - 4.0, vq[0] + 4.0, vq[1] + 4.0))
                        painter.drawLine(QtCore.QLineF(vq[0] - 4.0, vq[1] + 4.0, vq[0] + 4.0, vq[1] - 4.0))
            elif isinstance(elem, PolylineElement) and rk == "move_vertex":
                if self._reposition_vertex_idx is None:
                    vi = elem.nearest_vertex_index(tx, ty, canvas_h, dpr)
                    if 0 <= vi < len(elem.points):
                        vq = data_to_qt(ax, elem.points[vi][0], elem.points[vi][1], canvas_h, dpr)
                        if vq is not None:
                            painter.setPen(QtGui.QPen(gc, 2.0))
                            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                            hr = max(6.0, 0.5 * elem.markersize * pt_to_px + 3.0)
                            painter.drawEllipse(QtCore.QPointF(vq[0], vq[1]), hr, hr)
                else:
                    vi = self._reposition_vertex_idx
                    pts_qt = []
                    for i, (px, py) in enumerate(elem.points):
                        if i == vi:
                            pts_qt.append((tx, ty))
                        else:
                            pq = data_to_qt(ax, px, py, canvas_h, dpr)
                            if pq is not None:
                                pts_qt.append(pq)
                    self._draw_ghost_polyline(
                        painter, pts_qt, gc, elem.linewidth, elem.linestyle, elem.marker, elem.markersize, elem.closed, pt_to_px=pt_to_px
                    )
            elif isinstance(elem, MeasurementElement):
                cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                if cur_d is not None:
                    ref_d, study_d, bar_d = elem.ref, elem.study, elem.bar_pos
                    if rk == "move_bar":
                        bar_d = cur_d[0] if elem.orientation == "vertical" else cur_d[1]
                    elif rk == "move_ref":
                        ref_d = cur_d
                    elif rk == "move_study":
                        study_d = cur_d
                    self._draw_measurement_preview(
                        painter,
                        ax,
                        figure,
                        elem.orientation,
                        ref_d,
                        study_d,
                        bar_d,
                        canvas_h,
                        dpr,
                        elem.color,
                        elem.alpha,
                        gc,
                        is_dark,
                        linewidth=elem.linewidth,
                        fontsize=elem.fontsize,
                        box_visible=elem.box_visible,
                        box_outline=elem.box_outline,
                        box_shape=elem.box_shape,
                        box_linewidth=elem.box_linewidth,
                        decimals=elem.decimals,
                        pct_decimals=elem.pct_decimals,
                        display_mode=elem.display_mode,
                        label_text=elem.label_text,
                        pt_to_px=pt_to_px,
                        throttle_key=None if rk == "move_bar" else f"meas_{rk}",
                        bypass_throttle=bypass_throttle,
                    )
            elif isinstance(elem, PolylineElement) and rk == "redraw" and self._points:
                pts_qt = [data_to_qt(ax, x, y, canvas_h, dpr) for x, y in self._points]
                pts_qt = [p for p in pts_qt if p is not None]
                pts_qt.append((tx, ty))
                self._draw_ghost_polyline(
                    painter, pts_qt, gc, elem.linewidth, elem.linestyle, elem.marker, elem.markersize, elem.closed, pt_to_px=pt_to_px
                )
        else:
            gc = self._ghost_color(default_col, 1.0)
            if kind == "hline":
                painter.setPen(QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
            elif kind == "vline":
                painter.setPen(QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
            elif kind == "point":
                self._draw_ghost_marker(painter, tx, ty, "o", 7.0, gc, pt_to_px=pt_to_px)
            elif kind == "text":
                self._draw_ghost_text_sprite(
                    painter, ax, figure, dpr, tx, ty, "Note", 10.0, default_col, 1.0, is_dark,
                    box_visible=True, box_outline=True, ha="left", va="baseline",
                )
            elif kind == "axline" and self._points:
                painter.setPen(QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine))
                self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
                p1_qt = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if p1_qt is not None:
                    self._draw_ghost_marker(painter, p1_qt[0], p1_qt[1], "o", 5.0, gc, pt_to_px=pt_to_px)
            elif kind == "polyline" and self._points:
                pts_qt = [data_to_qt(ax, x, y, canvas_h, dpr) for x, y in self._points]
                pts_qt = [p for p in pts_qt if p is not None]
                pts_qt.append((tx, ty))
                self._draw_ghost_polyline(painter, pts_qt, gc, 0.75, "-", "o", 4.5, closed=False, pt_to_px=pt_to_px)
            elif kind == "callout" and self._points:
                ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if ap is not None:
                    lbl = f"({self._points[0][0]:.3f}, {self._points[0][1]:.3f})"
                    sp = self._sprite_cache.get(
                        ax, figure, dpr, lbl, 9.5, default_col, 1.0, is_dark,
                        box_visible=True, box_outline=True, ha="left", va="baseline",
                    )
                    if sp is not None:
                        box_rect = sp.box_rect_rel_qt.translated(tx, ty)
                        tail = clip_segment_to_rect_edge(ap, box_rect)
                        if tail is not None:
                            self._draw_ghost_arrow(
                                painter, ap, tail, gc, 0.75, "->",
                                pt_to_px=pt_to_px, mutation_scale=9.5, shrink=2.0 * pt_to_px,
                            )
                        self._blit_sprite(painter, sp, tx, ty, dpr)
            elif kind in ("measure_v", "measure_h") and self._points:
                orientation = "vertical" if kind == "measure_v" else "horizontal"
                if len(self._points) == 1:
                    ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                    if ap is not None:
                        painter.setPen(QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine))
                        painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
                        self._draw_ghost_marker(painter, ap[0], ap[1], "o", 4.5, gc, pt_to_px=pt_to_px)
                else:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    if cur_d is not None:
                        bar_d = cur_d[0] if orientation == "vertical" else cur_d[1]
                        self._draw_measurement_preview(
                            painter,
                            ax,
                            figure,
                            orientation,
                            self._points[0],
                            self._points[1],
                            bar_d,
                            canvas_h,
                            dpr,
                            default_col,
                            1.0,
                            gc,
                            is_dark,
                            pt_to_px=pt_to_px,
                        )

        painter.restore()

    @staticmethod
    def _blit_sprite(painter: QtGui.QPainter, sprite: _LabelSprite, x: float, y: float, dpr: float):
        draw_x = round((x + sprite.anchor_dx_qt) * dpr) / dpr
        draw_y = round((y + sprite.anchor_dy_qt) * dpr) / dpr
        painter.save()
        painter.setOpacity(0.85)
        painter.drawImage(QtCore.QPointF(draw_x, draw_y), sprite.image)
        painter.restore()

    def _draw_ghost_text_sprite(
        self,
        painter: QtGui.QPainter,
        ax,
        figure,
        dpr: float,
        x: float,
        y: float,
        text: str,
        fontsize: float,
        color: str,
        alpha: float,
        is_dark: bool,
        box_visible: bool = True,
        box_outline: bool = True,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        ha: str = "left",
        va: str = "baseline",
        multialignment: str = "left",
        fontfamily: str | None = None,
        throttle_key: str | None = None,
        bypass_throttle: bool = False,
    ) -> QtCore.QRectF | None:
        sp = self._sprite_cache.get(
            ax, figure, dpr, text, fontsize, color, alpha, is_dark,
            box_visible=box_visible, box_outline=box_outline, box_shape=box_shape, box_linewidth=box_linewidth, ha=ha, va=va,
            multialignment=multialignment, fontfamily=fontfamily, throttle_key=throttle_key, bypass_throttle=bypass_throttle,
        )
        if sp is None:
            return None
        self._blit_sprite(painter, sp, x, y, dpr)
        return sp.box_rect_rel_qt.translated(x, y)

    @staticmethod
    def _ghost_color(color_str: str, base_alpha: float = 1.0) -> QtGui.QColor:
        c = QtGui.QColor(color_str)
        c.setAlphaF(max(0.15, min(1.0, float(base_alpha) * 0.85)))
        return c

    @staticmethod
    def _draw_ghost_marker(
        painter: QtGui.QPainter,
        x: float,
        y: float,
        marker: str,
        markersize: float,
        color: QtGui.QColor,
        pt_to_px: float = 100.0 / 72.0,
    ):
        if marker == "None":
            return
        r = 2.0 if marker == "." else max(2.0, 0.5 * float(markersize) * pt_to_px)
        painter.save()
        painter.setPen(QtGui.QPen(color, max(0.8, pt_to_px)))
        painter.setBrush(color if marker in ("o", "s", "^", "D", ".") else QtCore.Qt.BrushStyle.NoBrush)
        if marker in ("o", "."):
            painter.drawEllipse(QtCore.QPointF(x, y), r, r)
        elif marker == "s":
            painter.drawRect(QtCore.QRectF(x - r, y - r, r * 2.0, r * 2.0))
        elif marker == "^":
            painter.drawPolygon(
                QtGui.QPolygonF(
                    [QtCore.QPointF(x, y - r), QtCore.QPointF(x + r, y + r * 0.8), QtCore.QPointF(x - r, y + r * 0.8)]
                )
            )
        elif marker == "D":
            painter.drawPolygon(
                QtGui.QPolygonF(
                    [QtCore.QPointF(x, y - r), QtCore.QPointF(x + r, y), QtCore.QPointF(x, y + r), QtCore.QPointF(x - r, y)]
                )
            )
        elif marker == "x":
            painter.drawLines([QtCore.QLineF(x - r, y - r, x + r, y + r), QtCore.QLineF(x - r, y + r, x + r, y - r)])
        elif marker == "+":
            painter.drawLines([QtCore.QLineF(x - r, y, x + r, y), QtCore.QLineF(x, y - r, x, y + r)])
        else:
            painter.drawEllipse(QtCore.QPointF(x, y), r, r)
        painter.restore()

    @staticmethod
    def _draw_ghost_arrow(
        painter: QtGui.QPainter,
        p_start: tuple[float, float],
        p_end: tuple[float, float],
        color: QtGui.QColor,
        linewidth: float,
        arrowstyle: str,
        pt_to_px: float = 100.0 / 72.0,
        mutation_scale: float = 10.0,
        shrink: float = 0.0,
    ):
        dx = p_start[0] - p_end[0]
        dy = p_start[1] - p_end[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return
        ux, uy = dx / length, dy / length
        if shrink > 0.0:
            if length <= shrink * 2.0:
                return
            p_start = (p_start[0] - ux * shrink, p_start[1] - uy * shrink)
            p_end = (p_end[0] + ux * shrink, p_end[1] + uy * shrink)
            length -= shrink * 2.0

        lw_px = max(0.8, float(linewidth) * pt_to_px)
        painter.save()
        painter.setPen(QtGui.QPen(color, lw_px))
        painter.drawLine(QtCore.QLineF(p_start[0], p_start[1], p_end[0], p_end[1]))
        if arrowstyle != "-" and length >= 6.0:
            ah = 0.4 * float(mutation_scale) * pt_to_px
            aw = 0.2 * float(mutation_scale) * pt_to_px

            def _head(tip, sdx, sdy):
                bx = tip[0] - sdx * ah
                by = tip[1] - sdy * ah
                p_l = QtCore.QPointF(bx - sdy * aw, by + sdx * aw)
                p_r = QtCore.QPointF(bx + sdy * aw, by - sdx * aw)
                if arrowstyle in ("-|>", "fancy"):
                    painter.setBrush(color)
                    painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(tip[0], tip[1]), p_l, p_r]))
                else:
                    painter.drawLine(QtCore.QLineF(tip[0], tip[1], p_l.x(), p_l.y()))
                    painter.drawLine(QtCore.QLineF(tip[0], tip[1], p_r.x(), p_r.y()))

            if arrowstyle == "<->":
                _head(p_start, ux, uy)
                _head(p_end, -ux, -uy)
            else:
                _head(p_start, ux, uy)
        painter.restore()

    @classmethod
    def _draw_ghost_polyline(
        cls,
        painter: QtGui.QPainter,
        pts_qt: list[tuple[float, float]],
        color: QtGui.QColor,
        linewidth: float,
        linestyle: str,
        marker: str,
        markersize: float,
        closed: bool = False,
        pt_to_px: float = 100.0 / 72.0,
    ):
        if not pts_qt:
            return
        draw_pts = [*pts_qt, pts_qt[0]] if closed and len(pts_qt) >= 3 else pts_qt
        if len(draw_pts) >= 2:
            painter.save()
            painter.setPen(QtGui.QPen(color, max(0.8, float(linewidth) * pt_to_px), qt_pen_style(linestyle)))
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in draw_pts]))
            painter.restore()
        for px, py in pts_qt:
            cls._draw_ghost_marker(painter, px, py, marker, markersize, color, pt_to_px=pt_to_px)

    @staticmethod
    def _draw_extended_line(painter, ax, p1_data, p2_qt, st, canvas_h, dpr):
        p1 = data_to_qt(ax, p1_data[0], p1_data[1], canvas_h, dpr)
        if p1 is None:
            return
        dx = p2_qt[0] - p1[0]
        dy = p2_qt[1] - p1[1]
        norm = (dx * dx + dy * dy) ** 0.5
        if norm < 1e-6:
            return
        span = max(st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0) * 2.0
        ux, uy = dx / norm, dy / norm
        painter.drawLine(
            QtCore.QLineF(p1[0] - ux * span, p1[1] - uy * span, p1[0] + ux * span, p1[1] + uy * span)
        )

    def _draw_measurement_preview(
        self,
        painter,
        ax,
        figure,
        orientation: str,
        ref_d,
        study_d,
        bar_pos_d: float,
        canvas_h: float,
        dpr: float,
        color_str: str,
        base_alpha: float,
        color: QtGui.QColor,
        is_dark: bool,
        linewidth: float = 0.75,
        fontsize: float = 7.5,
        box_visible: bool = False,
        box_outline: bool = True,
        box_shape: str = "rounded",
        box_linewidth: float = 0.5,
        decimals: int = 3,
        pct_decimals: int = 2,
        display_mode: str = "both",
        label_text: str = "",
        pt_to_px: float = 100.0 / 72.0,
        throttle_key: str | None = None,
        bypass_throttle: bool = False,
    ):
        xr, yr = ref_d
        xs, ys = study_d
        vertical = orientation == "vertical"
        if vertical:
            b0 = data_to_qt(ax, bar_pos_d, yr, canvas_h, dpr)
            b1 = data_to_qt(ax, bar_pos_d, ys, canvas_h, dpr)
            w_ref = data_to_qt(ax, xr, yr, canvas_h, dpr)
            w_std = data_to_qt(ax, xs, ys, canvas_h, dpr)
            mid_d = (bar_pos_d, scale_midpoint(ax, yr, ys, is_x=False))
            r_val, s_val = yr, ys
        else:
            b0 = data_to_qt(ax, xr, bar_pos_d, canvas_h, dpr)
            b1 = data_to_qt(ax, xs, bar_pos_d, canvas_h, dpr)
            w_ref = data_to_qt(ax, xr, yr, canvas_h, dpr)
            w_std = data_to_qt(ax, xs, ys, canvas_h, dpr)
            mid_d = (scale_midpoint(ax, xr, xs, is_x=True), bar_pos_d)
            r_val, s_val = xr, xs
        if b0 is None or b1 is None or w_ref is None or w_std is None:
            return

        # Witness lines (dotted, matching MeasurementElement.apply)
        w_color = QtGui.QColor(color)
        w_color.setAlphaF(color.alphaF() * 0.75)
        painter.setPen(QtGui.QPen(w_color, max(0.5, linewidth * 0.65 * pt_to_px), QtCore.Qt.PenStyle.DotLine))
        painter.drawLine(QtCore.QLineF(w_ref[0], w_ref[1], b0[0], b0[1]))
        painter.drawLine(QtCore.QLineF(w_std[0], w_std[1], b1[0], b1[1]))

        # Anchor dots
        self._draw_ghost_marker(painter, w_ref[0], w_ref[1], "o", 3.5, color, pt_to_px=pt_to_px)
        self._draw_ghost_marker(painter, w_std[0], w_std[1], "o", 3.5, color, pt_to_px=pt_to_px)

        # Dimension bar & arrowheads (matches Matplotlib mutation_scale=10pt, shrink=0)
        self._draw_ghost_arrow(
            painter, b0, b1, color, linewidth, "<->", pt_to_px=pt_to_px, mutation_scale=10.0, shrink=0.0
        )

        # Live formatted readout sprite
        mid_qt = data_to_qt(ax, mid_d[0], mid_d[1], canvas_h, dpr)
        if mid_qt is None:
            return
        text = format_measurement_text(
            orientation,
            r_val,
            s_val,
            decimals=decimals,
            pct_decimals=pct_decimals,
            display_mode=display_mode,
            label_text=label_text,
        )
        ox = 8.0 * pt_to_px if vertical else 0.0
        oy = 0.0 if vertical else -8.0 * pt_to_px
        ha = "left" if vertical else "center"
        va = "center" if vertical else "bottom"
        self._draw_ghost_text_sprite(
            painter, ax, figure, dpr, mid_qt[0] + ox, mid_qt[1] + oy, text, fontsize, color_str, base_alpha, is_dark,
            box_visible=box_visible, box_outline=box_outline, box_shape=box_shape, box_linewidth=box_linewidth, ha=ha, va=va, multialignment="left",
            fontfamily="monospace", throttle_key=throttle_key, bypass_throttle=bypass_throttle,
        )

    def release(self):
        self.cancel()
        self._sprite_cache.clear()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and self.paint_preview in overlay.extra_canvas_painters:
            overlay.extra_canvas_painters.remove(self.paint_preview)
        self.store.release()
        self._canvas = None
