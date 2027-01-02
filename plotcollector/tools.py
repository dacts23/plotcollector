from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

from .editor import ElementEditorDialog
from .elements import (
    AxLineElement,
    CalloutElement,
    DiagonalMeasurementElement,
    HLineElement,
    MarkupElement,
    MarkupStore,
    MeasurementElement,
    PointElement,
    PolylineElement,
    ShapeElement,
    SpanElement,
    TextElement,
    VLineElement,
    data_to_qt,
    deserialize_element,
    qt_to_data,
    serialize_element,
)
from .label_cache import _MplLabelSpriteCache
from .preview import paint_tool_preview
from .spatial import axes_at_point
from .theme import THEMES, make_svg_icon


_TOOL_META = {
    "inspect": ("Snap Inspect", "Move cursor to snap to lines, scatter points, or intersections"),
    "hline": ("Horizontal Line", "Click to place horizontal line"),
    "vline": ("Vertical Line", "Click to place vertical line"),
    "hspan": ("Horizontal Band", "Click 1/2: Pick first Y edge"),
    "vspan": ("Vertical Band", "Click 1/2: Pick first X edge"),
    "shape_rect": ("Rectangle", "Click 1/2: Pick first corner"),
    "shape_square": ("Square (Center)", "Click 1/2: Pick center"),
    "shape_square_corners": ("Square (Corners)", "Click 1/2: Pick first corner"),
    "shape_oval": ("Oval", "Click 1/2: Pick center"),
    "shape_foci_ellipse": ("Ellipse (Foci)", "Click 1/3: Pick focus 1"),
    "shape_circle": ("Circle", "Click 1/2: Pick center"),
    "shape_triangle": ("Triangle", "Click 1/3: Pick vertex 1"),
    "axline": ("Infinite Line", "Click 1/2: Pick first point"),
    "polyline": ("Polyline", "Click to add vertices \u00b7 Enter or double-click to finish"),
    "point": ("Point", "Click to place point"),
    "callout": ("Callout Annotation", "Click 1/2: Pick anchor point"),
    "text": ("Text Note", "Click to place text note"),
    "measure_v": ("Vertical Measurement", "Click 1/3: Pick reference point"),
    "measure_h": ("Horizontal Measurement", "Click 1/3: Pick reference point"),
    "measure_d": ("Diagonal Measurement", "Click 1/2: Pick reference point"),
    "extrema_max": ("Mark Maximum", "Click a curve to mark its maximum"),
    "extrema_min": ("Mark Minimum", "Click a curve to mark its minimum"),
    "extrema_minmax": ("Mark Min & Max", "Click a curve to mark its min & max"),
    "extrema_p2p": ("Mark Peak-to-Peak", "Click a curve to mark its peak-to-peak (\u0394y)"),
    "edit": ("Edit Element", "Hover & click any markup to edit \u00b7 Arrows nudge \u00b7 Ctrl+D duplicate \u00b7 Del delete"),
}


_STYLE_KEYS = (
    "color", "alpha", "linewidth", "linestyle", "fontsize", "arrowstyle",
    "fill_enabled", "fill_color", "fill_alpha", "hatch", "hatch_density",
    "show_prefix", "show_pivots", "label_side", "show_point", "show_slope",
)


def _style_family(elem: MarkupElement) -> str:
    if isinstance(elem, ShapeElement):
        return "shape"
    if isinstance(elem, SpanElement):
        return "span"
    if isinstance(elem, (MeasurementElement, DiagonalMeasurementElement)):
        return "measure"
    if isinstance(elem, (HLineElement, VLineElement, AxLineElement)):
        return "line"
    return elem.kind


def _target_axes(canvas, pos_qt: QtCore.QPointF):
    if canvas is None or canvas.figure is None:
        return None
    axes_list = axes_at_point(
        canvas.figure, float(pos_qt.x()), float(pos_qt.y()),
        float(canvas.height()), float(canvas.device_pixel_ratio),
    )
    return axes_list[-1] if axes_list else (canvas.figure.axes[0] if canvas.figure.axes else None)


class ToolController(QtCore.QObject):
    modeChanged = QtCore.Signal()

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self._canvas = canvas
        self.store = MarkupStore(on_change=self._on_store_changed)
        self.mode: str | None = None
        self._points: list[tuple[float, float]] = []
        self._anchor_axes = None
        self._hovered_element: MarkupElement | None = None
        self._hovered_line = None
        self._hovered_line_cache = None
        self._reposition_target: MarkupElement | None = None
        self._reposition_kind: str | None = None
        self._reposition_backup: dict | None = None
        self._reposition_vertex_idx: int | None = None
        self._axis_locked: bool = True
        self._in_cancel = False
        self._last_preview_snap_key = None
        self._last_style: dict[str, dict] = {}
        self._last_element: MarkupElement | None = None
        self._sprite_cache = _MplLabelSpriteCache(
            on_flush=canvas.update if canvas is not None else None,
            parent=canvas,
        )

        overlay = getattr(canvas, "tool_overlay", None)
        if overlay is not None:
            overlay.extra_canvas_painters.append(self.paint_preview)

    def _on_store_changed(self):
        if (
            self._hovered_element is not None
            and self._hovered_element not in self.store.elements
        ):
            self._hovered_element = None
        if (
            self._last_element is not None
            and self._last_element not in self.store.elements
        ):
            self._last_element = None
        self.modeChanged.emit()

    def _clear_state(self):
        self.mode = None
        self._points.clear()
        self._anchor_axes = None
        self._hovered_element = None
        self._hovered_line = None
        self._hovered_line_cache = None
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
            overlay.activate(
                title, instruction, show_crosshair=(mode != "edit" and not mode.startswith("extrema_"))
            )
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
            "move_slope": "Click new position for slope label",
            "move_label": "Click new position for callout label",
            "move_anchor": "Click new anchor point for callout",
            "move_vertex": "Click near a vertex to pick it, then click its new location",
            "delete_vertex": "Click near a vertex to delete it (Ctrl+Z to undo)",
            "redraw": "Click new vertices \u00b7 Enter or double-click to finish",
            "move_bar": "Click to position dimension bar",
            "move_ref": "Click new reference point (Pt 1)",
            "move_study": "Click new study point (Pt 2)",
            "move_start": "Click new position for Edge 1",
            "move_end": "Click new position for Edge 2",
            "move_p0": "Click new position for Corner 1",
            "move_p1": "Click new position for Corner 2",
            "move_center": "Click new center",
            "move_radius": "Click point on circle to set radius",
            "move_radii": "Click to set semi-axes (rx, ry)",
            "move_size": "Click to set square side",
            "move_v0": "Click new position for vertex 1",
            "move_v1": "Click new position for vertex 2",
            "move_v2": "Click new position for vertex 3",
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

    def _pick_data_line(self, pos_qt: QtCore.QPointF, radius_px: float = 14.0):
        ax = _target_axes(self._canvas, pos_qt)
        if ax is None:
            return None
        ch = float(self._canvas.height())
        dpr = float(self._canvas.device_pixel_ratio)
        qx, qy = float(pos_qt.x()), float(pos_qt.y())
        best_ln = None
        best_d = radius_px
        for ln in ax.get_lines():
            if (
                not ln.get_visible()
                or getattr(ln, "_pc_markup", False)
                or getattr(ln, "_pc_non_snappable", False)
            ):
                continue
            try:
                disp = ln.get_transform().transform(np.asarray(ln.get_xydata(), dtype=np.float64))
            except (ValueError, TypeError):
                continue
            if disp.shape[0] < 2:
                continue
            lx = disp[:, 0] / dpr
            ly = ch - disp[:, 1] / dpr
            x0, y0, x1, y1 = lx[:-1], ly[:-1], lx[1:], ly[1:]
            finite = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)
            if not np.any(finite):
                continue
            x0, y0, x1, y1 = x0[finite], y0[finite], x1[finite], y1[finite]
            dx, dy = x1 - x0, y1 - y0
            len2 = dx * dx + dy * dy
            safe = np.where(len2 > 1e-12, len2, 1.0)
            t = np.clip(((qx - x0) * dx + (qy - y0) * dy) / safe, 0.0, 1.0)
            d = float(np.min(np.hypot(qx - (x0 + t * dx), qy - (y0 + t * dy))))
            if d <= best_d:
                best_d = d
                best_ln = ln
        return best_ln

    def on_mouse_move(self, pos_qt: QtCore.QPointF):
        if self._canvas is None:
            return
        if self.mode == "edit":
            hit = self._hit_test(pos_qt)
            if hit is not self._hovered_element:
                self._hovered_element = hit
                self._canvas.update()
        elif self.mode is not None and self.mode.startswith("extrema_"):
            ln = self._pick_data_line(pos_qt)
            if ln is not self._hovered_line:
                self._hovered_line = ln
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
            if resolved is None:
                return True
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

        if kind == "move_slope" and isinstance(elem, AxLineElement):
            elem.slope_pos = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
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

        if isinstance(elem, ShapeElement):
            if kind == "move_center":
                elem.center = (xd, yd)
            elif kind == "move_radius":
                elem.radius = math.hypot(xd - elem.p0[0], yd - elem.p0[1])
            elif kind == "move_radii":
                elem.rx = abs(xd - elem.p0[0])
                elem.ry = abs(yd - elem.p0[1])
            elif kind == "move_size":
                elem.side = 2.0 * max(abs(xd - elem.p0[0]), abs(yd - elem.p0[1]))
            elif kind in ("move_p0", "move_v0"):
                elem.p0 = (xd, yd)
            elif kind in ("move_p1", "move_v1"):
                elem.p1 = (xd, yd)
            elif kind == "move_v2":
                elem.p2 = (xd, yd)
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if isinstance(elem, SpanElement):
            val = yd if elem.orientation == "horizontal" else xd
            if kind == "move_start":
                elem.v0 = val
            elif kind == "move_end":
                elem.v1 = val
            elem.apply()
            self._finish_reposition_edit(elem)
            return True

        if isinstance(elem, DiagonalMeasurementElement):
            if kind == "move_ref":
                elem.ref = (xd, yd)
            elif kind == "move_study":
                elem.study = (xd, yd)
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
                elem.slope_pos = None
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

        if self.mode.startswith("extrema_"):
            ln = self._pick_data_line(pos_qt)
            if ln is not None:
                self.mark_curve_extrema(ln, self.mode[8:])
                self._finish_tool()
            return True

        if self.mode == "reposition":
            return self._handle_reposition_click(pos_qt)

        resolved = self.resolve_point(pos_qt, lock_axes=self._anchor_axes)
        if resolved is None:
            return True
        ax, xd, yd = resolved

        if self.mode == "hline":
            elem = HLineElement(ax, yd)
            self._apply_last_style(elem)
            elem.apply()
            self._add_element(elem)
            self._finish_tool()
        elif self.mode == "vline":
            elem = VLineElement(ax, xd)
            self._apply_last_style(elem)
            elem.apply()
            self._add_element(elem)
            self._finish_tool()
        elif self.mode == "point":
            elem = PointElement(ax, xd, yd)
            self._apply_last_style(elem)
            elem.apply()
            self._add_element(elem)
            self._finish_tool()
        elif self.mode == "text":
            elem = TextElement(ax, (xd, yd))
            self._apply_last_style(elem)
            elem.apply()
            self._finish_tool()
            dlg = ElementEditorDialog(elem, parent=self._canvas)
            dlg.exec()
            if dlg.action in ("cancel", "delete"):
                elem.remove()
            else:
                self._add_element(elem)
                if dlg.action == "reposition" and dlg.reposition_mode:
                    self.start_reposition(elem, dlg.reposition_mode)
        elif self.mode.startswith("shape_"):
            shape_name = self.mode[6:]
            if shape_name in ("triangle", "foci_ellipse"):
                if not self._points:
                    self._anchor_axes = ax
                self._points.append((xd, yd))
                if len(self._points) == 1:
                    self._set_instruction(
                        "Click 2/3: Pick focus 2" if shape_name == "foci_ellipse" else "Click 2/3: Pick vertex 2"
                    )
                elif len(self._points) == 2:
                    self._set_instruction(
                        "Click 3/3: Pick point on ellipse" if shape_name == "foci_ellipse" else "Click 3/3: Pick vertex 3"
                    )
                else:
                    elem = ShapeElement(
                        self._anchor_axes, shape_name, self._points[0], self._points[1], self._points[2]
                    )
                    self._apply_last_style(elem)
                    elem.apply()
                    self._add_element(elem)
                    self._finish_tool()
            elif not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                msg = {
                    "circle": "Click 2/2: Pick point on circle (radius)",
                    "oval": "Click 2/2: Set horizontal & vertical radii",
                    "square": "Click 2/2: Set square side",
                }.get(shape_name, "Click 2/2: Pick opposite corner")
                self._set_instruction(msg)
            else:
                p0 = self._points[0]
                if shape_name == "circle":
                    r = max(1e-6, math.hypot(xd - p0[0], yd - p0[1]))
                    p1 = (p0[0] + r, p0[1] + r)
                elif shape_name == "square":
                    half = max(1e-6, max(abs(xd - p0[0]), abs(yd - p0[1])))
                    p1 = (p0[0] + half, p0[1] + half)
                elif shape_name == "square_corners":
                    s = max(1e-6, max(abs(xd - p0[0]), abs(yd - p0[1])))
                    sx = 1.0 if xd >= p0[0] else -1.0
                    sy = 1.0 if yd >= p0[1] else -1.0
                    p1 = (p0[0] + sx * s, p0[1] + sy * s)
                elif shape_name == "oval":
                    p1 = (p0[0] + max(1e-6, abs(xd - p0[0])), p0[1] + max(1e-6, abs(yd - p0[1])))
                else:
                    p1 = (xd, yd)
                elem = ShapeElement(self._anchor_axes, shape_name, p0, p1)
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
                self._finish_tool()
        elif self.mode in ("hspan", "vspan"):
            orientation = "horizontal" if self.mode == "hspan" else "vertical"
            val = yd if orientation == "horizontal" else xd
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                edge = "Y" if orientation == "horizontal" else "X"
                self._set_instruction(f"Click 2/2: Pick second {edge} edge")
            else:
                v0 = self._points[0][1] if orientation == "horizontal" else self._points[0][0]
                elem = SpanElement(self._anchor_axes, orientation, v0, val)
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
                self._finish_tool()
        elif self.mode == "axline":
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Pick second point")
            else:
                elem = AxLineElement(self._anchor_axes, self._points[0], (xd, yd))
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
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
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
                self._finish_tool()
        elif self.mode == "measure_d":
            if not self._points:
                self._anchor_axes = ax
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Pick study point")
            else:
                elem = DiagonalMeasurementElement(self._anchor_axes, self._points[0], (xd, yd))
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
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
                self._apply_last_style(elem)
                elem.apply()
                self._add_element(elem)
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
        self._apply_last_style(elem)
        elem.apply()
        self._add_element(elem)
        self._finish_tool()
        return True

    def _is_drawing_polyline(self) -> bool:
        return self.mode == "polyline" or (
            self.mode == "reposition" and self._reposition_kind == "redraw"
        )

    def on_double_click(self, pos_qt: QtCore.QPointF) -> bool:
        if self._is_drawing_polyline():
            return self._commit_polyline()
        return False

    def on_confirm(self) -> bool:
        if self._is_drawing_polyline():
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
            self._remember_style(element)
        if dlg.action == "delete":
            element.restore(backup)
            self.store.remove(element)
        elif dlg.action == "reposition" and dlg.reposition_mode:
            self.start_reposition(element, dlg.reposition_mode)
        if self._canvas is not None:
            self._canvas.update()

    def _remember_style(self, elem: MarkupElement):
        snap = elem.snapshot()
        self._last_style[_style_family(elem)] = {k: snap[k] for k in _STYLE_KEYS if k in snap}
        self._last_element = elem

    def _apply_last_style(self, elem: MarkupElement):
        saved = self._last_style.get(_style_family(elem))
        if not saved:
            return
        for k, v in saved.items():
            if hasattr(elem, k):
                setattr(elem, k, v)

    def _add_element(self, elem: MarkupElement):
        self._remember_style(elem)
        self.store.add(elem)

    def duplicate_element(self, elem: MarkupElement | None = None) -> MarkupElement | None:
        target = elem or self._hovered_element or self._last_element
        if target is None or target not in self.store.elements:
            return None
        clone = deserialize_element(target.axes, serialize_element(target))
        if clone is None:
            return None
        self._nudge_element_px(clone, 14.0, -14.0, record_undo=False)
        clone.apply()
        self._add_element(clone)
        return clone

    def _shift_point_px(self, ax, pt: tuple[float, float], dx_px: float, dy_px: float):
        ch = float(self._canvas.height())
        dpr = float(self._canvas.device_pixel_ratio)
        q = data_to_qt(ax, pt[0], pt[1], ch, dpr)
        if q is None:
            return pt
        d = qt_to_data(ax, q[0] + dx_px, q[1] + dy_px, ch, dpr)
        return d if d is not None else pt

    def _nudge_element_px(self, elem: MarkupElement, dx_px: float, dy_px: float, record_undo: bool = True) -> bool:
        ax = elem.axes
        if record_undo:
            backup = elem.snapshot()
        if isinstance(elem, HLineElement):
            elem.y = self._shift_point_px(ax, (ax.get_xlim()[0], elem.y), dx_px, dy_px)[1]
        elif isinstance(elem, VLineElement):
            elem.x = self._shift_point_px(ax, (elem.x, ax.get_ylim()[0]), dx_px, dy_px)[0]
        elif isinstance(elem, SpanElement):
            if elem.orientation == "horizontal":
                x0 = ax.get_xlim()[0]
                elem.v0 = self._shift_point_px(ax, (x0, elem.v0), dx_px, dy_px)[1]
                elem.v1 = self._shift_point_px(ax, (x0, elem.v1), dx_px, dy_px)[1]
            else:
                y0 = ax.get_ylim()[0]
                elem.v0 = self._shift_point_px(ax, (elem.v0, y0), dx_px, dy_px)[0]
                elem.v1 = self._shift_point_px(ax, (elem.v1, y0), dx_px, dy_px)[0]
        elif isinstance(elem, PointElement):
            elem.x, elem.y = self._shift_point_px(ax, (elem.x, elem.y), dx_px, dy_px)
        elif isinstance(elem, TextElement):
            elem.pos = self._shift_point_px(ax, elem.pos, dx_px, dy_px)
        elif isinstance(elem, CalloutElement):
            elem.anchor = self._shift_point_px(ax, elem.anchor, dx_px, dy_px)
            elem.text_pos = self._shift_point_px(ax, elem.text_pos, dx_px, dy_px)
        elif isinstance(elem, AxLineElement):
            elem.p1 = self._shift_point_px(ax, elem.p1, dx_px, dy_px)
            elem.p2 = self._shift_point_px(ax, elem.p2, dx_px, dy_px)
            if elem.slope_pos is not None:
                elem.slope_pos = self._shift_point_px(ax, elem.slope_pos, dx_px, dy_px)
        elif isinstance(elem, PolylineElement):
            elem.points = [self._shift_point_px(ax, p, dx_px, dy_px) for p in elem.points]
        elif isinstance(elem, (MeasurementElement, DiagonalMeasurementElement)):
            elem.ref = self._shift_point_px(ax, elem.ref, dx_px, dy_px)
            elem.study = self._shift_point_px(ax, elem.study, dx_px, dy_px)
            if isinstance(elem, MeasurementElement):
                if elem.orientation == "vertical":
                    elem.bar_pos = self._shift_point_px(ax, (elem.bar_pos, elem.ref[1]), dx_px, dy_px)[0]
                else:
                    elem.bar_pos = self._shift_point_px(ax, (elem.ref[0], elem.bar_pos), dx_px, dy_px)[1]
        elif isinstance(elem, ShapeElement):
            elem.p0 = self._shift_point_px(ax, elem.p0, dx_px, dy_px)
            elem.p1 = self._shift_point_px(ax, elem.p1, dx_px, dy_px)
            if elem.p2 is not None:
                elem.p2 = self._shift_point_px(ax, elem.p2, dx_px, dy_px)
        else:
            return False
        if record_undo:
            self.store.push_snapshot(elem, backup)
            elem.apply()
        return True

    def on_nudge_key(self, dx_px: float, dy_px: float) -> bool:
        if self.mode == "edit" and self._hovered_element is not None:
            return self._nudge_element_px(self._hovered_element, dx_px, dy_px)
        return False

    def copy_element_readout(self, elem: MarkupElement) -> str:
        text = ""
        if isinstance(elem, MeasurementElement):
            d = elem.delta()
            p = elem.pct_delta()
            p_str = f"{p:+.{elem.pct_decimals}f}%" if p is not None else "N/A"
            inv = f"\t{1.0 / d:.{elem.decimals}g}" if elem.orientation == "horizontal" and abs(d) > 1e-15 else ""
            text = f"{d:+.{elem.decimals}f}\t{p_str}\t{elem.ref_value():.{elem.decimals}f}\t{elem.study_value():.{elem.decimals}f}{inv}"
        elif isinstance(elem, DiagonalMeasurementElement):
            m = elem.metrics()
            text = f"{m['dx']:+.{elem.decimals}f}\t{m['dy']:+.{elem.decimals}f}\t{m['dist']:.{elem.decimals}f}\t{m['angle']:.2f}deg"
        elif isinstance(elem, PointElement):
            text = f"{elem.x:.{elem.decimals}f}\t{elem.y:.{elem.decimals}f}"
        elif isinstance(elem, CalloutElement):
            text = f"{elem.anchor[0]:.{elem.decimals}f}\t{elem.anchor[1]:.{elem.decimals}f}"
        if text:
            QtWidgets.QApplication.clipboard().setText(text)
        return text

    def mark_curve_extrema(self, line, mode: str):
        ax = line.axes
        x = np.asarray(line.get_xdata(), dtype=np.float64)
        y = np.asarray(line.get_ydata(), dtype=np.float64)
        valid = np.isfinite(x) & np.isfinite(y)
        if not np.any(valid):
            return
        xv, yv = x[valid], y[valid]
        i_max = int(np.argmax(yv))
        i_min = int(np.argmin(yv))
        if mode in ("max", "minmax"):
            pt = PointElement(ax, float(xv[i_max]), float(yv[i_max]), show_coords=True)
            self._apply_last_style(pt)
            pt.apply()
            self._add_element(pt)
        if mode in ("min", "minmax"):
            pt = PointElement(ax, float(xv[i_min]), float(yv[i_min]), show_coords=True)
            self._apply_last_style(pt)
            pt.apply()
            self._add_element(pt)
        if mode == "p2p":
            bar_x = max(float(xv[i_min]), float(xv[i_max]))
            m = MeasurementElement(ax, "vertical", (float(xv[i_min]), float(yv[i_min])), (float(xv[i_max]), float(yv[i_max])), bar_x)
            self._apply_last_style(m)
            m.apply()
            self._add_element(m)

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

        if self._is_drawing_polyline() and len(self._points) >= 2:
            act_fin = menu.addAction(_icon("check"), "Finish")
            act_fin.triggered.connect(self._commit_polyline)
            act_cancel = menu.addAction(_icon("close"), "Cancel")
            act_cancel.triggered.connect(self.cancel)
            menu.addSeparator()

        hit = self._hit_test(pos_qt)
        if hit is not None:
            act_edit = menu.addAction(_icon("edit"), "Edit\u2026")
            act_edit.triggered.connect(lambda _c=False, e=hit: self.open_editor(e))
            act_dup = menu.addAction(_icon("copy"), "Duplicate (Ctrl+D)")
            act_dup.triggered.connect(lambda _c=False, e=hit: self.duplicate_element(e))
            if isinstance(hit, (MeasurementElement, DiagonalMeasurementElement, PointElement, CalloutElement)):
                copy_lbl = "Copy Values" if isinstance(hit, (MeasurementElement, DiagonalMeasurementElement)) else "Copy Coord"
                act_cp = menu.addAction(_icon("copy"), copy_lbl)
                act_cp.triggered.connect(lambda _c=False, e=hit: self.copy_element_readout(e))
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
            ("hspan", "hspan", "Horizontal Band"),
            ("vspan", "vspan", "Vertical Band"),
            ("axline", "axline", "Infinite"),
            ("polyline", "polyline", "Polyline"),
            ("point", "point", "Point"),
        ):
            act = const_menu.addAction(_icon(icon_name), label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        shapes_menu = menu.addMenu(_icon("shapes"), "Shapes")
        for mode, icon_name, label in (
            ("shape_rect", "rect", "Rectangle"),
            ("shape_square", "square", "Square (Center)"),
            ("shape_square_corners", "square_corners", "Square (Corners)"),
            ("shape_oval", "oval", "Oval"),
            ("shape_foci_ellipse", "foci_ellipse", "Ellipse (Foci)"),
            ("shape_circle", "circle", "Circle"),
            ("shape_triangle", "triangle", "Triangle"),
        ):
            act = shapes_menu.addAction(_icon(icon_name), label)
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
            ("measure_d", "measure_d", "Diagonal (\u0394x, \u0394y, d, \u03b8)"),
        ):
            act = meas_menu.addAction(_icon(icon_name), label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        ax = _target_axes(self._canvas, pos_qt)
        if ax is not None:
            has_data_lines = any(
                ln.get_visible()
                and not getattr(ln, "_pc_markup", False)
                and not getattr(ln, "_pc_non_snappable", False)
                for ln in ax.get_lines()
            )
            if has_data_lines:
                ext_menu = menu.addMenu(_icon("point"), "Mark Extrema")
                for mode_key, label in (
                    ("max", "Max"),
                    ("min", "Min"),
                    ("minmax", "Min & Max"),
                    ("p2p", "Peak-to-Peak (\u0394y)"),
                ):
                    act_e = ext_menu.addAction(label)
                    act_e.triggered.connect(lambda _c=False, mk=mode_key: self.start_tool(f"extrema_{mk}"))

            axes_menu = menu.addMenu(_icon("subplots"), "Axes")
            major_on = any(
                gl.get_visible()
                for gl in (*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines())
            )
            act_grid = axes_menu.addAction("Grid")
            act_grid.setCheckable(True)
            act_grid.setChecked(major_on)
            def _toggle_grid(v, a=ax):
                if v:
                    a.minorticks_on()
                    a.grid(True, which="major", alpha=0.65, linewidth=0.55)
                    a.grid(True, which="minor", alpha=0.4, linestyle=":", linewidth=0.45)
                else:
                    a.grid(False, which="both")
                self._canvas.draw_idle()
            act_grid.toggled.connect(_toggle_grid)

            act_mgrid = axes_menu.addAction("Minor Grid")
            act_mgrid.setCheckable(True)
            minor_on = any(
                t.gridline.get_visible()
                for t in (*ax.xaxis.get_minor_ticks(), *ax.yaxis.get_minor_ticks())
            )
            act_mgrid.setChecked(minor_on)
            def _toggle_minor(v, a=ax):
                if v:
                    a.minorticks_on()
                    a.grid(True, which="minor", alpha=0.4, linestyle=":", linewidth=0.45)
                else:
                    a.grid(False, which="minor")
                self._canvas.draw_idle()
            act_mgrid.toggled.connect(_toggle_minor)

            axes_menu.addSeparator()
            act_lx = axes_menu.addAction("Log X")
            act_lx.setCheckable(True)
            act_lx.setChecked(ax.get_xscale() == "log")
            def _toggle_log(axis, v, a=ax):
                try:
                    (a.set_xscale if axis == "x" else a.set_yscale)("log" if v else "linear")
                    self._canvas.draw_idle()
                except ValueError:
                    pass
            act_lx.toggled.connect(lambda v: _toggle_log("x", v))
            act_ly = axes_menu.addAction("Log Y")
            act_ly.setCheckable(True)
            act_ly.setChecked(ax.get_yscale() == "log")
            act_ly.toggled.connect(lambda v: _toggle_log("y", v))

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
        paint_tool_preview(self, painter, figure, canvas_size, dpr)

    def release(self):
        self.cancel()
        self._sprite_cache.clear()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and self.paint_preview in overlay.extra_canvas_painters:
            overlay.extra_canvas_painters.remove(self.paint_preview)
        self.store.release()
        self._canvas = None
