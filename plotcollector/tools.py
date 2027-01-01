from __future__ import annotations

import math

from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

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
    qt_to_data,
)
from .label_cache import _MplLabelSpriteCache
from .preview import paint_tool_preview
from .spatial import axes_at_point
from .theme import THEMES, make_svg_icon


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
        self.store = MarkupStore(on_change=self._on_store_changed)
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

    def _on_store_changed(self):
        if (
            self._hovered_element is not None
            and self._hovered_element not in self.store.elements
        ):
            self._hovered_element = None
        self.modeChanged.emit()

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
        if dlg.action == "delete":
            element.restore(backup)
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
        paint_tool_preview(self, painter, figure, canvas_size, dpr)

    def release(self):
        self.cancel()
        self._sprite_cache.clear()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and self.paint_preview in overlay.extra_canvas_painters:
            overlay.extra_canvas_painters.remove(self.paint_preview)
        self.store.release()
        self._canvas = None
