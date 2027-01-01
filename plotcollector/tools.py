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
    data_to_qt,
    format_measurement_text,
    qt_to_data,
    scale_midpoint,
)
from .spatial import ScaleTransform, axes_at_point, plot_is_dark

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
        self.store = MarkupStore()
        self.mode: str | None = None
        self._points: list[tuple[float, float]] = []
        self._anchor_axes = None
        self._hovered_element: MarkupElement | None = None
        self._reposition_target: MarkupElement | None = None
        self._reposition_kind: str | None = None
        self._reposition_backup: dict | None = None
        self._reposition_vertex_idx: int | None = None
        self._in_cancel = False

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
        self._clear_state()
        self._reposition_target = element
        self._reposition_kind = reposition_kind
        self._reposition_backup = element.snapshot()
        self._anchor_axes = element.axes
        self.mode = "reposition"

        prompts = {
            "move": f"Click new position for {element.display_name}",
            "move_label": "Click new position for callout label",
            "move_anchor": "Click new anchor point for callout",
            "move_vertex": "Click near a vertex to pick it, then click its new location",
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
            return snap.axes, snap.x_data, snap.y_data

        canvas_h = float(self._canvas.height())
        dpr = float(self._canvas.device_pixel_ratio)
        if lock_axes is not None:
            ax = lock_axes
        else:
            axes_list = axes_at_point(
                self._canvas.figure, float(pos_qt.x()), float(pos_qt.y()), canvas_h, dpr
            )
            if not axes_list:
                return None
            ax = axes_list[-1]
        data = qt_to_data(ax, float(pos_qt.x()), float(pos_qt.y()), canvas_h, dpr)
        if data is None:
            return None
        return ax, data[0], data[1]

    def on_mouse_move(self, pos_qt: QtCore.QPointF):
        if self.mode != "edit" or self._canvas is None:
            return
        hit = self.store.hit_test(
            float(pos_qt.x()),
            float(pos_qt.y()),
            float(self._canvas.height()),
            float(self._canvas.device_pixel_ratio),
        )
        if hit is not self._hovered_element:
            self._hovered_element = hit
            self._canvas.update()

    def _handle_reposition_click(self, pos_qt: QtCore.QPointF) -> bool:
        elem = self._reposition_target
        kind = self._reposition_kind
        if elem is None:
            self._finish_tool()
            return True

        if kind == "move_vertex" and isinstance(elem, PolylineElement):
            if self._reposition_vertex_idx is None:
                self._reposition_vertex_idx = elem.nearest_vertex_index(
                    float(pos_qt.x()),
                    float(pos_qt.y()),
                    float(self._canvas.height()),
                    float(self._canvas.device_pixel_ratio),
                )
                self._set_instruction(
                    f"Vertex {self._reposition_vertex_idx + 1} selected \u00b7 Click new position"
                )
                return True
            resolved = self.resolve_point(pos_qt, lock_axes=elem.axes)
            if resolved is not None:
                _ax, xd, yd = resolved
                elem.points[self._reposition_vertex_idx] = (xd, yd)
                elem.apply()
            self._finish_tool()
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
            self._finish_tool()
            return True

        if kind == "move_anchor" and isinstance(elem, CalloutElement):
            elem.anchor = (xd, yd)
            elem.apply()
            self._finish_tool()
            return True

        if isinstance(elem, MeasurementElement):
            if kind == "move_bar":
                elem.bar_pos = xd if elem.orientation == "vertical" else yd
            elif kind == "move_ref":
                elem.ref = (xd, yd)
            elif kind == "move_study":
                elem.study = (xd, yd)
            elem.apply()
            self._finish_tool()
            return True

        if isinstance(elem, HLineElement):
            elem.y = yd
            elem.apply()
            self._finish_tool()
        elif isinstance(elem, VLineElement):
            elem.x = xd
            elem.apply()
            self._finish_tool()
        elif isinstance(elem, PointElement):
            elem.x, elem.y = xd, yd
            elem.apply()
            self._finish_tool()
        elif isinstance(elem, TextElement):
            elem.pos = (xd, yd)
            elem.apply()
            self._finish_tool()
        elif isinstance(elem, AxLineElement):
            if not self._points:
                self._points.append((xd, yd))
                self._set_instruction("Click 2/2: Pick second point for infinite line")
            else:
                elem.p1 = self._points[0]
                elem.p2 = (xd, yd)
                elem.apply()
                self._finish_tool()
        else:
            self._finish_tool()
        return True

    def on_left_click(self, pos_qt: QtCore.QPointF) -> bool:
        if self.mode in (None, "inspect"):
            return False

        if self.mode == "edit":
            hit = self.store.hit_test(
                float(pos_qt.x()),
                float(pos_qt.y()),
                float(self._canvas.height()),
                float(self._canvas.device_pixel_ratio),
            )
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
            self.store.add(elem)
            self._finish_tool()
            dlg = ElementEditorDialog(elem, parent=self._canvas)
            dlg.exec()
            if dlg.action == "cancel" or dlg.action == "delete":
                self.store.remove(elem)
            elif dlg.action == "reposition" and dlg.reposition_mode:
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
                self._set_instruction("Click 2/3: Pick study point")
            elif len(self._points) == 1:
                self._points.append((xd, yd))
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
            self._finish_tool()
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
        dlg = ElementEditorDialog(element, parent=self._canvas)
        dlg.exec()
        if dlg.action == "delete":
            self.store.remove(element)
        elif dlg.action == "reposition" and dlg.reposition_mode:
            self.start_reposition(element, dlg.reposition_mode)
        if self._canvas is not None:
            self._canvas.update()

    def build_context_menu(self, pos_qt: QtCore.QPointF, parent=None) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(parent)

        if self.mode == "polyline" and len(self._points) >= 2:
            act_fin = menu.addAction("Finish Polyline")
            act_fin.triggered.connect(self._commit_polyline)
            act_cancel = menu.addAction("Cancel Tool (Esc)")
            act_cancel.triggered.connect(self.cancel)
            menu.addSeparator()

        hit = (
            self.store.hit_test(
                float(pos_qt.x()),
                float(pos_qt.y()),
                float(self._canvas.height()),
                float(self._canvas.device_pixel_ratio),
            )
            if self._canvas is not None
            else None
        )
        if hit is not None:
            act_edit = menu.addAction(f"Edit {hit.display_name}\u2026")
            act_edit.triggered.connect(lambda _c=False, e=hit: self.open_editor(e))
            for mode_key, label in hit.reposition_modes():
                act_rep = menu.addAction(label)
                act_rep.triggered.connect(
                    lambda _c=False, e=hit, mk=mode_key: self.start_reposition(e, mk)
                )
            act_del = menu.addAction(f"Delete {hit.display_name}")
            act_del.triggered.connect(lambda _c=False, e=hit: self.store.remove(e))
            menu.addSeparator()

        const_menu = menu.addMenu("Construction")
        for mode, label in (
            ("hline", "Horizontal Line"),
            ("vline", "Vertical Line"),
            ("axline", "Infinite Line (2 pts)"),
            ("polyline", "Polyline"),
            ("point", "Point"),
        ):
            act = const_menu.addAction(label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        ann_menu = menu.addMenu("Annotation")
        for mode, label in (
            ("callout", "Callout (Anchor + Label)"),
            ("text", "Text Note"),
        ):
            act = ann_menu.addAction(label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        meas_menu = menu.addMenu("Measure")
        for mode, label in (
            ("measure_v", "Vertical Measurement (\u0394y)"),
            ("measure_h", "Horizontal Measurement (\u0394x)"),
        ):
            act = meas_menu.addAction(label)
            act.triggered.connect(lambda _c=False, m=mode: self.start_tool(m))

        menu.addSeparator()
        act_edit_mode = menu.addAction("Edit / Select Element")
        act_edit_mode.triggered.connect(lambda: self.start_tool("edit"))
        act_inspect = menu.addAction("Snap Inspect")
        act_inspect.setCheckable(True)
        act_inspect.setChecked(self.mode == "inspect")
        act_inspect.triggered.connect(
            lambda: self.cancel() if self.mode == "inspect" else self.start_tool("inspect")
        )

        if self.store.elements:
            menu.addSeparator()
            act_clear = menu.addAction("Clear All Markup")
            act_clear.triggered.connect(self.store.clear)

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

        pos = overlay.cursor_pos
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
        preview_color = QtGui.QColor("#F59E0B") if is_dark else QtGui.QColor("#E11D48")
        pen = QtGui.QPen(preview_color, 1.6, QtCore.Qt.PenStyle.DashLine)

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0))
        painter.setPen(pen)

        kind = self.mode
        elem = self._reposition_target
        if kind == "reposition" and elem is not None:
            rk = self._reposition_kind
            if isinstance(elem, HLineElement):
                painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
            elif isinstance(elem, VLineElement):
                painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
            elif isinstance(elem, PointElement):
                painter.setBrush(preview_color)
                painter.drawEllipse(QtCore.QPointF(tx, ty), 4.5, 4.5)
            elif isinstance(elem, TextElement):
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.drawRect(QtCore.QRectF(tx - 4.0, ty - 20.0, 48.0, 24.0))
            elif isinstance(elem, CalloutElement) and rk == "move_label":
                ap = data_to_qt(ax, elem.anchor[0], elem.anchor[1], canvas_h, dpr)
                if ap is not None:
                    painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
            elif isinstance(elem, CalloutElement) and rk == "move_anchor":
                tp = data_to_qt(ax, elem.text_pos[0], elem.text_pos[1], canvas_h, dpr)
                if tp is not None:
                    painter.drawLine(QtCore.QLineF(tx, ty, tp[0], tp[1]))
            elif isinstance(elem, AxLineElement) and self._points:
                self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
            elif isinstance(elem, PolylineElement) and rk == "move_vertex" and self._reposition_vertex_idx is not None:
                vi = self._reposition_vertex_idx
                n_pts = len(elem.points)
                neighbors = []
                if vi > 0:
                    neighbors.append(vi - 1)
                elif elem.closed and n_pts >= 2:
                    neighbors.append(n_pts - 1)
                if vi < n_pts - 1:
                    neighbors.append(vi + 1)
                elif elem.closed and n_pts >= 2:
                    neighbors.append(0)
                for ni in neighbors:
                    np_qt = data_to_qt(ax, elem.points[ni][0], elem.points[ni][1], canvas_h, dpr)
                    if np_qt is not None:
                        painter.drawLine(QtCore.QLineF(np_qt[0], np_qt[1], tx, ty))
                painter.setBrush(preview_color)
                painter.drawEllipse(QtCore.QPointF(tx, ty), 4.5, 4.5)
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
                        elem.orientation,
                        ref_d,
                        study_d,
                        bar_d,
                        canvas_h,
                        dpr,
                        preview_color,
                        is_dark,
                        decimals=elem.decimals,
                        pct_decimals=elem.pct_decimals,
                        display_mode=elem.display_mode,
                        label_text=elem.label_text,
                    )
            elif isinstance(elem, PolylineElement) and rk == "redraw" and self._points:
                self._draw_polyline_preview(painter, ax, self._points, (tx, ty), canvas_h, dpr, preview_color)
        elif kind == "hline":
            painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
        elif kind == "vline":
            painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
        elif kind == "point":
            painter.setBrush(preview_color)
            painter.drawEllipse(QtCore.QPointF(tx, ty), 4.5, 4.5)
        elif kind == "text":
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(QtCore.QRectF(tx - 4.0, ty - 20.0, 48.0, 24.0))
        elif kind == "axline" and self._points:
            self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
        elif kind == "polyline" and self._points:
            self._draw_polyline_preview(painter, ax, self._points, (tx, ty), canvas_h, dpr, preview_color)
        elif kind == "callout" and self._points:
            ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
            if ap is not None:
                painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
                painter.setBrush(preview_color)
                painter.drawEllipse(QtCore.QPointF(ap[0], ap[1]), 3.5, 3.5)
        elif kind in ("measure_v", "measure_h") and self._points:
            orientation = "vertical" if kind == "measure_v" else "horizontal"
            if len(self._points) == 1:
                ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if ap is not None:
                    painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
                    painter.setBrush(preview_color)
                    painter.drawEllipse(QtCore.QPointF(ap[0], ap[1]), 3.5, 3.5)
            else:
                cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                if cur_d is not None:
                    bar_d = cur_d[0] if orientation == "vertical" else cur_d[1]
                    self._draw_measurement_preview(
                        painter,
                        ax,
                        orientation,
                        self._points[0],
                        self._points[1],
                        bar_d,
                        canvas_h,
                        dpr,
                        preview_color,
                        is_dark,
                    )

        painter.restore()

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

    @staticmethod
    def _draw_polyline_preview(painter, ax, points_data, cur_qt, canvas_h, dpr, color):
        pts = [
            data_to_qt(ax, x, y, canvas_h, dpr)
            for x, y in points_data
        ]
        pts = [p for p in pts if p is not None]
        if not pts:
            return
        qpts = [QtCore.QPointF(p[0], p[1]) for p in pts]
        qpts.append(QtCore.QPointF(cur_qt[0], cur_qt[1]))
        painter.drawPolyline(QtGui.QPolygonF(qpts))
        painter.setBrush(color)
        for p in pts:
            painter.drawEllipse(QtCore.QPointF(p[0], p[1]), 3.0, 3.0)

    @staticmethod
    def _draw_measurement_preview(
        painter,
        ax,
        orientation: str,
        ref_d,
        study_d,
        bar_pos_d: float,
        canvas_h: float,
        dpr: float,
        color: QtGui.QColor,
        is_dark: bool,
        decimals: int = 3,
        pct_decimals: int = 2,
        display_mode: str = "both",
        label_text: str = "",
    ):
        xr, yr = ref_d
        xs, ys = study_d
        if orientation == "vertical":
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

        # Witness lines (dotted)
        painter.setPen(QtGui.QPen(color, 1.0, QtCore.Qt.PenStyle.DotLine))
        painter.drawLine(QtCore.QLineF(w_ref[0], w_ref[1], b0[0], b0[1]))
        painter.drawLine(QtCore.QLineF(w_std[0], w_std[1], b1[0], b1[1]))

        # Anchor dots
        painter.setBrush(color)
        painter.drawEllipse(QtCore.QPointF(w_ref[0], w_ref[1]), 3.0, 3.0)
        painter.drawEllipse(QtCore.QPointF(w_std[0], w_std[1]), 3.0, 3.0)

        # Dimension bar & arrowheads
        painter.setPen(QtGui.QPen(color, 1.6, QtCore.Qt.PenStyle.DashLine))
        painter.drawLine(QtCore.QLineF(b0[0], b0[1], b1[0], b1[1]))
        dx = b1[0] - b0[0]
        dy = b1[1] - b0[1]
        length = (dx * dx + dy * dy) ** 0.5
        if length >= 12.0:
            ux, uy = dx / length, dy / length
            ah, aw = 6.0, 3.5
            painter.setPen(QtGui.QPen(color, 1.4))
            for tip, sign in ((b0, 1.0), (b1, -1.0)):
                bx = tip[0] + sign * ux * ah
                by = tip[1] + sign * uy * ah
                painter.drawLine(QtCore.QLineF(tip[0], tip[1], bx - uy * aw, by + ux * aw))
                painter.drawLine(QtCore.QLineF(tip[0], tip[1], bx + uy * aw, by - ux * aw))

        # Live two-line readout pill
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
        font = QtGui.QFont()
        font.setPointSize(8)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        rect = fm.boundingRect(
            QtCore.QRect(0, 0, 220, 80),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            text,
        )
        pill = QtCore.QRectF(
            mid_qt[0] - rect.width() / 2.0 - 7.0,
            mid_qt[1] - rect.height() / 2.0 - 4.0,
            rect.width() + 14.0,
            rect.height() + 8.0,
        )
        bg = QtGui.QColor(15, 23, 42, 225) if is_dark else QtGui.QColor(255, 255, 255, 235)
        painter.setBrush(bg)
        painter.setPen(QtGui.QPen(color, 1.0))
        painter.drawRoundedRect(pill, 4.0, 4.0)
        painter.drawText(pill, QtCore.Qt.AlignmentFlag.AlignCenter, text)

    def release(self):
        self.cancel()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and self.paint_preview in overlay.extra_canvas_painters:
            overlay.extra_canvas_painters.remove(self.paint_preview)
        self.store.release()
        self._canvas = None
