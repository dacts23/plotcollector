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
    default_markup_color,
    format_measurement_text,
    qt_to_data,
    scale_midpoint,
)
from .spatial import ScaleTransform, axes_at_point, plot_is_dark, qt_pen_style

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
        default_col = default_markup_color(ax)

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0))

        kind = self.mode
        elem = self._reposition_target
        if kind == "reposition" and elem is not None:
            rk = self._reposition_kind
            gc = self._ghost_color(elem.color, elem.alpha)
            if isinstance(elem, HLineElement):
                painter.setPen(QtGui.QPen(gc, elem.linewidth, qt_pen_style(elem.linestyle)))
                painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
                if elem.show_label:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    lbl = elem.label_text.strip() or (
                        f"y = {cur_d[1]:.{elem.decimals}f}" if cur_d is not None else elem.formatted_label()
                    )
                    self._draw_ghost_box_text(
                        painter, st.ax_x1 - 6.0, ty - 2.0, lbl, 8.5, gc, is_dark, box_visible=False, ha="right", va="bottom"
                    )
            elif isinstance(elem, VLineElement):
                painter.setPen(QtGui.QPen(gc, elem.linewidth, qt_pen_style(elem.linestyle)))
                painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
                if elem.show_label:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    lbl = elem.label_text.strip() or (
                        f"x = {cur_d[0]:.{elem.decimals}f}" if cur_d is not None else elem.formatted_label()
                    )
                    self._draw_ghost_box_text(
                        painter, tx + 4.0, st.ax_y0 + 4.0, lbl, 8.5, gc, is_dark, box_visible=False, ha="left", va="top"
                    )
            elif isinstance(elem, PointElement):
                marker = elem.marker if elem.marker != "None" else "o"
                self._draw_ghost_marker(painter, tx, ty, marker, elem.markersize, gc)
                if elem.show_coords:
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    if cur_d is not None:
                        lbl = f"({cur_d[0]:.{elem.decimals}f}, {cur_d[1]:.{elem.decimals}f})"
                        self._draw_ghost_box_text(
                            painter, tx + 8.0, ty - 8.0, lbl, 8.5, gc, is_dark, box_visible=True, ha="left", va="bottom"
                        )
            elif isinstance(elem, TextElement):
                self._draw_ghost_box_text(
                    painter,
                    tx,
                    ty,
                    elem.text,
                    elem.fontsize,
                    gc,
                    is_dark,
                    box_visible=elem.box_visible,
                    box_outline=elem.box_outline,
                    ha="left",
                    va="bottom",
                )
            elif isinstance(elem, CalloutElement) and rk in ("move_label", "move_anchor"):
                if rk == "move_label":
                    ap = data_to_qt(ax, elem.anchor[0], elem.anchor[1], canvas_h, dpr)
                    tp = (tx, ty)
                    text = elem.formatted_text()
                else:
                    ap = (tx, ty)
                    tp = data_to_qt(ax, elem.text_pos[0], elem.text_pos[1], canvas_h, dpr)
                    cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
                    text = elem.formatted_text(anchor=cur_d) if cur_d is not None else elem.formatted_text()
                if ap is not None and tp is not None:
                    if elem.arrowstyle != "None":
                        self._draw_ghost_arrow(painter, ap, tp, gc, 1.4, elem.arrowstyle)
                    self._draw_ghost_box_text(
                        painter,
                        tp[0],
                        tp[1],
                        text,
                        elem.fontsize,
                        gc,
                        is_dark,
                        box_visible=elem.box_visible,
                        box_outline=elem.box_outline,
                        ha="left",
                        va="bottom",
                    )
            elif isinstance(elem, AxLineElement) and self._points:
                painter.setPen(QtGui.QPen(gc, elem.linewidth, qt_pen_style(elem.linestyle)))
                self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
                p1_qt = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if p1_qt is not None:
                    self._draw_ghost_marker(painter, p1_qt[0], p1_qt[1], "o", 5.0, gc)
            elif isinstance(elem, PolylineElement) and rk == "move_vertex":
                if self._reposition_vertex_idx is None:
                    # Highlight nearest vertex candidate before click 1
                    vi = elem.nearest_vertex_index(tx, ty, canvas_h, dpr)
                    if 0 <= vi < len(elem.points):
                        vq = data_to_qt(ax, elem.points[vi][0], elem.points[vi][1], canvas_h, dpr)
                        if vq is not None:
                            painter.setPen(QtGui.QPen(gc, 2.0))
                            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                            painter.drawEllipse(QtCore.QPointF(vq[0], vq[1]), max(6.0, elem.markersize + 3.0), max(6.0, elem.markersize + 3.0))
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
                        painter, pts_qt, gc, elem.linewidth, elem.linestyle, elem.marker, elem.markersize, elem.closed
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
                        elem.orientation,
                        ref_d,
                        study_d,
                        bar_d,
                        canvas_h,
                        dpr,
                        gc,
                        is_dark,
                        linewidth=elem.linewidth,
                        fontsize=elem.fontsize,
                        box_visible=elem.box_visible,
                        box_outline=elem.box_outline,
                        decimals=elem.decimals,
                        pct_decimals=elem.pct_decimals,
                        display_mode=elem.display_mode,
                        label_text=elem.label_text,
                    )
            elif isinstance(elem, PolylineElement) and rk == "redraw" and self._points:
                pts_qt = [data_to_qt(ax, x, y, canvas_h, dpr) for x, y in self._points]
                pts_qt = [p for p in pts_qt if p is not None]
                pts_qt.append((tx, ty))
                self._draw_ghost_polyline(
                    painter, pts_qt, gc, elem.linewidth, elem.linestyle, elem.marker, elem.markersize, elem.closed
                )
        else:
            gc = self._ghost_color(default_col, 1.0)
            if kind == "hline":
                painter.setPen(QtGui.QPen(gc, 1.5, QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
            elif kind == "vline":
                painter.setPen(QtGui.QPen(gc, 1.5, QtCore.Qt.PenStyle.DashLine))
                painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
            elif kind == "point":
                self._draw_ghost_marker(painter, tx, ty, "o", 7.0, gc)
            elif kind == "text":
                self._draw_ghost_box_text(
                    painter, tx, ty, "Note", 10.0, gc, is_dark, box_visible=True, ha="left", va="bottom"
                )
            elif kind == "axline" and self._points:
                painter.setPen(QtGui.QPen(gc, 1.5, QtCore.Qt.PenStyle.DashLine))
                self._draw_extended_line(painter, ax, self._points[0], (tx, ty), st, canvas_h, dpr)
                p1_qt = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if p1_qt is not None:
                    self._draw_ghost_marker(painter, p1_qt[0], p1_qt[1], "o", 5.0, gc)
            elif kind == "polyline" and self._points:
                pts_qt = [data_to_qt(ax, x, y, canvas_h, dpr) for x, y in self._points]
                pts_qt = [p for p in pts_qt if p is not None]
                pts_qt.append((tx, ty))
                self._draw_ghost_polyline(painter, pts_qt, gc, 1.8, "-", "o", 4.5, closed=False)
            elif kind == "callout" and self._points:
                ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                if ap is not None:
                    self._draw_ghost_arrow(painter, ap, (tx, ty), gc, 1.4, "->")
                    lbl = f"({self._points[0][0]:.3f}, {self._points[0][1]:.3f})"
                    self._draw_ghost_box_text(
                        painter, tx, ty, lbl, 9.5, gc, is_dark, box_visible=True, ha="left", va="bottom"
                    )
            elif kind in ("measure_v", "measure_h") and self._points:
                orientation = "vertical" if kind == "measure_v" else "horizontal"
                if len(self._points) == 1:
                    ap = data_to_qt(ax, self._points[0][0], self._points[0][1], canvas_h, dpr)
                    if ap is not None:
                        painter.setPen(QtGui.QPen(gc, 1.5, QtCore.Qt.PenStyle.DashLine))
                        painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
                        self._draw_ghost_marker(painter, ap[0], ap[1], "o", 4.5, gc)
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
                            gc,
                            is_dark,
                        )

        painter.restore()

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
    ):
        if marker == "None":
            return
        r = 2.0 if marker == "." else max(2.2, float(markersize) * 0.55)
        painter.save()
        painter.setPen(QtGui.QPen(color, 1.4))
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
    def _draw_ghost_box_text(
        painter: QtGui.QPainter,
        x: float,
        y: float,
        text: str,
        fontsize: float,
        color: QtGui.QColor,
        is_dark: bool,
        box_visible: bool = True,
        box_outline: bool = True,
        ha: str = "left",
        va: str = "bottom",
    ):
        painter.save()
        font = QtGui.QFont()
        font.setPointSizeF(max(6.0, float(fontsize)))
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        align = QtCore.Qt.AlignmentFlag.AlignCenter if ha == "center" else QtCore.Qt.AlignmentFlag.AlignLeft
        rect = fm.boundingRect(
            QtCore.QRect(0, 0, 320, 180),
            align,
            text,
        )
        pad_x = 6.0 if box_visible else 1.0
        pad_y = 3.5 if box_visible else 1.0
        w = float(rect.width()) + pad_x * 2.0
        h = float(rect.height()) + pad_y * 2.0

        if ha == "center":
            rx = x - w * 0.5
        elif ha == "right":
            rx = x - w
        else:
            rx = x
        if va == "center":
            ry = y - h * 0.5
        elif va == "top":
            ry = y
        else:
            ry = y - h

        box_rect = QtCore.QRectF(rx, ry, w, h)
        if box_visible:
            bg = QtGui.QColor(15, 23, 42, 220) if is_dark else QtGui.QColor(255, 255, 255, 228)
            painter.setBrush(bg)
            if box_outline:
                edge = QtGui.QColor("#475569") if is_dark else QtGui.QColor("#CBD5E1")
                edge.setAlphaF(color.alphaF())
                painter.setPen(QtGui.QPen(edge, 0.9))
            else:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawRoundedRect(box_rect, 4.0, 4.0)
        painter.setPen(color)
        text_rect = QtCore.QRectF(rx + pad_x, ry + pad_y, w - pad_x * 2.0, h - pad_y * 2.0)
        painter.drawText(text_rect, align | QtCore.Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()

    @staticmethod
    def _draw_ghost_arrow(
        painter: QtGui.QPainter,
        p_start: tuple[float, float],
        p_end: tuple[float, float],
        color: QtGui.QColor,
        linewidth: float,
        arrowstyle: str,
    ):
        painter.save()
        painter.setPen(QtGui.QPen(color, max(0.8, float(linewidth))))
        painter.drawLine(QtCore.QLineF(p_start[0], p_start[1], p_end[0], p_end[1]))
        dx = p_start[0] - p_end[0]
        dy = p_start[1] - p_end[1]
        length = math.hypot(dx, dy)
        if arrowstyle != "-" and length >= 8.0:
            ux, uy = dx / length, dy / length
            ah = 8.0 if arrowstyle in ("-|>", "fancy") else 6.5
            aw = 4.2 if arrowstyle in ("-|>", "fancy") else 3.5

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
    ):
        if not pts_qt:
            return
        draw_pts = [*pts_qt, pts_qt[0]] if closed and len(pts_qt) >= 3 else pts_qt
        if len(draw_pts) >= 2:
            painter.save()
            painter.setPen(QtGui.QPen(color, max(0.8, float(linewidth)), qt_pen_style(linestyle)))
            painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in draw_pts]))
            painter.restore()
        for px, py in pts_qt:
            cls._draw_ghost_marker(painter, px, py, marker, markersize, color)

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

    @classmethod
    def _draw_measurement_preview(
        cls,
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
        linewidth: float = 1.5,
        fontsize: float = 9.0,
        box_visible: bool = True,
        box_outline: bool = True,
        decimals: int = 3,
        pct_decimals: int = 2,
        display_mode: str = "both",
        label_text: str = "",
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
        painter.setPen(QtGui.QPen(w_color, max(0.8, linewidth * 0.65), QtCore.Qt.PenStyle.DotLine))
        painter.drawLine(QtCore.QLineF(w_ref[0], w_ref[1], b0[0], b0[1]))
        painter.drawLine(QtCore.QLineF(w_std[0], w_std[1], b1[0], b1[1]))

        # Anchor dots
        cls._draw_ghost_marker(painter, w_ref[0], w_ref[1], "o", 3.5, color)
        cls._draw_ghost_marker(painter, w_std[0], w_std[1], "o", 3.5, color)

        # Dimension bar & arrowheads
        cls._draw_ghost_arrow(painter, b0, b1, color, linewidth, "<->")

        # Live formatted readout pill / label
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
        if box_visible:
            cls._draw_ghost_box_text(
                painter,
                mid_qt[0],
                mid_qt[1],
                text,
                fontsize,
                color,
                is_dark,
                box_visible=True,
                box_outline=box_outline,
                ha="center",
                va="center",
            )
        else:
            ox = 6.0 if vertical else 0.0
            oy = 0.0 if vertical else -6.0
            ha = "left" if vertical else "center"
            va = "center" if vertical else "bottom"
            cls._draw_ghost_box_text(
                painter, mid_qt[0] + ox, mid_qt[1] + oy, text, fontsize, color, is_dark, box_visible=False, ha=ha, va=va
            )

    def release(self):
        self.cancel()
        overlay = getattr(self._canvas, "tool_overlay", None)
        if overlay is not None and self.paint_preview in overlay.extra_canvas_painters:
            overlay.extra_canvas_painters.remove(self.paint_preview)
        self.store.release()
        self._canvas = None
