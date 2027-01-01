import io
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

from .magnifier import MagnifierOverlay, is_left_ctrl_event
from .overlay import ToolOverlay
from .theme import (
    THEMES,
    build_palette,
    build_stylesheet,
    make_svg_icon,
    make_svg_pixmap,
    text_width,
)

from .tools import ToolController


_QShortcut = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
_STYLE_STATE = getattr(QtWidgets.QStyle, "StateFlag", QtWidgets.QStyle)
_FONT_WEIGHT = getattr(QtGui.QFont, "Weight", QtGui.QFont)


def _uses_owner(value, owners):
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        if any(item is owner for owner in owners):
            return True
        if id(item) in seen:
            continue
        seen.add(id(item))
        bound = getattr(item, "__self__", None)
        if bound is not None:
            pending.append(bound)
        for cell in getattr(item, "__closure__", None) or ():
            try:
                pending.append(cell.cell_contents)
            except ValueError:
                pass
    return False


def _disconnect_owned(registry, owners):
    for callbacks in list(registry.callbacks.values()):
        for callback_id, callback in list(callbacks.items()):
            func = callback()
            if func is not None and _uses_owner(func, owners):
                registry.disconnect(callback_id)


def _take_figures():
    figures = []
    windows = []
    for number in plt.get_fignums():
        figure = plt.figure(number)
        manager = getattr(figure.canvas, "manager", None)
        if manager is not None:
            owners = tuple(
                obj
                for obj in (manager, getattr(manager, "toolbar", None))
                if obj is not None
            )
            _disconnect_owned(figure._canvas_callbacks, owners)
            _disconnect_owned(figure._axobservers, owners)
        window = getattr(manager, "window", None)
        figures.append(figure)
        plt.close(figure)
        if isinstance(window, QtCore.QObject):
            window.deleteLater()
            windows.append(window)
    for window in windows:
        QtCore.QCoreApplication.sendPostedEvents(
            window, QtCore.QEvent.Type.DeferredDelete
        )
    return figures


_SEGMENT_ITEMS = (
    ("Auto", "Auto"),
    ("Desc", "Description"),
    ("Y vs X", "Y vs X"),
    ("Title", "Title"),
)
_GROUP_NAME_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 1
_ROLE_IS_GROUP = int(QtCore.Qt.ItemDataRole.UserRole) + 10
_ROLE_COUNT = int(QtCore.Qt.ItemDataRole.UserRole) + 11
_NAMING_HELP = {
    "Auto": "Use description, then Y vs X, then title, then Figure N when available.",
    "Description": "Use the figure description (fig.d); fall back to Auto if missing.",
    "Y vs X": "Use ylabel vs xlabel; fall back to Auto if either label is missing.",
    "Title": "Use the figure or axes title; fall back to Auto if missing.",
}
_SIDEBAR_MIN_WIDTH = 250
_SIDEBAR_MAX_WIDTH = 420
_SIDEBAR_DEFAULT_WIDTH = 300
_PLOT_MIN_WIDTH = 460
# Horizontal stage margins (12*2) + plot card margins (10*2) + 2px card border.
_STAGE_CHROME_W = 46
_STAGE_MIN_WIDTH = _PLOT_MIN_WIDTH + _STAGE_CHROME_W
_TOOLBAR_ACTION_KEYS = (
    "home",
    "back",
    "forward",
    "pan",
    "zoom",
    "configure_subplots",
    "edit_parameters",
    "save_figure",
)
_SNAP_COORD_TAGS = {
    "intersection": "[INT]",
    "scatter": "[SCATTER]",
    "line_vertex": "[VERTEX]",
    "line": "[LINE]",
}
_RESIZE_DEBOUNCE_MS = 50
_PREFETCH_DELAY_MS = 120


def _text(value):
    return "" if value is None else str(value).strip()


def _local_point(event):
    position = getattr(event, "position", None)
    return position().toPoint() if position is not None else event.pos()


def _local_point_f(event):
    position = getattr(event, "position", None)
    return QtCore.QPointF(position() if position is not None else event.pos())


def _global_x(event):
    position = getattr(event, "globalPosition", None)
    return position().x() if position is not None else event.globalPos().x()


def _figure_title(figure):
    title = _text(figure.get_suptitle())
    if title:
        return title
    return next(
        (_text(axes.get_title()) for axes in figure.axes if _text(axes.get_title())),
        "",
    )


def _axis_label(figure):
    if not figure.axes:
        return ""
    axes = figure.axes[0]
    xlabel = _text(axes.get_xlabel())
    ylabel = _text(axes.get_ylabel())
    return f"{ylabel} vs {xlabel}" if xlabel and ylabel else ""


def _description(figure):
    return _text(getattr(figure, "d", None))


def _auto_label(figure):
    return (
        _description(figure)
        or _axis_label(figure)
        or _figure_title(figure)
        or f"Figure {figure.number}"
    )


def _figure_label(figure, mode):
    if mode == "Description":
        return _description(figure) or _auto_label(figure)
    if mode == "Y vs X":
        return _axis_label(figure) or _auto_label(figure)
    if mode == "Title":
        return _figure_title(figure) or _auto_label(figure)
    return _auto_label(figure)


class _FigureCanvas(FigureCanvasQTAgg):
    def __init__(self, figure):
        super().__init__(figure)
        self._committed_key = None
        self._resize_snapshot = None
        self._resize_held = False
        self._resize_timer = QtCore.QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._commit_resize)
        self.setMouseTracking(True)
        self._cursor_blanked = False
        self._saved_base_cursor = None
        self._toolbar = None
        self.magnifier = MagnifierOverlay(
            self, on_state_change=self._on_magnifier_state, parent=self
        )
        self.tool_overlay = ToolOverlay(self, parent=self)
        self.tool_controller = ToolController(self, parent=self)
        self.tool_overlay.stateChanged.connect(self._on_overlay_state_changed)
        self.tool_overlay.snapChanged.connect(self._sync_cursor)

    def _capture_snapshot(self):
        if self._resize_snapshot is not None or not hasattr(self, "renderer"):
            return
        buf = self.buffer_rgba()
        h, w = buf.shape[:2]
        img = QtGui.QImage(
            memoryview(buf),
            w,
            h,
            buf.strides[0],
            QtGui.QImage.Format.Format_RGBA8888,
        ).copy()
        img.setDevicePixelRatio(self.device_pixel_ratio)
        self._resize_snapshot = img

    def _size_key(self, size):
        window = self.window()
        if (
            size.width() <= 0
            or size.height() <= 0
            or (window is not None and window.isMinimized())
        ):
            return None
        return (size.width(), size.height(), self.device_pixel_ratio)

    def resizeEvent(self, event):
        if self.figure is None:
            return
        key = self._size_key(event.size())
        if key is None:
            QtWidgets.QWidget.resizeEvent(self, event)
            return
        if self._committed_key == key:
            self._resize_timer.stop()
            self._resize_snapshot = None
            QtWidgets.QWidget.resizeEvent(self, event)
            self.update()
            return
        if not hasattr(self, "renderer") or not self.isVisible():
            self._resize_timer.stop()
            self._resize_snapshot = None
            self._committed_key = key
            super().resizeEvent(event)
            return
        self._capture_snapshot()
        self._draw_pending = False
        QtWidgets.QWidget.resizeEvent(self, event)
        if not self._resize_held:
            self._resize_timer.start(_RESIZE_DEBOUNCE_MS)
        self.update()

    def set_resize_held(self, held):
        self._resize_held = held
        if held:
            self._resize_timer.stop()
        elif self._resize_snapshot is not None:
            self._commit_resize()

    def _commit_resize(self):
        self._resize_timer.stop()
        self._resize_snapshot = None
        if self.figure is None or not self.isVisible():
            return
        size = self.size()
        key = self._size_key(size)
        if key is None:
            return
        if self._committed_key == key:
            self.update()
            return
        self._committed_key = key
        super().resizeEvent(QtGui.QResizeEvent(size, size))
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self.figure is None:
            return
        key = self._size_key(self.size())
        if key is not None and key != self._committed_key:
            self._commit_resize()

    def prefetch(self, size):
        if self.figure is None or self.isVisible():
            return
        key = self._size_key(size)
        if key is None or key == self._committed_key:
            return
        self.setGeometry(0, 0, size.width(), size.height())
        self._committed_key = key
        super().resizeEvent(QtGui.QResizeEvent(size, size))

    def flush_resize(self):
        if self._resize_timer.isActive() or self._resize_snapshot is not None:
            self._commit_resize()

    def stop_pending_work(self):
        self._resize_timer.stop()
        self._resize_snapshot = None
        self._resize_held = False
        self._draw_pending = False

    def _on_overlay_state_changed(self):
        if not self.tool_overlay.active:
            self.tool_controller.on_overlay_deactivated()
        self._sync_cursor()

    def _on_magnifier_state(self):
        if self.tool_overlay.active:
            if (
                self.tool_overlay.cursor_pos is None
                and self.magnifier.center is not None
            ):
                self.tool_overlay.cursor_pos = QtCore.QPointF(self.magnifier.center)
            self.tool_overlay.refresh_snap()
            self.tool_overlay.snapChanged.emit()
            self.update()
        self._sync_cursor()

    def _sync_cursor(self):
        want_blank = self.magnifier.active or (
            self.tool_overlay.active
            and self.tool_overlay.show_crosshair
            and self.tool_overlay.in_axes
        )
        if want_blank and not self._cursor_blanked:
            if self.testAttribute(QtCore.Qt.WidgetAttribute.WA_SetCursor):
                self._saved_base_cursor = QtGui.QCursor(self.cursor())
            else:
                self._saved_base_cursor = None
            self.setCursor(QtCore.Qt.CursorShape.BlankCursor)
            self._cursor_blanked = True
        elif not want_blank and self._cursor_blanked:
            if self._saved_base_cursor is not None:
                self.setCursor(self._saved_base_cursor)
            else:
                self.unsetCursor()
            self._saved_base_cursor = None
            self._cursor_blanked = False

    def mouseMoveEvent(self, event):
        pos = _local_point_f(event)
        self.tool_overlay.update_cursor(pos)
        if self.tool_controller.mode is not None:
            self.tool_controller.on_mouse_move(pos)
        if self.magnifier.active:
            self.magnifier.update_position(pos)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.tool_controller.on_left_click(_local_point_f(event)):
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            if self.tool_controller.on_double_click(_local_point_f(event)):
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event):
        if self._toolbar is not None and getattr(self._toolbar, "mode", ""):
            event.ignore()
            return
        self.magnifier.deactivate()
        pos = QtCore.QPointF(event.pos())
        menu = self.tool_controller.build_context_menu(pos, parent=self)
        try:
            menu.exec(event.globalPos())
        finally:
            menu.deleteLater()
        event.accept()

    def wheelEvent(self, event):
        if self.magnifier.active:
            delta = event.angleDelta().y()
            if delta != 0:
                self.magnifier.step_zoom(1 if delta > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def leaveEvent(self, event):
        self.magnifier.deactivate()
        self.tool_overlay.update_cursor(None)
        super().leaveEvent(event)

    def hideEvent(self, event):
        self.magnifier.deactivate()
        self.tool_overlay.update_cursor(None)
        super().hideEvent(event)

    def paintEvent(self, event):
        if self._resize_snapshot is not None:
            painter = QtGui.QPainter(self)
            try:
                painter.eraseRect(event.rect())
                painter.drawImage(self.rect(), self._resize_snapshot)
            finally:
                painter.end()
        else:
            self._draw_idle()
            if self.figure is not None and hasattr(self, "renderer"):
                buf = self.buffer_rgba()
                image = QtGui.QImage(
                    memoryview(buf),
                    buf.shape[1],
                    buf.shape[0],
                    buf.strides[0],
                    QtGui.QImage.Format.Format_RGBA8888,
                )
                image.setDevicePixelRatio(self.device_pixel_ratio)
                painter = QtGui.QPainter(self)
                try:
                    painter.eraseRect(event.rect())
                    dpr = self.device_pixel_ratio
                    dirty = event.rect().intersected(self.rect())
                    if not dirty.isEmpty():
                        src = QtCore.QRectF(
                            dirty.x() * dpr,
                            dirty.y() * dpr,
                            dirty.width() * dpr,
                            dirty.height() * dpr,
                        )
                        painter.drawImage(QtCore.QRectF(dirty), image, src)
                    self._draw_rect_callback(painter)
                    if self.tool_overlay.active:
                        self.tool_overlay.paint(
                            painter,
                            self.figure,
                            self.size(),
                            self.device_pixel_ratio,
                        )
                    if self.magnifier.active:
                        self.magnifier.paint(
                            painter,
                            image,
                            self.figure,
                            self.size(),
                            self.device_pixel_ratio,
                        )
                finally:
                    painter.end()


class _FigurePage(QtWidgets.QWidget):
    def __init__(
        self,
        figure,
        on_motion=None,
        on_toolbar_state=None,
        on_snap_changed=None,
        parent=None,
    ):
        super().__init__(parent)
        self._on_motion = on_motion
        self._on_toolbar_state = on_toolbar_state
        self._on_snap_changed = on_snap_changed
        self._action_connections = []
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = _FigureCanvas(figure)
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.setAccessibleName("Plot canvas")
        self.canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.hide()
        self.canvas._toolbar = self.toolbar
        layout.addWidget(self.canvas, 1)

        self.canvas.mpl_connect("motion_notify_event", self._handle_motion)
        self.canvas.mpl_connect("draw_event", self._handle_draw)
        self.canvas.tool_overlay.stateChanged.connect(self._handle_toolbar_state)
        self.canvas.tool_overlay.snapChanged.connect(self._handle_snap_changed)
        self.canvas.tool_controller.modeChanged.connect(self._handle_toolbar_state)
        actions = getattr(self.toolbar, "_actions", {})
        for key in ("back", "forward", "pan", "zoom"):
            action = actions.get(key)
            if action is not None:
                action.changed.connect(self._handle_toolbar_state)
                self._action_connections.append(action)

    def _handle_motion(self, event):
        if self._on_motion is not None:
            self._on_motion(self, event)

    def _handle_draw(self, _event):
        self.canvas.magnifier.on_figure_draw()
        if self.canvas.tool_overlay.active:
            self.canvas.tool_overlay.refresh_snap()

    def _handle_toolbar_state(self):
        if self._on_toolbar_state is not None:
            self._on_toolbar_state(self)

    def _handle_snap_changed(self):
        if self._on_snap_changed is not None:
            self._on_snap_changed(self)

    def release(self):
        try:
            self.canvas.tool_controller.modeChanged.disconnect(self._handle_toolbar_state)
        except (RuntimeError, TypeError):
            pass
        try:
            self.canvas.tool_overlay.stateChanged.disconnect(self._handle_toolbar_state)
        except (RuntimeError, TypeError):
            pass
        try:
            self.canvas.tool_overlay.snapChanged.disconnect(self._handle_snap_changed)
        except (RuntimeError, TypeError):
            pass
        for action in self._action_connections:
            try:
                action.changed.disconnect(self._handle_toolbar_state)
            except (RuntimeError, TypeError):
                pass
        self._action_connections.clear()
        self._on_motion = None
        self._on_toolbar_state = None
        self._on_snap_changed = None
        # Drop canvas callbacks so queued events cannot reach widgets being deleted.
        for callbacks in list(self.canvas.callbacks.callbacks.values()):
            for callback_id in list(callbacks):
                self.canvas.mpl_disconnect(callback_id)
        self.canvas.stop_pending_work()
        self.canvas.tool_controller.release()
        self.canvas.tool_overlay.release()
        self.canvas.magnifier.release()
        self.canvas._toolbar = None
        figure = self.canvas.figure
        if figure is not None:
            FigureCanvasAgg(figure)
        self.canvas.figure = None
        self.deleteLater()


class _PageStack(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current = None
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

    def set_current(self, page):
        if self._current is not None and self._current is not page:
            self._current.hide()
        self._current = page
        if page is not None:
            page.setGeometry(self.rect())
            page.show()
            page.raise_()

    def resizeEvent(self, event):
        if self._current is not None:
            self._current.setGeometry(self.rect())
        super().resizeEvent(event)


class _PlotTree(QtWidgets.QTreeWidget):
    def drawBranches(self, painter, rect, index):
        # _PlotTreeDelegate paints group chevrons directly; skip native branch chrome.
        return

    def _ordered_items(self):
        items = []
        for index in range(self.topLevelItemCount()):
            item = self.topLevelItem(index)
            if item.isHidden():
                continue
            items.append(item)
            if item.data(0, _ROLE_IS_GROUP):
                for child_index in range(item.childCount()):
                    child = item.child(child_index)
                    if not child.isHidden():
                        items.append(child)
        return items

    def ordered_plot_items(self):
        return [
            item
            for item in self._ordered_items()
            if item.data(0, QtCore.Qt.ItemDataRole.UserRole) is not None
        ]

    def _select_adjacent_plot(self, step):
        current = self.currentItem()
        items = self._ordered_items()
        if current not in items:
            plots = [
                item
                for item in items
                if item.data(0, QtCore.Qt.ItemDataRole.UserRole) is not None
            ]
            if not plots:
                return False
            item = plots[0] if step > 0 else plots[-1]
        else:
            index = items.index(current) + step
            item = None
            while 0 <= index < len(items):
                candidate = items[index]
                if candidate.data(0, QtCore.Qt.ItemDataRole.UserRole) is not None:
                    item = candidate
                    break
                index += step
            if item is None:
                return False
        parent = item.parent()
        if parent is not None and not parent.isExpanded():
            parent.setExpanded(True)
        self.setCurrentItem(item)
        self.scrollToItem(item)
        return True

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down):
            self._select_adjacent_plot(
                -1 if event.key() == QtCore.Qt.Key.Key_Up else 1
            )
            event.accept()
            return
        item = self.currentItem()
        if (
            event.key() == QtCore.Qt.Key.Key_Space
            and item is not None
            and item.data(0, QtCore.Qt.ItemDataRole.UserRole) is None
        ):
            item.setExpanded(not item.isExpanded())
            event.accept()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if (
            event.type() == QtCore.QEvent.Type.MouseButtonPress
            and event.button() == QtCore.Qt.MouseButton.LeftButton
        ):
            item = self.itemAt(_local_point(event))
            if item is not None and item.data(0, QtCore.Qt.ItemDataRole.UserRole) is None:
                item.setExpanded(not item.isExpanded())
                event.accept()
                return
        super().mousePressEvent(event)


class _PlotTreeDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.theme_name = "light"

    def paint(self, painter, option, index):
        t = THEMES[self.theme_name]
        is_group = bool(index.data(_ROLE_IS_GROUP))
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        rect = option.rect.adjusted(2, 2, -6, -2)
        is_selected = bool(option.state & _STYLE_STATE.State_Selected)
        is_hovered = bool(option.state & _STYLE_STATE.State_MouseOver)

        if is_selected and not is_group:
            painter.setPen(QtGui.QPen(QtGui.QColor(t["plot_selected_border"]), 1))
            painter.setBrush(QtGui.QColor(t["plot_selected_bg"]))
            painter.drawRoundedRect(rect, 7, 7)
        elif is_hovered:
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(t["plot_hover_bg"]))
            painter.drawRoundedRect(rect, 7, 7)

        text = str(index.data(QtCore.Qt.ItemDataRole.DisplayRole) or "")

        if is_group:
            tree = self.parent()
            expanded = (
                tree.isExpanded(index)
                if isinstance(tree, QtWidgets.QTreeView)
                else False
            )
            cx = rect.left() + 10
            cy = rect.center().y()
            if expanded:
                arrow = QtGui.QPolygonF(
                    [
                        QtCore.QPointF(cx - 3.5, cy - 2.0),
                        QtCore.QPointF(cx + 3.5, cy - 2.0),
                        QtCore.QPointF(cx, cy + 2.5),
                    ]
                )
            else:
                arrow = QtGui.QPolygonF(
                    [
                        QtCore.QPointF(cx - 2.0, cy - 3.5),
                        QtCore.QPointF(cx + 2.5, cy),
                        QtCore.QPointF(cx - 2.0, cy + 3.5),
                    ]
                )
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor(t["text_muted"]))
            painter.drawPolygon(arrow)

            count = index.data(_ROLE_COUNT)
            badge_font = None
            badge_rect = None
            right_pad = 8
            if count is not None:
                badge_font = QtGui.QFont(option.font)
                badge_font.setPointSize(max(7, option.font.pointSize() - 1))
                badge_font.setWeight(_FONT_WEIGHT.Medium)
                fm = QtGui.QFontMetrics(badge_font)
                count_text = str(count)
                badge_w = max(22, int(text_width(fm, count_text)) + 12)
                badge_rect = QtCore.QRect(
                    rect.right() - badge_w - 4, rect.center().y() - 9, badge_w, 18
                )
                right_pad = badge_w + 12

            font = QtGui.QFont(option.font)
            font.setWeight(_FONT_WEIGHT.DemiBold)
            painter.setFont(font)
            painter.setPen(QtGui.QColor(t["text_primary"]))

            text_rect = rect.adjusted(22, 0, -right_pad, 0)
            elided = painter.fontMetrics().elidedText(
                text, QtCore.Qt.TextElideMode.ElideRight, text_rect.width()
            )
            painter.drawText(
                text_rect,
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                elided,
            )

            if badge_rect is not None:
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.setBrush(QtGui.QColor(t["badge_bg"]))
                painter.drawRoundedRect(badge_rect, 9, 9)
                painter.setFont(badge_font)
                painter.setPen(QtGui.QColor(t["badge_text"]))
                painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, str(count))
        else:
            font = QtGui.QFont(option.font)
            font.setWeight(
                _FONT_WEIGHT.DemiBold
                if is_selected
                else _FONT_WEIGHT.Medium
                if is_hovered
                else _FONT_WEIGHT.Normal
            )
            painter.setFont(font)
            painter.setPen(
                QtGui.QColor(
                    t["text_primary"]
                    if is_selected or is_hovered
                    else t["text_secondary"]
                )
            )
            text_rect = rect.adjusted(10, 0, -8, 0)
            elided = painter.fontMetrics().elidedText(
                text, QtCore.Qt.TextElideMode.ElideRight, text_rect.width()
            )
            painter.drawText(
                text_rect,
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                elided,
            )

        painter.restore()

    def sizeHint(self, option, index):
        base = super().sizeHint(option, index)
        return QtCore.QSize(base.width(), 32)


class _SegmentedControl(QtWidgets.QFrame):
    selectionChanged = QtCore.Signal(str)

    def __init__(self, items, parent=None):
        super().__init__(parent)
        self.setObjectName("SegmentedControl")
        self.setAccessibleName("Plot names")
        self.setAccessibleDescription(
            "Plot naming mode. Auto uses description, then Y vs X, then title, "
            "then Figure N. Missing fields fall back to Auto."
        )
        self.setToolTip(
            "Choose how plot names are built; missing fields fall back to Auto"
        )
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        self._group = QtWidgets.QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons = []
        self._values = {}
        self._value_to_id = {}

        for idx, (label, value) in enumerate(items):
            btn = QtWidgets.QPushButton(label)
            btn.setObjectName("SegmentButton")
            btn.setCheckable(True)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Fixed,
            )
            btn.setFixedHeight(26)
            btn.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            btn.setAccessibleName(value)
            help_text = _NAMING_HELP.get(value, "")
            btn.setAccessibleDescription(help_text)
            btn.setToolTip(help_text)
            if idx == 0:
                btn.setChecked(True)
            self._group.addButton(btn, idx)
            self._buttons.append(btn)
            self._values[idx] = value
            self._value_to_id[value] = idx
            layout.addWidget(btn)

        self._group.idClicked.connect(self._on_clicked)

    def _on_clicked(self, idx):
        self.selectionChanged.emit(self._values[idx])

    def current_value(self):
        checked_id = self._group.checkedId()
        return self._values.get(checked_id, "Auto")

    def set_value(self, mode):
        idx = self._value_to_id.get(mode)
        if idx is None:
            return
        btn = self._buttons[idx]
        changed = self._group.checkedId() != idx
        btn.setChecked(True)
        if changed:
            self.selectionChanged.emit(mode)

    def buttons(self):
        return list(self._buttons)

    def modes(self):
        return tuple(self._values[i] for i in range(len(self._buttons)))


class _SidebarHandle(QtWidgets.QWidget):
    line_width = 1
    step = 16

    def __init__(
        self,
        line_color,
        focus_color,
        on_drag,
        on_reset,
        parent=None,
        on_drag_start=None,
        on_drag_end=None,
    ):
        super().__init__(parent)
        self._line_color = line_color
        self._focus_color = focus_color
        self._on_drag = on_drag
        self._on_reset = on_reset
        self._on_drag_start = on_drag_start
        self._on_drag_end = on_drag_end
        self._drag_x = None
        self._hovered = False
        self.setFixedWidth(24)
        self.setCursor(QtCore.Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Resize plot list")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)

    def set_colors(self, line_color, focus_color):
        self._line_color = line_color
        self._focus_color = focus_color
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        focused = self.hasFocus()
        thickness = 2 if self._hovered or focused else self.line_width
        color = self._focus_color if focused else self._line_color
        painter.fillRect(
            self.width() - thickness, 0, thickness, self.height(), color
        )

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.setFocus()
            self._drag_x = _global_x(event)
            if self._on_drag_start is not None:
                self._on_drag_start()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_x is not None:
            x = _global_x(event)
            self._on_drag(x - self._drag_x)
            self._drag_x = x
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._finish_drag()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _finish_drag(self):
        if self._drag_x is None:
            return
        self._drag_x = None
        if self._on_drag_end is not None:
            self._on_drag_end()

    def hideEvent(self, event):
        self._finish_drag()
        super().hideEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._on_reset()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key.Key_Left:
            self._on_drag(-self.step)
            event.accept()
            return
        if event.key() == QtCore.Qt.Key.Key_Right:
            self._on_drag(self.step)
            event.accept()
            return
        super().keyPressEvent(event)


class _Viewer(QtWidgets.QMainWindow):
    closed = QtCore.Signal()

    def __init__(self, figures):
        super().__init__()
        self._prefetch_timer = QtCore.QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.timeout.connect(self._prefetch_neighbor)
        self._current_index = None
        self._previous_row = None
        self._prefetched_row = None
        self.setWindowTitle("Plotcollector")
        self.resize(1380, 820)
        self._theme = "light"
        self._theme_colors = {}
        self._figures = list(figures)
        self._pages = {}
        self._current_page = None
        self._plot_items = {}
        self._groups = {}
        self._sidebar_visible = True
        self._resize_held = False
        self._snap_mode = "ALL"

        central = QtWidgets.QWidget()
        central.setObjectName("AppRoot")
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_toolbar())

        self._body = QtWidgets.QWidget()
        body_layout = QtWidgets.QHBoxLayout(self._body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        body_layout.addWidget(self._build_plot_stage(), 1)
        body_layout.addWidget(self._build_sidebar())

        self._separator = _SidebarHandle(
            QtGui.QColor(THEMES["light"]["border"]),
            QtGui.QColor(THEMES["light"]["focus_blue"]),
            self._resize_sidebar,
            self._reset_sidebar,
            self._body,
            on_drag_start=self._begin_sidebar_drag,
            on_drag_end=self._end_sidebar_drag,
        )
        self._set_sidebar_width(_SIDEBAR_DEFAULT_WIDTH)

        outer.addWidget(self._body, 1)
        self.setCentralWidget(central)

        self._apply_theme("light")
        self._populate_tree()

        self._tree.currentItemChanged.connect(self._select_item)
        self._names.selectionChanged.connect(self._rename)

        self.setTabOrder(self._search_input, self._names.buttons()[0])
        self.setTabOrder(self._names.buttons()[-1], self._tree)
        self.setTabOrder(self._tree, self._separator)

        _QShortcut(QtGui.QKeySequence("Ctrl+B"), self, self._toggle_sidebar)
        _QShortcut(QtGui.QKeySequence("Ctrl+F"), self, self._focus_search)
        _QShortcut(QtGui.QKeySequence("Ctrl+T"), self, self._toggle_theme)

        self._app_filter_installed = False
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            self._app_filter_installed = True

        if self._figures:
            self._tree.setCurrentItem(self._plot_items[0])
        else:
            self._sync_toolbar_state()
        self._sync_groups_toggle()
        self._tree.setFocus()

    def _build_toolbar(self):
        bar = QtWidgets.QFrame()
        bar.setObjectName("TopToolbar")
        bar.setFixedHeight(36)
        self._toolbar = bar

        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(4)

        self._btn_home = self._make_tool_btn("Home", "Reset view (Home)")
        self._btn_back = self._make_tool_btn("Back", "Previous view")
        self._btn_forward = self._make_tool_btn("Forward", "Next view")
        self._btn_pan = self._make_tool_btn("Pan", "Pan / Drag axes", checkable=True)
        self._btn_zoom = self._make_tool_btn(
            "Zoom", "Zoom to rectangle", checkable=True
        )
        self._btn_snap = self._make_tool_btn(
            "Snap inspect",
            "Inspect & snap to plot geometry (Tab: mode, Esc: exit)",
            checkable=True,
        )
        self._btn_subplots = self._make_tool_btn(
            "Configure subplots", "Configure subplots"
        )
        self._btn_customize = self._make_tool_btn(
            "Customize plot", "Edit axis, curve, and image parameters"
        )
        self._btn_save = self._make_tool_btn("Save figure", "Export figure")
        self._btn_copy = self._make_tool_btn("Copy figure", "Copy figure to clipboard")
        self._btn_clear_markup = self._make_tool_btn(
            "Clear all markup", "Delete all markup elements"
        )

        self._btn_home.clicked.connect(lambda: self._call_mpl("home"))
        self._btn_back.clicked.connect(lambda: self._call_mpl("back"))
        self._btn_forward.clicked.connect(lambda: self._call_mpl("forward"))
        self._btn_pan.clicked.connect(lambda: self._call_mpl("pan"))
        self._btn_zoom.clicked.connect(lambda: self._call_mpl("zoom"))
        self._btn_snap.clicked.connect(self._toggle_snap_tool)
        self._btn_subplots.clicked.connect(
            lambda: self._call_mpl("configure_subplots")
        )
        self._btn_customize.clicked.connect(
            lambda: self._call_mpl("edit_parameters")
        )
        self._btn_save.clicked.connect(lambda: self._call_mpl("save_figure"))
        self._btn_copy.clicked.connect(self._copy_figure_to_clipboard)
        self._btn_clear_markup.clicked.connect(self._clear_all_markup)

        self._plot_toolbar_buttons = {
            "home": self._btn_home,
            "back": self._btn_back,
            "forward": self._btn_forward,
            "pan": self._btn_pan,
            "zoom": self._btn_zoom,
            "configure_subplots": self._btn_subplots,
            "edit_parameters": self._btn_customize,
            "save_figure": self._btn_save,
        }

        for btn in (self._btn_home, self._btn_back, self._btn_forward):
            layout.addWidget(btn)
        layout.addWidget(self._make_vsep())
        for btn in (self._btn_pan, self._btn_zoom, self._btn_snap):
            layout.addWidget(btn)
        layout.addWidget(self._make_vsep())
        for btn in (self._btn_subplots, self._btn_customize, self._btn_save, self._btn_copy):
            layout.addWidget(btn)
        layout.addWidget(self._make_vsep())
        layout.addWidget(self._btn_clear_markup)

        layout.addStretch(1)

        self._coord_lbl = QtWidgets.QLabel("(x, y) = — , —")
        self._coord_lbl.setObjectName("CoordText")
        layout.addWidget(self._coord_lbl)

        layout.addStretch(1)

        self._btn_theme = self._make_tool_btn(
            "Toggle Light / Dark theme", "Toggle Light / Dark theme (Ctrl+T)"
        )
        self._btn_theme.clicked.connect(self._toggle_theme)

        self._btn_sidebar = self._make_tool_btn(
            "Toggle Inspector Sidebar",
            "Toggle Inspector Sidebar (Ctrl+B)",
            checkable=True,
        )
        self._btn_sidebar.setChecked(True)
        self._btn_sidebar.clicked.connect(self._toggle_sidebar)

        layout.addWidget(self._btn_theme)
        layout.addWidget(self._btn_sidebar)
        return bar

    def _build_plot_stage(self):
        self._plot_stage = QtWidgets.QWidget()
        self._plot_stage.setObjectName("PlotStage")
        stage_layout = QtWidgets.QVBoxLayout(self._plot_stage)
        stage_layout.setContentsMargins(12, 12, 12, 12)
        stage_layout.setSpacing(0)

        self._plot_card = QtWidgets.QFrame()
        self._plot_card.setObjectName("PlotCard")
        card_layout = QtWidgets.QVBoxLayout(self._plot_card)
        card_layout.setContentsMargins(10, 10, 10, 10)
        card_layout.setSpacing(0)

        self._stack = _PageStack()
        card_layout.addWidget(self._stack, 1)

        stage_layout.addWidget(self._plot_card, 1)
        return self._plot_stage

    def _build_sidebar(self):
        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("Sidebar")
        self._sidebar = sidebar
        sidebar.installEventFilter(self)

        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 14, 14, 14)
        sidebar_layout.setSpacing(12)

        self._search_box = QtWidgets.QFrame()
        self._search_box.setObjectName("SearchBox")
        self._search_box.setProperty("focused", False)
        self._search_box.setFixedHeight(34)
        search_layout = QtWidgets.QHBoxLayout(self._search_box)
        search_layout.setContentsMargins(10, 0, 10, 0)
        search_layout.setSpacing(6)

        self._search_icon_lbl = QtWidgets.QLabel()
        self._search_icon_lbl.setFixedSize(14, 14)
        self._search_input = QtWidgets.QLineEdit()
        self._search_input.setObjectName("SearchInput")
        self._search_input.setAccessibleName("Filter plots")
        self._search_input.setPlaceholderText("Filter plots… (Ctrl+F)")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.installEventFilter(self)
        self._search_input.textChanged.connect(self._filter_tree)

        search_layout.addWidget(self._search_icon_lbl)
        search_layout.addWidget(self._search_input, 1)
        sidebar_layout.addWidget(self._search_box)

        names_label = QtWidgets.QLabel("Plot names")
        names_label.setObjectName("SidebarLabel")
        self._names = _SegmentedControl(_SEGMENT_ITEMS)
        names_label.setBuddy(self._names.buttons()[0])
        sidebar_layout.addWidget(names_label)
        sidebar_layout.addWidget(self._names)

        divider = QtWidgets.QFrame()
        divider.setObjectName("SidebarDivider")
        divider.setFixedHeight(1)
        sidebar_layout.addWidget(divider)

        self._plots_header = QtWidgets.QWidget()
        plots_header_layout = QtWidgets.QHBoxLayout(self._plots_header)
        plots_header_layout.setContentsMargins(0, 0, 0, 0)
        plots_header_layout.setSpacing(6)
        plots_label = QtWidgets.QLabel("Plots")
        plots_label.setObjectName("SidebarLabel")
        self._groups_toggle = QtWidgets.QToolButton()
        self._groups_toggle.setObjectName("SidebarToggleButton")
        self._groups_toggle.setText("Collapse all")
        self._groups_toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        self._groups_toggle.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._groups_toggle.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self._groups_toggle.clicked.connect(self._toggle_all_groups)
        plots_header_layout.addWidget(plots_label)
        plots_header_layout.addStretch(1)
        plots_header_layout.addWidget(self._groups_toggle)
        self._plots_header.setVisible(False)
        sidebar_layout.addWidget(self._plots_header)

        self._tree = _PlotTree()
        self._tree.setObjectName("PlotTree")
        self._tree.setHeaderHidden(True)
        self._tree.setExpandsOnDoubleClick(False)
        self._tree.setRootIsDecorated(False)
        self._tree.setUniformRowHeights(True)
        self._tree.setMouseTracking(True)
        self._tree.setIndentation(14)
        self._tree.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self._tree._style = QtWidgets.QStyleFactory.create("Fusion")
        self._tree.setStyle(self._tree._style)
        self._tree_delegate = _PlotTreeDelegate(self._tree)
        self._tree.setItemDelegate(self._tree_delegate)
        self._tree.itemExpanded.connect(self._sync_groups_toggle)
        self._tree.itemCollapsed.connect(self._sync_groups_toggle)
        sidebar_layout.addWidget(self._tree, 1)

        return sidebar

    def _make_tool_btn(self, accessible_name, tooltip, checkable=False):
        btn = QtWidgets.QToolButton()
        btn.setObjectName("IconToolButton")
        btn.setAccessibleName(accessible_name)
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        btn.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        btn.setFixedSize(26, 26)
        btn.setIconSize(QtCore.QSize(15, 15))
        btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        btn.installEventFilter(self)
        self._sync_toolbar_button(btn)
        return btn

    def _make_vsep(self):
        sep = QtWidgets.QFrame()
        sep.setObjectName("ToolbarDivider")
        sep.setFixedSize(1, 16)
        return sep

    @staticmethod
    def _sync_toolbar_button(button):
        if button.isEnabled():
            if button.graphicsEffect() is not None:
                button.setGraphicsEffect(None)
            return
        if not isinstance(
            button.graphicsEffect(), QtWidgets.QGraphicsOpacityEffect
        ):
            effect = QtWidgets.QGraphicsOpacityEffect(button)
            effect.setOpacity(0.35)
            button.setGraphicsEffect(effect)

    def _populate_tree(self):
        for index, figure in enumerate(self._figures):
            group_name = _text(getattr(figure, "g", None))
            label = _figure_label(figure, "Auto")
            if group_name:
                group_item = self._groups.get(group_name)
                if group_item is None:
                    group_item = QtWidgets.QTreeWidgetItem(self._tree, [group_name])
                    group_item.setFlags(
                        group_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable
                    )
                    font = group_item.font(0)
                    font.setBold(True)
                    group_item.setFont(0, font)
                    group_item.setToolTip(0, group_name)
                    group_item.setData(0, _GROUP_NAME_ROLE, group_name)
                    group_item.setData(0, _ROLE_IS_GROUP, True)
                    self._groups[group_name] = group_item
                item = QtWidgets.QTreeWidgetItem(group_item, [label])
            else:
                item = QtWidgets.QTreeWidgetItem(self._tree, [label])
            item.setData(0, _ROLE_IS_GROUP, False)
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, index)
            item.setToolTip(0, label)
            self._plot_items[index] = item

        for group_item in self._groups.values():
            group_item.setData(0, _ROLE_COUNT, group_item.childCount())
        self._sync_groups_toggle()

    def _sync_groups_toggle(self, *_args):
        has_groups = bool(self._groups)
        self._plots_header.setVisible(has_groups)
        if not has_groups:
            return
        all_collapsed = all(
            not group.isExpanded() for group in self._groups.values()
        )
        label = "Expand all" if all_collapsed else "Collapse all"
        self._groups_toggle.setText(label)
        self._groups_toggle.setAccessibleName(
            "Expand all plot groups"
            if all_collapsed
            else "Collapse all plot groups"
        )
        self._groups_toggle.setToolTip(
            "Expand all plot groups"
            if all_collapsed
            else "Collapse all plot groups"
        )

    def _toggle_all_groups(self):
        if not self._groups:
            return
        expand = all(
            not group.isExpanded() for group in self._groups.values()
        )
        for group in self._groups.values():
            group.setExpanded(expand)
        self._sync_groups_toggle()

    def _apply_theme(self, theme_name="light"):
        self._theme = theme_name
        t = THEMES[theme_name]
        self._theme_colors = {
            name: QtGui.QColor(value) for name, value in t.items()
        }
        self._tree_delegate.theme_name = theme_name

        palette = build_palette(theme_name)
        self.setPalette(palette)
        self._tree.setPalette(palette)
        self.setStyleSheet(build_stylesheet(theme_name))

        icon_color = t["text_secondary"]
        self._btn_home.setIcon(make_svg_icon("home", icon_color, 15))
        self._btn_back.setIcon(make_svg_icon("back", icon_color, 15))
        self._btn_forward.setIcon(make_svg_icon("forward", icon_color, 15))
        self._btn_pan.setIcon(make_svg_icon("pan", icon_color, 15))
        self._btn_zoom.setIcon(make_svg_icon("zoom", icon_color, 15))
        self._btn_snap.setIcon(make_svg_icon("crosshair", icon_color, 15))
        self._btn_subplots.setIcon(make_svg_icon("subplots", icon_color, 15))
        self._btn_customize.setIcon(make_svg_icon("customize", icon_color, 15))
        self._btn_save.setIcon(make_svg_icon("save", icon_color, 15))
        self._btn_copy.setIcon(make_svg_icon("copy", icon_color, 15))
        self._clear_btn_state = None
        self._sync_clear_markup_btn()
        self._btn_sidebar.setIcon(make_svg_icon("sidebar", icon_color, 15))
        self._btn_theme.setIcon(
            make_svg_icon("moon" if theme_name == "light" else "sun", icon_color, 15)
        )
        self._search_icon_lbl.setPixmap(
            make_svg_pixmap("search", t["text_muted"], 14)
        )

        self._separator.set_colors(
            self._theme_colors["border"], self._theme_colors["focus_blue"]
        )
        self._tree.viewport().update()

    def _toggle_theme(self):
        self._apply_theme("dark" if self._theme == "light" else "light")

    def _toggle_sidebar(self):
        self._sidebar_visible = not self._sidebar_visible
        self._sidebar.setVisible(self._sidebar_visible)
        self._separator.setVisible(self._sidebar_visible)
        self._btn_sidebar.setChecked(self._sidebar_visible)
        self._set_sidebar_width(self._sidebar.width())

    def _focus_search(self):
        if not self._sidebar_visible:
            self._toggle_sidebar()
        self._search_input.setFocus()
        self._search_input.selectAll()

    def _max_sidebar_width(self):
        return max(
            _SIDEBAR_MIN_WIDTH,
            min(_SIDEBAR_MAX_WIDTH, self.width() - _STAGE_MIN_WIDTH),
        )

    def _resize_sidebar(self, delta):
        maximum = self._max_sidebar_width()
        width = max(_SIDEBAR_MIN_WIDTH, min(self._sidebar.width() - delta, maximum))
        if width != self._sidebar.width():
            self._set_sidebar_width(width)

    def _begin_sidebar_drag(self):
        self._prefetch_timer.stop()
        self._resize_held = True
        for page in self._pages.values():
            page.canvas.set_resize_held(True)

    def _end_sidebar_drag(self):
        self._resize_held = False
        for page in self._pages.values():
            page.canvas.set_resize_held(False)
        self._schedule_prefetch()

    def _reset_sidebar(self):
        self._set_sidebar_width(
            min(_SIDEBAR_DEFAULT_WIDTH, self._max_sidebar_width())
        )

    def _set_sidebar_width(self, width):
        self._sidebar.setFixedWidth(width)
        min_w = (width if self._sidebar_visible else 0) + _STAGE_MIN_WIDTH
        self.setMinimumWidth(min_w)
        self._separator.setAccessibleDescription(
            f"Plot list width: {width} pixels. Use Left and Right arrow keys to resize. "
            f"Double-click to reset to {_SIDEBAR_DEFAULT_WIDTH} pixels."
        )

    def _select_item(self, current, _previous):
        if current is None:
            return
        index = current.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if index is not None:
            self._show(index)

    def _show(self, row):
        if not 0 <= row < len(self._figures):
            return
        if self._current_page is not None:
            self._current_page.canvas.tool_controller.cancel()
            self._current_page.canvas.magnifier.deactivate()
        if row == self._prefetched_row:
            self._prefetched_row = None
        page = self._page_for(row)
        page.canvas.tool_overlay.snap_mode = self._snap_mode
        if self._current_index is not None and self._current_index != row:
            self._previous_row = self._current_index
        self._current_index = row
        self._current_page = page
        self._stack.set_current(page)
        self._coord_lbl.setText("(x, y) = — , —")
        self._sync_toolbar_state()
        self._schedule_prefetch()

    def _page_for(self, row):
        page = self._pages.get(row)
        if page is None:
            page = _FigurePage(
                self._figures[row],
                on_motion=self._on_canvas_motion,
                on_toolbar_state=self._on_page_toolbar_state,
                on_snap_changed=self._on_page_snap_changed,
                parent=self._stack,
            )
            self._pages[row] = page
            if self._resize_held:
                page.canvas.set_resize_held(True)
        return page

    def _schedule_prefetch(self):
        if self._previous_row is None or len(self._figures) < 2:
            self._prefetch_timer.stop()
            return
        self._prefetch_timer.start(_PREFETCH_DELAY_MS)

    def _prefetch_neighbor(self):
        current = self._current_index
        if current is None or not self.isVisible() or self.isMinimized():
            return
        ordered = [
            item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            for item in self._tree.ordered_plot_items()
        ]
        if current not in ordered:
            return
        position = ordered.index(current)
        step = 1
        if self._previous_row in ordered:
            if position < ordered.index(self._previous_row):
                step = -1
        elif self._previous_row is not None and current < self._previous_row:
            step = -1
        target_position = position + step
        if not 0 <= target_position < len(ordered):
            return
        row = ordered[target_position]
        if row in self._pages:
            return
        if self._prefetched_row is not None:
            old = self._pages.pop(self._prefetched_row, None)
            if old is not None:
                old.release()
        page = self._page_for(row)
        self._prefetched_row = row
        rect = self._stack.rect()
        page.setGeometry(rect)
        page.canvas.prefetch(rect.size())

    def _deactivate_pan_zoom(self) -> bool:
        if self._current_page is None:
            return False
        changed = False
        actions = getattr(self._current_page.toolbar, "_actions", {})
        for key in ("pan", "zoom"):
            action = actions.get(key)
            if action is not None and action.isChecked():
                method = getattr(self._current_page.toolbar, key, None)
                if method is not None:
                    method()
                    changed = True
        if changed:
            self._sync_toolbar_state()
        return changed

    def _toggle_snap_tool(self):
        if self._current_page is None:
            return
        canvas = self._current_page.canvas
        if canvas.tool_controller.mode == "inspect":
            canvas.tool_controller.cancel()
            self._sync_toolbar_state()
            return
        self._deactivate_pan_zoom()
        canvas.tool_overlay.snap_mode = self._snap_mode
        canvas.tool_controller.start_tool("inspect")
        self._sync_toolbar_state()

    def _copy_figure_to_clipboard(self):
        if self._current_page is None:
            return
        canvas = self._current_page.canvas
        ctrl = canvas.tool_controller
        if ctrl.mode == "reposition":
            ctrl.cancel()
        canvas.flush_resize()
        buf = io.BytesIO()
        try:
            canvas.figure.savefig(
                buf,
                format="png",
                dpi=canvas.figure.dpi,
                facecolor=canvas.figure.get_facecolor(),
            )
        except Exception:
            self._coord_lbl.setText("Copy failed")
            return
        img = QtGui.QImage.fromData(buf.getvalue(), "PNG")
        if not img.isNull():
            QtWidgets.QApplication.clipboard().setImage(img)
            self._coord_lbl.setText("Copied to clipboard")

    def _clear_all_markup(self):
        if self._current_page is None:
            return
        ctrl = self._current_page.canvas.tool_controller
        count = len(ctrl.store.elements)
        if count == 0:
            self._coord_lbl.setText("No markup to clear")
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Clear All Markup",
            f"Delete all {count} markup element{'s' if count != 1 else ''} on this plot?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply == QtWidgets.QMessageBox.StandardButton.Yes:
            ctrl.cancel()
            ctrl.store.clear()
            self._current_page.canvas.update()
            self._coord_lbl.setText("Cleared all markup")

    def _call_mpl(self, method_name):
        if self._current_page is None:
            return
        ctrl = self._current_page.canvas.tool_controller
        if method_name in ("pan", "zoom") and self._current_page.canvas.tool_overlay.active:
            ctrl.cancel()
        elif method_name == "save_figure" and ctrl.mode == "reposition":
            ctrl.cancel()
        self._current_page.canvas.flush_resize()
        method = getattr(self._current_page.toolbar, method_name, None)
        if method is not None:
            method()
            self._sync_toolbar_state()

    def _on_page_toolbar_state(self, page):
        if page is self._current_page:
            self._sync_toolbar_state()

    def _on_page_snap_changed(self, page):
        if page is not self._current_page:
            return
        overlay = page.canvas.tool_overlay
        if overlay.active:
            self._update_coord_label_from_snap(overlay.snap_result)

    def _sync_toolbar_state(self):
        actions = (
            getattr(self._current_page.toolbar, "_actions", {})
            if self._current_page is not None
            else {}
        )
        for key in _TOOLBAR_ACTION_KEYS:
            btn = self._plot_toolbar_buttons[key]
            action = actions.get(key)
            btn.setEnabled(action is not None and action.isEnabled())
            if btn.isCheckable():
                blocked = btn.blockSignals(True)
                btn.setChecked(action is not None and action.isChecked())
                btn.blockSignals(blocked)
            self._sync_toolbar_button(btn)
        snap_enabled = self._current_page is not None
        snap_checked = (
            self._current_page.canvas.tool_overlay.active
            and self._current_page.canvas.tool_controller.mode in (None, "inspect")
            if snap_enabled
            else False
        )
        self._btn_snap.setEnabled(snap_enabled)
        blocked = self._btn_snap.blockSignals(True)
        self._btn_snap.setChecked(snap_checked)
        self._btn_snap.blockSignals(blocked)
        self._sync_toolbar_button(self._btn_snap)
        has_page = self._current_page is not None
        self._btn_copy.setEnabled(has_page)
        self._sync_toolbar_button(self._btn_copy)
        self._sync_clear_markup_btn()

    def _sync_clear_markup_btn(self):
        has_markup = (
            self._current_page is not None
            and bool(self._current_page.canvas.tool_controller.store.elements)
        )
        self._btn_clear_markup.setEnabled(has_markup)
        state = (self._theme, has_markup)
        if getattr(self, "_clear_btn_state", None) != state:
            self._clear_btn_state = state
            if has_markup:
                color = "#F87171" if self._theme == "dark" else "#DC2626"
            else:
                color = self._theme_colors.get("text_muted", "#94A3B8")
            self._btn_clear_markup.setIcon(make_svg_icon("trash", color, 15))
        self._sync_toolbar_button(self._btn_clear_markup)

    def _update_coord_label_from_snap(self, snap):
        if snap is None:
            return False
        tag = _SNAP_COORD_TAGS.get(snap.kind, "")
        text = snap.format_coord()
        if text:
            self._coord_lbl.setText(f"{tag} {text}" if tag else text)
            return True
        return False

    def _on_canvas_motion(self, page, event):
        if page is not self._current_page:
            return
        overlay = page.canvas.tool_overlay
        if overlay.active and self._update_coord_label_from_snap(overlay.snap_result):
            return
        if event.inaxes and event.xdata is not None and event.ydata is not None:
            try:
                text = event.inaxes.format_coord(event.xdata, event.ydata).strip()
            except Exception:
                text = ""
            if text:
                self._coord_lbl.setText(text)
                return
        self._coord_lbl.setText("(x, y) = — , —")

    def _filter_tree(self, query):
        q = query.strip().lower()
        for i in range(self._tree.topLevelItemCount()):
            top_item = self._tree.topLevelItem(i)
            if top_item.data(0, _ROLE_IS_GROUP):
                group_name = top_item.data(0, _GROUP_NAME_ROLE) or top_item.text(0)
                group_matches = q in group_name.lower()
                visible_children = 0
                for j in range(top_item.childCount()):
                    child = top_item.child(j)
                    match = (
                        not q
                        or group_matches
                        or self._item_matches_query(child, q)
                    )
                    child.setHidden(not match)
                    if match:
                        visible_children += 1
                top_item.setHidden(visible_children == 0)
                if q and visible_children > 0:
                    top_item.setExpanded(True)
            else:
                match = not q or self._item_matches_query(top_item, q)
                top_item.setHidden(not match)

    def _item_matches_query(self, item, q):
        index = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        parts = [item.text(0)]
        if index is not None and 0 <= index < len(self._figures):
            figure = self._figures[index]
            parts.extend(
                (
                    _figure_title(figure),
                    _description(figure),
                    _axis_label(figure),
                )
            )
        return q in " ".join(parts).lower()

    def eventFilter(self, watched, event):
        etype = event.type()
        if etype == QtCore.QEvent.Type.ApplicationDeactivate or (
            etype == QtCore.QEvent.Type.WindowDeactivate and watched is self
        ):
            if self._current_page is not None:
                self._current_page.canvas.magnifier.deactivate()
        elif (
            etype
            in (
                QtCore.QEvent.Type.KeyPress,
                QtCore.QEvent.Type.ShortcutOverride,
            )
            and self._current_page is not None
            and isinstance(watched, QtWidgets.QWidget)
            and watched.window() is self
        ):
            overlay = self._current_page.canvas.tool_overlay
            controller = self._current_page.canvas.tool_controller
            key = event.key()
            if (
                not self._search_input.hasFocus()
                and controller.mode in (None, "inspect", "edit")
                and event.matches(QtGui.QKeySequence.StandardKey.Undo)
                and controller.store.can_undo
            ):
                if etype == QtCore.QEvent.Type.ShortcutOverride:
                    event.accept()
                    return True
                if controller.store.undo():
                    self._current_page.canvas.update()
                    self._coord_lbl.setText("Undone")
                    return True
            if (
                not overlay.active
                and not self._search_input.hasFocus()
                and key == QtCore.Qt.Key.Key_Escape
            ):
                actions = getattr(self._current_page.toolbar, "_actions", {})
                if any(
                    (a := actions.get(k)) is not None and a.isChecked()
                    for k in ("pan", "zoom")
                ):
                    if etype == QtCore.QEvent.Type.ShortcutOverride:
                        event.accept()
                        return True
                    return self._deactivate_pan_zoom()
            if (
                overlay.active
                and not self._search_input.hasFocus()
                and key
                in (
                    QtCore.Qt.Key.Key_Escape,
                    QtCore.Qt.Key.Key_Tab,
                    QtCore.Qt.Key.Key_Backtab,
                    QtCore.Qt.Key.Key_Return,
                    QtCore.Qt.Key.Key_Enter,
                    QtCore.Qt.Key.Key_Delete,
                    QtCore.Qt.Key.Key_Backspace,
                    QtCore.Qt.Key.Key_Space,
                )
            ):
                if key == QtCore.Qt.Key.Key_Space and not controller.can_toggle_axis_lock():
                    return super().eventFilter(watched, event)
                if key in (QtCore.Qt.Key.Key_Tab, QtCore.Qt.Key.Key_Backtab) and not overlay.show_crosshair:
                    return super().eventFilter(watched, event)
                if key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace) and controller.mode != "edit":
                    return super().eventFilter(watched, event)
                if etype == QtCore.QEvent.Type.ShortcutOverride:
                    event.accept()
                    return True
                if key == QtCore.Qt.Key.Key_Escape:
                    controller.cancel()
                    return True
                if key == QtCore.Qt.Key.Key_Space:
                    return controller.toggle_axis_lock()
                if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                    return controller.on_confirm()
                if key in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                    return controller.on_delete_key()
                step = (
                    -1
                    if key == QtCore.Qt.Key.Key_Backtab
                    or bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
                    else 1
                )
                overlay.cycle_snap_mode(step)
                self._snap_mode = overlay.snap_mode
                if not self._update_coord_label_from_snap(overlay.snap_result):
                    self._coord_lbl.setText(f"SNAP: {self._snap_mode}")
                return True
            if is_left_ctrl_event(event):
                if etype == QtCore.QEvent.Type.KeyPress and not event.isAutoRepeat():
                    canvas = self._current_page.canvas
                    local = canvas.mapFromGlobal(QtGui.QCursor.pos())
                    if (
                        canvas.isVisible()
                        and canvas._resize_snapshot is None
                        and canvas.rect().contains(local)
                        and not self._search_input.hasFocus()
                    ):
                        canvas.magnifier.activate(QtCore.QPointF(local))
            elif (
                self._current_page.canvas.magnifier.active
                and key != QtCore.Qt.Key.Key_Control
            ):
                self._current_page.canvas.magnifier.deactivate()
        elif (
            etype == QtCore.QEvent.Type.KeyRelease
            and self._current_page is not None
            and event.key() == QtCore.Qt.Key.Key_Control
            and not event.isAutoRepeat()
        ):
            self._current_page.canvas.magnifier.deactivate()

        if watched is getattr(self, "_sidebar", None) and etype in (
            QtCore.QEvent.Type.Move,
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Show,
        ):
            self._position_separator()
        elif watched is getattr(self, "_search_input", None) and etype in (
            QtCore.QEvent.Type.FocusIn,
            QtCore.QEvent.Type.FocusOut,
        ):
            focused = etype == QtCore.QEvent.Type.FocusIn
            self._search_box.setProperty("focused", focused)
            self._search_box.style().unpolish(self._search_box)
            self._search_box.style().polish(self._search_box)
            self._search_box.update()
        elif (
            etype == QtCore.QEvent.Type.EnabledChange
            and isinstance(watched, QtWidgets.QToolButton)
        ):
            self._sync_toolbar_button(watched)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        self._prefetch_timer.stop()
        super().resizeEvent(event)
        self._schedule_prefetch()

    def _position_separator(self):
        if not self._sidebar_visible:
            self._separator.hide()
            return
        target = QtCore.QRect(
            self._sidebar.x() - self._separator.width(),
            self._sidebar.y(),
            self._separator.width(),
            self._sidebar.height(),
        )
        if self._separator.geometry() != target:
            self._separator.setGeometry(target)
        if not self._separator.isVisible():
            self._separator.show()
            self._separator.raise_()

    def _rename(self, mode):
        for index, item in self._plot_items.items():
            label = _figure_label(self._figures[index], mode)
            item.setText(0, label)
            item.setToolTip(0, label)

    def _release(self):
        if getattr(self, "_app_filter_installed", False):
            app = QtWidgets.QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self._app_filter_installed = False
        self._prefetch_timer.stop()
        self._current_page = None
        self._current_index = None
        self._previous_row = None
        self._prefetched_row = None
        self._resize_held = False
        self._stack.set_current(None)
        for page in self._pages.values():
            page.release()
        self._pages.clear()
        self._figures.clear()
        self._tree.clear()
        self._plot_items.clear()
        self._groups.clear()

    def closeEvent(self, event):
        self._release()
        super().closeEvent(event)
        self.closed.emit()


def view():
    figures = _take_figures()
    if not figures:
        return
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    viewer = _Viewer(figures)
    # QApplication.quit() only ends the application loop, not a private loop.
    if QtCore.QThread.currentThread().loopLevel() == 0:
        viewer.closed.connect(app.exit)
        viewer.show()
        app.exec()
        if viewer.isVisible():
            viewer.close()
    else:
        loop = QtCore.QEventLoop()
        viewer.closed.connect(loop.quit)
        viewer.show()
        loop.exec()
