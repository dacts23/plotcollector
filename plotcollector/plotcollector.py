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
)
from .tools import ToolController
from .widgets import (
    _ROLE_COUNT,
    _ROLE_IS_GROUP,
    _PageStack,
    _PlotTree,
    _PlotTreeDelegate,
    _SegmentedControl,
    _SidebarHandle,
)


_QShortcut = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut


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
    callbacks_map = getattr(registry, "callbacks", None)
    if callbacks_map is None:
        return
    for callbacks in list(callbacks_map.values()):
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
            for attr in ("_canvas_callbacks", "_axobservers"):
                registry = getattr(figure, attr, None)
                if registry is not None:
                    _disconnect_owned(registry, owners)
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
_SIDEBAR_MIN_WIDTH = 200
_SIDEBAR_MAX_WIDTH = 420
_SIDEBAR_DEFAULT_WIDTH = 240
_PLOT_MIN_WIDTH = 460
# Horizontal stage margins (12*2) + plot card margins (10*2) + 2px card border.
_STAGE_CHROME_W = 46
_STAGE_MIN_WIDTH = _PLOT_MIN_WIDTH + _STAGE_CHROME_W
_COMP_SOURCE = QtGui.QPainter.CompositionMode.CompositionMode_Source
_COMP_SOURCE_OVER = QtGui.QPainter.CompositionMode.CompositionMode_SourceOver
_EVT_APP_DEACTIVATE = QtCore.QEvent.Type.ApplicationDeactivate
_EVT_WIN_DEACTIVATE = QtCore.QEvent.Type.WindowDeactivate
_EVT_KEY_PRESS = QtCore.QEvent.Type.KeyPress
_EVT_KEY_RELEASE = QtCore.QEvent.Type.KeyRelease
_EVT_SHORTCUT_OVERRIDE = QtCore.QEvent.Type.ShortcutOverride
_EVT_MOVE = QtCore.QEvent.Type.Move
_EVT_RESIZE = QtCore.QEvent.Type.Resize
_EVT_SHOW = QtCore.QEvent.Type.Show
_EVT_FOCUS_IN = QtCore.QEvent.Type.FocusIn
_EVT_FOCUS_OUT = QtCore.QEvent.Type.FocusOut
_EVT_ENABLED_CHANGE = QtCore.QEvent.Type.EnabledChange
_WATCHED_EVENTS = frozenset((
    _EVT_APP_DEACTIVATE,
    _EVT_WIN_DEACTIVATE,
    _EVT_KEY_PRESS,
    _EVT_KEY_RELEASE,
    _EVT_SHORTCUT_OVERRIDE,
    _EVT_MOVE,
    _EVT_RESIZE,
    _EVT_SHOW,
    _EVT_FOCUS_IN,
    _EVT_FOCUS_OUT,
    _EVT_ENABLED_CHANGE,
))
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


def _local_point_f(event):
    position = getattr(event, "position", None)
    return QtCore.QPointF(position() if position is not None else event.pos())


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
        self._cached_buf_id = None
        self._cached_buf_image = None
        # Assumes figure patch opacity stays fixed after viewer startup.
        self._is_opaque = self._check_figure_opaque(figure)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent, self._is_opaque)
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

    @staticmethod
    def _check_figure_opaque(figure):
        if figure is None:
            return False
        alpha = figure.patch.get_alpha()
        if alpha is not None and alpha < 1.0:
            return False
        fc = figure.patch.get_facecolor()
        return len(fc) < 4 or fc[3] >= 1.0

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

    def _invalidate_buffer_image(self):
        self._cached_buf_id = None
        self._cached_buf_image = None

    def _buffer_image(self):
        buf = self.buffer_rgba()
        buf_key = (id(self.renderer), buf.shape[0], buf.shape[1], buf.strides[0], self.device_pixel_ratio)
        if self._cached_buf_id != buf_key or self._cached_buf_image is None:
            img = QtGui.QImage(
                memoryview(buf),
                buf.shape[1],
                buf.shape[0],
                buf.strides[0],
                QtGui.QImage.Format.Format_RGBA8888,
            )
            img.setDevicePixelRatio(self.device_pixel_ratio)
            self._cached_buf_id = buf_key
            self._cached_buf_image = img
        return self._cached_buf_image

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
            if not self._resize_held:
                self._resize_snapshot = None
            QtWidgets.QWidget.resizeEvent(self, event)
            return
        if not hasattr(self, "renderer") or not self.isVisible():
            self._resize_timer.stop()
            self._resize_snapshot = None
            self._invalidate_buffer_image()
            self._committed_key = key
            super().resizeEvent(event)
            return
        self._capture_snapshot()
        self._draw_pending = False
        QtWidgets.QWidget.resizeEvent(self, event)
        if not self._resize_held:
            self._resize_timer.start(_RESIZE_DEBOUNCE_MS)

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
        self._invalidate_buffer_image()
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
        self._invalidate_buffer_image()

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
        dirty = event.rect().intersected(self.rect())
        if dirty.isEmpty():
            return
        if self._resize_snapshot is not None:
            painter = QtGui.QPainter(self)
            try:
                if self._is_opaque:
                    painter.setCompositionMode(_COMP_SOURCE)
                else:
                    painter.eraseRect(dirty)
                snap = self._resize_snapshot
                rect = self.rect()
                if dirty == rect or rect.width() <= 0 or rect.height() <= 0:
                    painter.drawImage(rect, snap)
                else:
                    sx = snap.width() / rect.width()
                    sy = snap.height() / rect.height()
                    src = QtCore.QRectF(
                        dirty.x() * sx,
                        dirty.y() * sy,
                        dirty.width() * sx,
                        dirty.height() * sy,
                    )
                    painter.drawImage(QtCore.QRectF(dirty), snap, src)
            finally:
                painter.end()
        else:
            if self._draw_pending:
                self._draw_idle()
            if self.figure is not None and hasattr(self, "renderer"):
                image = self._buffer_image()
                painter = QtGui.QPainter(self)
                try:
                    if self._is_opaque:
                        painter.setCompositionMode(_COMP_SOURCE)
                    else:
                        painter.eraseRect(dirty)
                    dpr = self.device_pixel_ratio
                    src = QtCore.QRectF(
                        dirty.x() * dpr,
                        dirty.y() * dpr,
                        dirty.width() * dpr,
                        dirty.height() * dpr,
                    )
                    painter.drawImage(QtCore.QRectF(dirty), image, src)
                    if self._is_opaque:
                        painter.setCompositionMode(_COMP_SOURCE_OVER)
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
        self.canvas._invalidate_buffer_image()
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
        self._sync_plot_counter()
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
        self._btn_undo = self._make_tool_btn("Undo markup", "Undo last markup action (Ctrl+Z)")
        self._btn_clear_markup = self._make_tool_btn(
            "Clear all markup", "Delete all markup elements"
        )
        self._markup_count_lbl = QtWidgets.QLabel()
        self._markup_count_lbl.setObjectName("SidebarLabel")
        self._markup_count_lbl.setVisible(False)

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
        self._btn_undo.clicked.connect(self._undo_markup)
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
        layout.addWidget(self._btn_undo)
        layout.addWidget(self._btn_clear_markup)
        layout.addWidget(self._markup_count_lbl)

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

        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(10, 10, 10, 8)
        sidebar_layout.setSpacing(8)

        self._search_box = QtWidgets.QFrame()
        self._search_box.setObjectName("SearchBox")
        self._search_box.setProperty("focused", False)
        self._search_box.setFixedHeight(26)
        search_layout = QtWidgets.QHBoxLayout(self._search_box)
        search_layout.setContentsMargins(7, 0, 7, 0)
        search_layout.setSpacing(5)

        self._search_icon_lbl = QtWidgets.QLabel()
        self._search_icon_lbl.setFixedSize(12, 12)
        self._search_input = QtWidgets.QLineEdit()
        self._search_input.setObjectName("SearchInput")
        self._search_input.setAccessibleName("Filter plots")
        self._search_input.setPlaceholderText("Filter… (Ctrl+F)")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.textChanged.connect(self._filter_tree)

        search_layout.addWidget(self._search_icon_lbl)
        search_layout.addWidget(self._search_input, 1)
        sidebar_layout.addWidget(self._search_box)

        self._names = _SegmentedControl(_SEGMENT_ITEMS)
        sidebar_layout.addWidget(self._names)

        self._plots_header = QtWidgets.QWidget()
        plots_header_layout = QtWidgets.QHBoxLayout(self._plots_header)
        plots_header_layout.setContentsMargins(2, 2, 0, 0)
        plots_header_layout.setSpacing(4)
        plots_label = QtWidgets.QLabel("PLOTS")
        plots_label.setObjectName("SidebarLabel")
        self._plot_counter = QtWidgets.QLabel()
        self._plot_counter.setObjectName("SidebarLabel")
        self._btn_prev_plot = QtWidgets.QToolButton()
        self._btn_prev_plot.setObjectName("SidebarToggleButton")
        self._btn_prev_plot.setAccessibleName("Previous plot")
        self._btn_prev_plot.setToolTip("Previous plot (Up arrow)")
        self._btn_prev_plot.setFixedSize(18, 18)
        self._btn_prev_plot.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._btn_prev_plot.clicked.connect(lambda: self._step_plot(-1))
        self._btn_next_plot = QtWidgets.QToolButton()
        self._btn_next_plot.setObjectName("SidebarToggleButton")
        self._btn_next_plot.setAccessibleName("Next plot")
        self._btn_next_plot.setToolTip("Next plot (Down arrow)")
        self._btn_next_plot.setFixedSize(18, 18)
        self._btn_next_plot.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._btn_next_plot.clicked.connect(lambda: self._step_plot(1))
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
        plots_header_layout.addWidget(self._plot_counter)
        plots_header_layout.addStretch(1)
        plots_header_layout.addWidget(self._groups_toggle)
        plots_header_layout.addWidget(self._btn_prev_plot)
        plots_header_layout.addWidget(self._btn_next_plot)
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

        self._empty_lbl = QtWidgets.QLabel("No matching plots")
        self._empty_lbl.setObjectName("SidebarLabel")
        self._empty_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._empty_lbl.setVisible(False)
        sidebar_layout.addWidget(self._empty_lbl, 1)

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
        self._groups_toggle.setVisible(has_groups)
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
        self._btn_undo.setIcon(make_svg_icon("undo", icon_color, 15))
        self._btn_prev_plot.setIcon(make_svg_icon("chevron_left", t["text_muted"], 12))
        self._btn_next_plot.setIcon(make_svg_icon("chevron_right", t["text_muted"], 12))
        self._clear_btn_state = None
        self._sync_clear_markup_btn()
        self._btn_sidebar.setIcon(make_svg_icon("sidebar", icon_color, 15))
        self._btn_theme.setIcon(
            make_svg_icon("moon" if theme_name == "light" else "sun", icon_color, 15)
        )
        self._search_icon_lbl.setPixmap(
            make_svg_pixmap("search", t["text_muted"], 12)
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
        self._update_separator_description(self._sidebar.width())
        for page in self._pages.values():
            page.canvas.set_resize_held(False)
        self._schedule_prefetch()

    def _reset_sidebar(self):
        self._set_sidebar_width(
            min(_SIDEBAR_DEFAULT_WIDTH, self._max_sidebar_width())
        )

    def _update_separator_description(self, width):
        self._separator.setAccessibleDescription(
            f"Plot list width: {width} pixels. Use Left and Right arrow keys to resize. "
            f"Double-click to reset to {_SIDEBAR_DEFAULT_WIDTH} pixels."
        )

    def _set_sidebar_width(self, width):
        if self._sidebar.width() != width:
            self._sidebar.setFixedWidth(width)
        min_w = (width if self._sidebar_visible else 0) + _STAGE_MIN_WIDTH
        if self.minimumWidth() != min_w:
            self.setMinimumWidth(min_w)
        if not self._resize_held:
            self._update_separator_description(width)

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
        self._sync_plot_counter()
        self._sync_toolbar_state()
        self._schedule_prefetch()

    def _step_plot(self, step):
        self._tree._select_adjacent_plot(step)

    def _sync_plot_counter(self):
        ordered = [
            item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            for item in self._tree.ordered_plot_items()
        ]
        total = len(ordered)
        if total == 0:
            self._plot_counter.setText("0 / 0")
            pos = -1
        elif self._current_index in ordered:
            pos = ordered.index(self._current_index)
            self._plot_counter.setText(f"{pos + 1} / {total}")
        else:
            pos = -1
            self._plot_counter.setText(f"— / {total}")
        self._btn_prev_plot.setEnabled(total > 1 and pos > 0)
        self._btn_next_plot.setEnabled(total > 1 and 0 <= pos < total - 1)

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

    def _undo_markup(self):
        if self._current_page is None:
            return
        ctrl = self._current_page.canvas.tool_controller
        if ctrl.store.undo():
            self._current_page.canvas.update()
            self._coord_lbl.setText("Undone")
            self._sync_clear_markup_btn()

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
        store = (
            self._current_page.canvas.tool_controller.store
            if self._current_page is not None
            else None
        )
        count = len(store.elements) if store is not None else 0
        has_markup = count > 0
        can_undo = bool(store is not None and store.can_undo)
        self._btn_undo.setEnabled(can_undo)
        self._sync_toolbar_button(self._btn_undo)
        self._btn_clear_markup.setEnabled(has_markup)
        self._markup_count_lbl.setVisible(has_markup)
        if has_markup:
            self._markup_count_lbl.setText(str(count))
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
        total_visible = 0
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
                total_visible += visible_children
                if q and visible_children > 0:
                    top_item.setExpanded(True)
            else:
                match = not q or self._item_matches_query(top_item, q)
                top_item.setHidden(not match)
                if match:
                    total_visible += 1
        self._tree.setVisible(total_visible > 0)
        self._empty_lbl.setVisible(total_visible == 0)
        self._sync_plot_counter()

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
        if etype not in _WATCHED_EVENTS:
            return False
        if etype == _EVT_APP_DEACTIVATE or (
            etype == _EVT_WIN_DEACTIVATE and watched is self
        ):
            if self._current_page is not None:
                self._current_page.canvas.magnifier.deactivate()
        elif (
            etype in (_EVT_KEY_PRESS, _EVT_SHORTCUT_OVERRIDE)
            and self._current_page is not None
            and isinstance(watched, QtWidgets.QWidget)
            and watched.window() is self
        ):
            overlay = self._current_page.canvas.tool_overlay
            controller = self._current_page.canvas.tool_controller
            key = event.key()
            if (
                not self._search_input.hasFocus()
                and controller.mode == "edit"
                and controller._hovered_element is not None
                and key in (
                    QtCore.Qt.Key.Key_Left,
                    QtCore.Qt.Key.Key_Right,
                    QtCore.Qt.Key.Key_Up,
                    QtCore.Qt.Key.Key_Down,
                )
            ):
                if etype == _EVT_SHORTCUT_OVERRIDE:
                    event.accept()
                    return True
                step = 10.0 if (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier) else 1.0
                dx, dy = {
                    QtCore.Qt.Key.Key_Left: (-step, 0.0),
                    QtCore.Qt.Key.Key_Right: (step, 0.0),
                    QtCore.Qt.Key.Key_Up: (0.0, -step),
                    QtCore.Qt.Key.Key_Down: (0.0, step),
                }[key]
                if controller.on_nudge_key(dx, dy):
                    self._current_page.canvas.update()
                    return True
            if (
                not self._search_input.hasFocus()
                and key == QtCore.Qt.Key.Key_D
                and bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
            ):
                if etype == _EVT_SHORTCUT_OVERRIDE:
                    event.accept()
                    return True
                if controller.duplicate_element() is not None:
                    self._current_page.canvas.update()
                    self._coord_lbl.setText("Duplicated")
                    return True
            if (
                not self._search_input.hasFocus()
                and controller.mode in (None, "inspect", "edit")
                and event.matches(QtGui.QKeySequence.StandardKey.Undo)
                and controller.store.can_undo
            ):
                if etype == _EVT_SHORTCUT_OVERRIDE:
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
                    if etype == _EVT_SHORTCUT_OVERRIDE:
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
                if etype == _EVT_SHORTCUT_OVERRIDE:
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
                if etype == _EVT_KEY_PRESS and not event.isAutoRepeat():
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
            etype == _EVT_KEY_RELEASE
            and self._current_page is not None
            and event.key() == QtCore.Qt.Key.Key_Control
            and not event.isAutoRepeat()
        ):
            self._current_page.canvas.magnifier.deactivate()

        if watched is getattr(self, "_sidebar", None) and etype in (
            _EVT_MOVE,
            _EVT_RESIZE,
            _EVT_SHOW,
        ):
            self._position_separator()
        elif watched is getattr(self, "_search_input", None) and etype in (
            _EVT_FOCUS_IN,
            _EVT_FOCUS_OUT,
        ):
            focused = etype == _EVT_FOCUS_IN
            self._search_box.setProperty("focused", focused)
            self._search_box.style().unpolish(self._search_box)
            self._search_box.style().polish(self._search_box)
            self._search_box.update()
        elif (
            etype == _EVT_ENABLED_CHANGE
            and isinstance(watched, QtWidgets.QToolButton)
        ):
            self._sync_toolbar_button(watched)
        return False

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
