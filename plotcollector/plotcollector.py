import sys

# Import PySide6 first so Matplotlib's Qt backend selects PySide6 when another binding is installed.
from PySide6 import QtCore, QtGui, QtWidgets
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)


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
        if window is not None:
            window.deleteLater()
            windows.append(window)
    for window in windows:
        QtCore.QCoreApplication.sendPostedEvents(
            window, QtCore.QEvent.Type.DeferredDelete
        )
    return figures


_NAMING_MODES = ("Auto", "Description", "Y vs X", "Title")
_GROUP_NAME_ROLE = int(QtCore.Qt.ItemDataRole.UserRole) + 1
_NAMING_HELP = {
    "Auto": "Use description, then Y vs X, then title, then Figure N when available.",
    "Description": "Use the figure description (fig.d); fall back to Auto if missing.",
    "Y vs X": "Use ylabel vs xlabel; fall back to Auto if either label is missing.",
    "Title": "Use the figure or axes title; fall back to Auto if missing.",
}


def _theme_colors():
    return {
        "base": QtGui.QColor("#f1f3f5"),
        "text": QtGui.QColor("#181b20"),
        "surface": QtGui.QColor("#e8ebee"),
        "control": QtGui.QColor("#dfe3e8"),
        "hover": QtGui.QColor("#d5dae0"),
        "border": QtGui.QColor("#797b7f"),
        "muted": QtGui.QColor("#8f9295"),
        "highlight": QtGui.QColor("#a9c9ec"),
        "highlight_text": QtGui.QColor("#181b20"),
        "focus": QtGui.QColor("#2563eb"),
    }


def _text(value):
    return "" if value is None else str(value).strip()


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
    def __init__(self, figure, focus_color):
        super().__init__(figure)
        self._focus_color = focus_color

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.hasFocus():
            painter = QtGui.QPainter(self)
            painter.setPen(QtGui.QPen(self._focus_color, 2))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))


class _FigurePage(QtWidgets.QWidget):
    def __init__(self, figure, focus_color, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = _FigureCanvas(figure, focus_color)
        self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.canvas.setAccessibleName("Plot canvas")
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        for button in self.toolbar.findChildren(QtWidgets.QToolButton):
            action = button.defaultAction()
            label = ""
            if action is not None:
                text = action.toolTip() or action.text()
                label = text.splitlines()[0] if text else ""
            if not label:
                label = "More tools"
            button.setAccessibleName(label)
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            if not button.toolTip():
                button.setToolTip(label)
            button.installEventFilter(self)
            self._sync_toolbar_button(button)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    @staticmethod
    def _sync_toolbar_button(button):
        if button.isEnabled():
            if button.graphicsEffect() is not None:
                button.setGraphicsEffect(None)
            button._opacity_effect = None
            return
        if not isinstance(
            button.graphicsEffect(), QtWidgets.QGraphicsOpacityEffect
        ):
            effect = QtWidgets.QGraphicsOpacityEffect(button)
            effect.setOpacity(0.35)
            button._opacity_effect = effect
            button.setGraphicsEffect(effect)

    def eventFilter(self, watched, event):
        if (
            event.type() == QtCore.QEvent.Type.EnabledChange
            and isinstance(watched, QtWidgets.QToolButton)
        ):
            self._sync_toolbar_button(watched)
        return super().eventFilter(watched, event)

    def release(self):
        # Drop canvas callbacks so queued events cannot reach widgets being deleted.
        for callbacks in list(self.canvas.callbacks.callbacks.values()):
            for callback_id in list(callbacks):
                self.canvas.mpl_disconnect(callback_id)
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
    def keyPressEvent(self, event):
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
            item = self.itemAt(event.position().toPoint())
            if item is not None and item.data(0, QtCore.Qt.ItemDataRole.UserRole) is None:
                item.setExpanded(not item.isExpanded())
                event.accept()
                return
        super().mousePressEvent(event)


class _SidebarHandle(QtWidgets.QWidget):
    line_width = 1
    step = 16

    def __init__(self, line_color, focus_color, on_drag, on_reset, parent=None):
        super().__init__(parent)
        self._line_color = line_color
        self._focus_color = focus_color
        self._on_drag = on_drag
        self._on_reset = on_reset
        self._drag_x = None
        self._hovered = False
        self.setFixedWidth(24)
        self.setCursor(QtCore.Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Resize plot list")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)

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
            self._drag_x = event.globalPosition().x()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_x is not None:
            x = event.globalPosition().x()
            self._on_drag(x - self._drag_x)
            self._drag_x = x
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_x = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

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
        self.setWindowTitle("Plotcollector")
        self.resize(1120, 680)
        self._figures = list(figures)
        self._pages = {}
        self._plot_items = {}
        self._groups = {}
        self._plot_min_width = 460
        self._apply_theme()

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._stack = _PageStack()
        self._separator = _SidebarHandle(
            self._theme_colors["border"],
            self._theme_colors["focus"],
            self._resize_sidebar,
            self._reset_sidebar,
            central,
        )

        sidebar = QtWidgets.QWidget()
        self._sidebar = sidebar
        sidebar.installEventFilter(self)
        self._set_sidebar_width(240)
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(8, 8, 8, 8)
        sidebar_layout.setSpacing(4)
        names_label = QtWidgets.QLabel("Plot names")
        self._names = QtWidgets.QComboBox()
        self._names.setAccessibleName("Plot names")
        self._names.setAccessibleDescription(
            "Plot naming mode. Auto uses description, then Y vs X, then title, "
            "then Figure N. Missing fields fall back to Auto."
        )
        self._names.setToolTip(
            "Choose how plot names are built; missing fields fall back to Auto"
        )
        names_label.setBuddy(self._names)
        self._names.addItems(_NAMING_MODES)
        for index, mode in enumerate(_NAMING_MODES):
            self._names.setItemData(
                index, _NAMING_HELP[mode], QtCore.Qt.ItemDataRole.ToolTipRole
            )
        sidebar_layout.addWidget(names_label)
        sidebar_layout.addWidget(self._names)
        self._tree = _PlotTree()
        self._tree.setHeaderHidden(True)
        self._tree.setExpandsOnDoubleClick(False)
        self._tree.setRootIsDecorated(False)
        self._tree.setUniformRowHeights(True)
        self._tree.setIndentation(8)
        self._tree._style = QtWidgets.QStyleFactory.create("Fusion")
        self._tree.setStyle(self._tree._style)
        sidebar_layout.addWidget(self._tree, 1)

        layout.addWidget(self._stack, 1)
        layout.addWidget(sidebar)
        self.setCentralWidget(central)

        for index, figure in enumerate(self._figures):
            group_name = _text(getattr(figure, "g", None))
            if group_name:
                group_item = self._groups.get(group_name)
                if group_item is None:
                    group_item = QtWidgets.QTreeWidgetItem(self._tree, [f"▸ {group_name}"])
                    group_item.setFlags(
                        group_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable
                    )
                    font = group_item.font(0)
                    font.setBold(True)
                    group_item.setFont(0, font)
                    group_item.setToolTip(0, group_name)
                    group_item.setData(0, _GROUP_NAME_ROLE, group_name)
                    self._groups[group_name] = group_item
                item = QtWidgets.QTreeWidgetItem(
                    group_item, [_figure_label(figure, "Auto")]
                )
            else:
                item = QtWidgets.QTreeWidgetItem(
                    self._tree, [_figure_label(figure, "Auto")]
                )
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, index)
            item.setToolTip(0, item.text(0))
            self._plot_items[index] = item

        self._tree.currentItemChanged.connect(self._select_item)
        self._tree.itemExpanded.connect(self._update_group_label)
        self._tree.itemCollapsed.connect(self._update_group_label)
        self._names.currentTextChanged.connect(self._rename)
        self.setTabOrder(self._names, self._tree)
        self.setTabOrder(self._tree, self._separator)
        if self._figures:
            self._tree.setCurrentItem(self._plot_items[0])
        self._tree.setFocus()

    def _apply_theme(self):
        colors = _theme_colors()
        self._theme_colors = colors
        palette = QtGui.QPalette()
        role = QtGui.QPalette.ColorRole
        for palette_role, color in (
            (role.Window, colors["base"]),
            (role.WindowText, colors["text"]),
            (role.Base, colors["surface"]),
            (role.AlternateBase, colors["control"]),
            (role.Text, colors["text"]),
            (role.Button, colors["control"]),
            (role.ButtonText, colors["text"]),
            (role.BrightText, colors["focus"]),
            (role.Highlight, colors["highlight"]),
            (role.HighlightedText, colors["highlight_text"]),
            (role.ToolTipBase, colors["control"]),
            (role.ToolTipText, colors["text"]),
            (role.PlaceholderText, colors["muted"]),
            (role.Link, colors["focus"]),
            (role.Mid, colors["border"]),
            (role.Dark, colors["muted"]),
        ):
            palette.setColor(palette_role, color)
        disabled = QtGui.QPalette.ColorGroup.Disabled
        for palette_role in (role.WindowText, role.Text, role.ButtonText):
            palette.setColor(disabled, palette_role, colors["muted"])
        self.setPalette(palette)

        c = {name: color.name() for name, color in colors.items()}
        self.setStyleSheet(
            f"""
            QLabel {{
                color: {c["text"]};
                background-color: transparent;
            }}
            QTreeWidget {{
                background-color: {c["surface"]};
                color: {c["text"]};
                border: 1px solid {c["border"]};
                border-radius: 4px;
                outline: 0;
            }}
            QTreeWidget::item {{
                padding: 6px 2px;
            }}
            QTreeWidget::item:hover {{
                background-color: {c["hover"]};
            }}
            QTreeWidget::item:selected {{
                background-color: {c["highlight"]};
                color: {c["text"]};
            }}
            QTreeWidget:focus {{
                border: 1px solid {c["focus"]};
            }}
            QComboBox {{
                background-color: {c["control"]};
                color: {c["text"]};
                border: 1px solid {c["border"]};
                border-radius: 4px;
                padding: 4px 8px;
            }}
            QComboBox:hover {{
                background-color: {c["hover"]};
            }}
            QComboBox:focus {{
                border: 1px solid {c["focus"]};
            }}
            QComboBox QAbstractItemView {{
                background-color: {c["control"]};
                color: {c["text"]};
                border: 1px solid {c["border"]};
                selection-background-color: {c["highlight"]};
                selection-color: {c["highlight_text"]};
                outline: 0;
            }}
            QComboBox QAbstractItemView::item {{
                padding: 6px 6px;
            }}
            QComboBox QAbstractItemView::item:selected {{
                background-color: {c["highlight"]};
                color: {c["highlight_text"]};
            }}
            QComboBox QAbstractItemView::item:hover:!selected {{
                background-color: {c["hover"]};
                color: {c["text"]};
            }}
            QToolBar {{
                background-color: {c["base"]};
                border: 0;
                border-bottom: 1px solid {c["border"]};
                spacing: 2px;
            }}
            QToolButton {{
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 3px;
                padding: 2px;
            }}
            QToolButton:hover {{
                background-color: {c["surface"]};
                border-color: {c["border"]};
            }}
            QToolButton:checked {{
                background-color: {c["control"]};
                border-color: {c["border"]};
            }}
            QToolButton:focus {{
                background-color: {c["hover"]};
                border-color: {c["focus"]};
            }}
            QScrollBar:vertical {{
                background-color: {c["surface"]};
                width: 12px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background-color: {c["border"]};
                min-height: 32px;
                border-radius: 4px;
                margin: 2px;
            }}
            QScrollBar::handle:vertical:hover {{
                background-color: {c["focus"]};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background-color: transparent;
            }}
            QScrollBar:horizontal {{
                background-color: {c["surface"]};
                height: 12px;
                margin: 0;
            }}
            QScrollBar::handle:horizontal {{
                background-color: {c["border"]};
                min-width: 32px;
                border-radius: 4px;
                margin: 2px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background-color: {c["focus"]};
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                width: 0px;
            }}
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
                background-color: transparent;
            }}
            """
        )

    def _max_sidebar_width(self):
        return max(180, self.width() - self._plot_min_width)

    def _resize_sidebar(self, delta):
        maximum = self._max_sidebar_width()
        width = max(180, min(self._sidebar.width() - delta, maximum))
        self._set_sidebar_width(width)

    def _reset_sidebar(self):
        self._set_sidebar_width(min(240, self._max_sidebar_width()))

    def _set_sidebar_width(self, width):
        self._sidebar.setFixedWidth(width)
        self.setMinimumWidth(width + self._plot_min_width)
        self._separator.setAccessibleDescription(
            f"Plot list width: {width} pixels. Use Left and Right arrow keys to resize. "
            "Double-click to reset to 240 pixels."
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
        page = self._pages.get(row)
        if page is None:
            page = _FigurePage(
                self._figures[row], self._theme_colors["focus"], self._stack
            )
            self._pages[row] = page
        self._stack.set_current(page)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "_sidebar", None) and event.type() in (
            QtCore.QEvent.Type.Move,
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Show,
        ):
            self._position_separator()
        return super().eventFilter(watched, event)

    def _position_separator(self):
        central = self.centralWidget()
        if central is None:
            return
        self._separator.setGeometry(
            self._sidebar.x() - self._separator.width(),
            self._sidebar.y(),
            self._separator.width(),
            self._sidebar.height(),
        )
        self._separator.raise_()

    def _update_group_label(self, item):
        name = item.data(0, _GROUP_NAME_ROLE)
        if name is not None:
            arrow = "▾" if item.isExpanded() else "▸"
            item.setText(0, f"{arrow} {name}")

    def _rename(self, mode):
        for index, item in self._plot_items.items():
            label = _figure_label(self._figures[index], mode)
            item.setText(0, label)
            item.setToolTip(0, label)

    def _release(self):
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
    loop = QtCore.QEventLoop()
    viewer = _Viewer(figures)
    viewer.closed.connect(loop.quit)
    viewer.show()
    loop.exec()
