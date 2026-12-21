import sys

# Import PySide6 first so Matplotlib's Qt backend selects PySide6 when another binding is installed.
from PySide6 import QtCore, QtGui, QtWidgets
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)


def _take_figures():
    figures = []
    windows = []
    for number in plt.get_fignums():
        figure = plt.figure(number)
        manager = getattr(figure.canvas, "manager", None)
        window = getattr(manager, "window", None)
        figures.append(figure)
        plt.close(figure)
        if window is not None:
            window.deleteLater()
            windows.append(window)
    if windows:
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete
        )
    return figures


_NAMING_MODES = ("Auto", "Description", "Y vs X", "Title")


def _mix(first, second, amount):
    red, green, blue = (
        round(a + (b - a) * amount)
        for a, b in zip(first.getRgb()[:3], second.getRgb()[:3])
    )
    return QtGui.QColor(red, green, blue)


def _relative_luminance(color):
    channels = [color.redF(), color.greenF(), color.blueF()]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(first, second):
    high, low = sorted(
        (_relative_luminance(first), _relative_luminance(second)), reverse=True
    )
    return (high + 0.05) / (low + 0.05)


def _theme_colors(figure):
    red, green, blue, alpha = (
        figure.get_facecolor() if figure is not None else (1, 1, 1, 1)
    )
    red = red * alpha + (1 - alpha)
    green = green * alpha + (1 - alpha)
    blue = blue * alpha + (1 - alpha)
    base = QtGui.QColor.fromRgbF(red, green, blue)
    dark_text = QtGui.QColor("#181b20")
    light_text = QtGui.QColor("#f5f7fa")
    light_theme = _contrast_ratio(base, dark_text) >= _contrast_ratio(base, light_text)
    text = dark_text if light_theme else light_text
    return {
        "base": base,
        "text": text,
        "surface": _mix(base, text, 0.055 if light_theme else 0.08),
        "control": _mix(base, text, 0.105 if light_theme else 0.14),
        "hover": _mix(base, text, 0.15 if light_theme else 0.19),
        "border": _mix(base, text, 0.20 if light_theme else 0.25),
        "muted": _mix(base, text, 0.45),
        "highlight": QtGui.QColor("#2563eb" if light_theme else "#60a5fa"),
        "highlight_text": QtGui.QColor("#ffffff" if light_theme else "#0b1220"),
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


class _FigurePage(QtWidgets.QWidget):
    def __init__(self, figure, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = FigureCanvasQTAgg(figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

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


class _TreeItemDelegate(QtWidgets.QStyledItemDelegate):
    def __init__(self, highlight, parent=None):
        super().__init__(parent)
        self._highlight = highlight

    def paint(self, painter, option, index):
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if opt.state & QtWidgets.QStyle.StateFlag.State_Selected:
            painter.save()
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(self._highlight)
            painter.drawRoundedRect(opt.rect, 3, 3)
            painter.restore()
        super().paint(painter, option, index)


class _SidebarHandle(QtWidgets.QWidget):
    line_width = 1

    def __init__(self, background, line_color, on_drag, parent=None):
        super().__init__(parent)
        self._background = background
        self._line_color = line_color
        self._on_drag = on_drag
        self._drag_x = None
        self.setFixedWidth(7)
        self.setCursor(QtCore.Qt.CursorShape.SplitHCursor)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self._background)
        x = self.width() // 2
        painter.setPen(self._line_color)
        painter.drawLine(x, 0, x, self.height())

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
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


class _Viewer(QtWidgets.QMainWindow):
    def __init__(self, figures):
        super().__init__()
        self.setWindowTitle("Plotcollector")
        self.resize(1120, 680)
        self._figures = list(figures)
        self._pages = {}
        self._plot_items = {}
        self._groups = {}
        self._apply_theme(self._figures[0] if self._figures else None)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._stack = _PageStack()
        self._separator = _SidebarHandle(
            self._theme_colors["base"],
            self._theme_colors["border"],
            self._resize_sidebar,
        )

        sidebar = QtWidgets.QWidget()
        self._sidebar = sidebar
        sidebar.setFixedWidth(240)
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(8, 8, 8, 8)
        sidebar_layout.setSpacing(4)
        sidebar_layout.addWidget(QtWidgets.QLabel("Plot names"))
        self._names = QtWidgets.QComboBox()
        self._names.addItems(_NAMING_MODES)
        sidebar_layout.addWidget(self._names)
        self._tree = QtWidgets.QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.setUniformRowHeights(True)
        self._tree.setIndentation(8)
        self._tree._style = QtWidgets.QStyleFactory.create("Fusion")
        self._tree.setStyle(self._tree._style)
        self._tree.setItemDelegate(
            _TreeItemDelegate(self._theme_colors["highlight"], self._tree)
        )
        sidebar_layout.addWidget(self._tree, 1)

        layout.addWidget(self._stack, 1)
        layout.addWidget(self._separator)
        layout.addWidget(sidebar)
        self.setCentralWidget(central)

        for index, figure in enumerate(self._figures):
            group_name = _text(getattr(figure, "g", None))
            if group_name:
                group_item = self._groups.get(group_name)
                if group_item is None:
                    group_item = QtWidgets.QTreeWidgetItem(self._tree, [group_name])
                    group_item.setFlags(
                        group_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable
                    )
                    self._groups[group_name] = group_item
                item = QtWidgets.QTreeWidgetItem(
                    group_item, [_figure_label(figure, "Auto")]
                )
            else:
                item = QtWidgets.QTreeWidgetItem(
                    self._tree, [_figure_label(figure, "Auto")]
                )
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, index)
            self._plot_items[index] = item

        self._tree.currentItemChanged.connect(self._select_item)
        self._names.currentTextChanged.connect(self._rename)
        if self._figures:
            self._tree.setCurrentItem(self._plot_items[0])

    def _apply_theme(self, figure):
        colors = _theme_colors(figure)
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
            (role.BrightText, colors["highlight_text"]),
            (role.Highlight, colors["highlight"]),
            (role.HighlightedText, colors["highlight_text"]),
            (role.ToolTipBase, colors["control"]),
            (role.ToolTipText, colors["text"]),
            (role.PlaceholderText, colors["muted"]),
            (role.Link, colors["highlight"]),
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
                padding: 2px 2px;
                border-radius: 3px;
            }}
            QTreeWidget::item:hover {{
                background-color: {c["hover"]};
            }}
            QTreeWidget::item:selected {{
                background-color: transparent;
                color: {c["highlight_text"]};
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
            QComboBox QAbstractItemView {{
                background-color: {c["control"]};
                color: {c["text"]};
                border: 1px solid {c["border"]};
                selection-background-color: {c["highlight"]};
                selection-color: {c["highlight_text"]};
                outline: 0;
            }}
            QToolBar {{
                background-color: {c["base"]};
                border: none;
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
            """
        )

    def _resize_sidebar(self, delta):
        maximum = max(180, self.width() - 360)
        width = max(180, min(self._sidebar.width() - delta, maximum))
        self._sidebar.setFixedWidth(width)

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
            page = _FigurePage(self._figures[row], self._stack)
            self._pages[row] = page
        self._stack.set_current(page)

    def _rename(self, mode):
        for index, item in self._plot_items.items():
            item.setText(0, _figure_label(self._figures[index], mode))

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


def view():
    figures = _take_figures()
    if not figures:
        return
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    viewer = _Viewer(figures)
    viewer.show()
    app.exec()
