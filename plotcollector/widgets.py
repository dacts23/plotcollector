from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

from .theme import THEMES, text_width

_STYLE_STATE = getattr(QtWidgets.QStyle, "StateFlag", QtWidgets.QStyle)
_FONT_WEIGHT = getattr(QtGui.QFont, "Weight", QtGui.QFont)

_ROLE_IS_GROUP = int(QtCore.Qt.ItemDataRole.UserRole) + 10
_ROLE_COUNT = int(QtCore.Qt.ItemDataRole.UserRole) + 11
_NAMING_HELP = {
    "Auto": "Use description, then Y vs X, then title, then Figure N when available.",
    "Description": "Use the figure description (fig.d); fall back to Auto if missing.",
    "Y vs X": "Use ylabel vs xlabel; fall back to Auto if either label is missing.",
    "Title": "Use the figure or axes title; fall back to Auto if missing.",
}


def _local_point(event):
    position = getattr(event, "position", None)
    return position().toPoint() if position is not None else event.pos()


def _global_x(event):
    position = getattr(event, "globalPosition", None)
    return position().x() if position is not None else event.globalPos().x()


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
    _ROW_HEIGHT = 24
    _ALIGN_LEFT_VCENTER = (
        QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft
    )
    _ALIGN_RIGHT_VCENTER = (
        QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight
    )
    _NO_PEN = QtCore.Qt.PenStyle.NoPen

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme_name = "light"
        self._colors = {}
        self._chevron_pen = None
        self._group_font = None
        self._plot_font = None
        self._count_font = None
        self._count_fm = None
        self._font_key = None
        self.set_theme("light")

    @property
    def theme_name(self):
        return self._theme_name

    @theme_name.setter
    def theme_name(self, name):
        self.set_theme(name)

    def set_theme(self, name):
        self._theme_name = name
        t = THEMES[name]
        self._colors = {
            "text_primary": QtGui.QColor(t["text_primary"]),
            "text_secondary": QtGui.QColor(t["text_secondary"]),
            "text_muted": QtGui.QColor(t["text_muted"]),
            "border": QtGui.QColor(t["border"]),
            "plot_hover_bg": QtGui.QColor(t["plot_hover_bg"]),
        }
        self._chevron_pen = QtGui.QPen(
            self._colors["text_muted"],
            1.4,
            QtCore.Qt.PenStyle.SolidLine,
            QtCore.Qt.PenCapStyle.RoundCap,
            QtCore.Qt.PenJoinStyle.RoundJoin,
        )

    def _ensure_fonts(self, base_font):
        key = (base_font.family(), base_font.pointSizeF(), base_font.pixelSize())
        if self._font_key == key:
            return
        self._font_key = key
        self._plot_font = QtGui.QFont(base_font)
        self._plot_font.setWeight(_FONT_WEIGHT.Normal)
        self._group_font = QtGui.QFont(base_font)
        self._group_font.setWeight(_FONT_WEIGHT.Medium)
        self._count_font = QtGui.QFont(base_font)
        if base_font.pointSize() > 0:
            self._count_font.setPointSize(max(7, base_font.pointSize() - 1))
        self._count_font.setWeight(_FONT_WEIGHT.Normal)
        self._count_fm = QtGui.QFontMetrics(self._count_font)

    def paint(self, painter, option, index):
        self._ensure_fonts(option.font)
        colors = self._colors
        is_group = bool(index.data(_ROLE_IS_GROUP))
        rect = option.rect
        state = option.state
        is_selected = bool(state & _STYLE_STATE.State_Selected)
        is_hovered = bool(state & _STYLE_STATE.State_MouseOver)
        text = str(index.data(QtCore.Qt.ItemDataRole.DisplayRole) or "")

        painter.save()
        if is_hovered and (is_group or not is_selected):
            hover_rect = rect.adjusted(0, 1, -2, -1)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(self._NO_PEN)
            painter.setBrush(colors["plot_hover_bg"])
            painter.drawRoundedRect(hover_rect, 4, 4)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)

        if is_group:
            tree = self.parent()
            expanded = (
                tree.isExpanded(index)
                if isinstance(tree, QtWidgets.QTreeView)
                else False
            )
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(self._chevron_pen)
            cx = rect.left() + 8.0
            cy = rect.center().y() + 0.5
            if expanded:
                painter.drawPolyline(
                    QtGui.QPolygonF(
                        (
                            QtCore.QPointF(cx - 3.0, cy - 1.5),
                            QtCore.QPointF(cx, cy + 1.8),
                            QtCore.QPointF(cx + 3.0, cy - 1.5),
                        )
                    )
                )
            else:
                painter.drawPolyline(
                    QtGui.QPolygonF(
                        (
                            QtCore.QPointF(cx - 1.5, cy - 3.0),
                            QtCore.QPointF(cx + 1.8, cy),
                            QtCore.QPointF(cx - 1.5, cy + 3.0),
                        )
                    )
                )
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)

            count = index.data(_ROLE_COUNT)
            right_pad = 6
            if count is not None:
                count_text = str(count)
                count_w = int(text_width(self._count_fm, count_text)) + 6
                count_rect = QtCore.QRect(
                    rect.right() - count_w - 6, rect.top(), count_w, rect.height()
                )
                painter.setFont(self._count_font)
                painter.setPen(colors["text_muted"])
                painter.drawText(count_rect, self._ALIGN_RIGHT_VCENTER, count_text)
                right_pad = count_w + 12

            painter.setFont(self._group_font)
            painter.setPen(
                colors["text_primary"] if is_hovered else colors["text_secondary"]
            )
            text_rect = rect.adjusted(18, 0, -right_pad, 0)
            elided = painter.fontMetrics().elidedText(
                text, QtCore.Qt.TextElideMode.ElideRight, text_rect.width()
            )
            painter.drawText(text_rect, self._ALIGN_LEFT_VCENTER, elided)
        else:
            has_parent = index.parent().isValid()
            bar_x = rect.left() + 1
            if has_parent:
                if is_selected:
                    # Keep light guide continuous above/below the single 2px tick; draw all inside rect.
                    painter.fillRect(bar_x, rect.top(), 1, 5, colors["border"])
                    painter.fillRect(bar_x, rect.top() + 5, 2, rect.height() - 10, colors["text_primary"])
                    painter.fillRect(bar_x, rect.bottom() - 4, 1, 5, colors["border"])
                else:
                    painter.fillRect(bar_x, rect.top(), 1, rect.height(), colors["border"])
            elif is_selected:
                painter.fillRect(bar_x, rect.top() + 5, 2, rect.height() - 10, colors["text_primary"])

            painter.setFont(self._plot_font)
            painter.setPen(
                colors["text_primary"]
                if is_selected or is_hovered
                else colors["text_muted"]
            )
            text_left = rect.left() + 10
            text_rect = QtCore.QRect(
                text_left, rect.top(), max(0, rect.right() - text_left - 6), rect.height()
            )
            elided = painter.fontMetrics().elidedText(
                text, QtCore.Qt.TextElideMode.ElideRight, text_rect.width()
            )
            painter.drawText(text_rect, self._ALIGN_LEFT_VCENTER, elided)

        painter.restore()

    def sizeHint(self, option, index):
        base = super().sizeHint(option, index)
        return QtCore.QSize(base.width(), self._ROW_HEIGHT)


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
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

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
            btn.setFixedHeight(22)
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
