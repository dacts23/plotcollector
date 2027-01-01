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
