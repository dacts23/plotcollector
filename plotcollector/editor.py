from __future__ import annotations

from contextlib import contextmanager
import math

from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

from .elements import (
    ARROWSTYLES,
    BOX_SHAPES,
    HATCH_PATTERNS,
    LINESTYLES,
    MARKERS,
    TAB10_COLORS,
    MarkupElement,
)
from .spatial import color_luminance


def _is_header_row(row: list[str]) -> bool:
    cells = row[:2] if len(row) >= 2 else row[:1]
    if not cells:
        return False
    for c in cells:
        if not c[:1].isalpha():
            return False
        try:
            float(c)
            return False
        except ValueError:
            pass
    return True


def _parse_clipboard_table(text: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    sample = lines[0]
    if "\t" in sample:
        delim = "\t"
    elif ";" in sample:
        delim = ";"
    elif "," in sample:
        delim = ","
    else:
        delim = None
    rows = [[c.strip() for c in (ln.split(delim) if delim else ln.split())] for ln in lines]
    if rows and _is_header_row(rows[0]):
        rows = rows[1:]
    return rows


def _fmt_coord(val: float) -> str:
    return repr(float(val))


class PolylinePointsDialog(QtWidgets.QDialog):
    def __init__(self, element: MarkupElement, parent=None):
        super().__init__(parent)
        self.element = element
        self._backup = list(element.points)
        self._loading = False

        self.setWindowTitle("Polyline Coordinates")
        self.resize(420, 400)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(4)
        btn_add = QtWidgets.QPushButton("+ Row")
        btn_ins = QtWidgets.QPushButton("Insert")
        btn_del = QtWidgets.QPushButton("\u2212 Row")
        btn_copy = QtWidgets.QPushButton("Copy")
        btn_paste = QtWidgets.QPushButton("Paste")
        btn_add.clicked.connect(lambda: self._insert_row(at_end=True))
        btn_ins.clicked.connect(lambda: self._insert_row(at_end=False))
        btn_del.clicked.connect(self._delete_rows)
        btn_copy.clicked.connect(self.copy_selection)
        btn_paste.clicked.connect(self._paste_from_clipboard)
        for b in (btn_add, btn_ins, btn_del, btn_copy, btn_paste):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)

        self.table = QtWidgets.QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels(["X", "Y"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.installEventFilter(self)
        self.table.itemChanged.connect(self._on_item_changed)
        root.addWidget(self.table, 1)

        self._status_lbl = QtWidgets.QLabel()
        self._status_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
        root.addWidget(self._status_lbl)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._populate(self._backup)
        self._update_status(len(self._backup), 0)

    def eventFilter(self, watched, event):
        if watched is self.table and event.type() == QtCore.QEvent.Type.KeyPress:
            if event.matches(QtGui.QKeySequence.StandardKey.Copy):
                self.copy_selection()
                return True
            if event.matches(QtGui.QKeySequence.StandardKey.Paste):
                self._paste_from_clipboard()
                return True
            if event.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                self._clear_selected_cells()
                return True
        return super().eventFilter(watched, event)

    @contextmanager
    def _muted(self):
        self._loading = True
        try:
            yield
        finally:
            self._loading = False

    def _populate(self, points: list[tuple[float, float]]):
        with self._muted():
            self.table.setRowCount(len(points))
            for r, (x, y) in enumerate(points):
                self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(_fmt_coord(x)))
                self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(_fmt_coord(y)))

    def _set_cell(self, r: int, c: int, text: str):
        item = self.table.item(r, c)
        if item is None:
            item = QtWidgets.QTableWidgetItem()
            self.table.setItem(r, c, item)
        item.setText(text)

    def _insert_row(self, at_end: bool = False):
        r = self.table.rowCount() if at_end else self.table.currentRow()
        if r < 0:
            r = self.table.rowCount()
        with self._muted():
            self.table.insertRow(r)
            self._set_cell(r, 0, "")
            self._set_cell(r, 1, "")
        self.table.setCurrentCell(r, 0)
        if at_end:
            self.table.editItem(self.table.item(r, 0))

    def _delete_rows(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            cur = self.table.currentRow()
            if cur >= 0:
                rows = [cur]
        if not rows:
            return
        with self._muted():
            for r in rows:
                self.table.removeRow(r)
        self._sync_to_element()

    def _clear_selected_cells(self):
        items = self.table.selectedItems()
        if not items:
            return
        with self._muted():
            for item in items:
                item.setText("")
        self._sync_to_element()

    def copy_selection(self) -> str:
        ranges = self.table.selectedRanges()
        if ranges:
            r0 = min(rng.topRow() for rng in ranges)
            r1 = max(rng.bottomRow() for rng in ranges)
            c0 = min(rng.leftColumn() for rng in ranges)
            c1 = max(rng.rightColumn() for rng in ranges)
        else:
            r0, r1 = 0, self.table.rowCount() - 1
            c0, c1 = 0, 1
        lines = []
        for r in range(r0, r1 + 1):
            vals = []
            for c in range(c0, c1 + 1):
                item = self.table.item(r, c)
                vals.append(item.text() if item is not None else "")
            lines.append("\t".join(vals))
        tsv = "\n".join(lines)
        QtWidgets.QApplication.clipboard().setText(tsv)
        return tsv

    def _paste_from_clipboard(self):
        self.paste_text(QtWidgets.QApplication.clipboard().text())

    def paste_text(self, text: str) -> int:
        rows = _parse_clipboard_table(text)
        if not rows:
            return 0
        ranges = self.table.selectedRanges()
        if ranges:
            start_r = min(rng.topRow() for rng in ranges)
            start_c = min(rng.leftColumn() for rng in ranges)
        else:
            start_r = max(0, self.table.currentRow())
            start_c = max(0, self.table.currentColumn())
        if len(rows[0]) >= 2:
            start_c = 0
        needed = start_r + len(rows)
        with self._muted():
            if needed > self.table.rowCount():
                self.table.setRowCount(needed)
            for dr, row in enumerate(rows):
                for dc, val in enumerate(row):
                    col = start_c + dc
                    if col < 2:
                        self._set_cell(start_r + dr, col, val)
        self._sync_to_element()
        return len(rows)

    def _collect_points(self) -> tuple[list[tuple[float, float]], int]:
        pts: list[tuple[float, float]] = []
        invalid = 0
        for r in range(self.table.rowCount()):
            ix = self.table.item(r, 0)
            iy = self.table.item(r, 1)
            sx = ix.text().strip() if ix is not None else ""
            sy = iy.text().strip() if iy is not None else ""
            if not sx and not sy:
                continue
            try:
                vx, vy = float(sx), float(sy)
                if not (math.isfinite(vx) and math.isfinite(vy)):
                    raise ValueError
                pts.append((vx, vy))
            except ValueError:
                invalid += 1
        return pts, invalid

    def _update_status(self, valid_count: int, invalid_count: int):
        if valid_count < 2:
            self._status_lbl.setStyleSheet("color: #DC2626; font-size: 11px;")
            self._status_lbl.setText("Need at least 2 valid (X, Y) rows")
        elif invalid_count:
            self._status_lbl.setStyleSheet("color: #D97706; font-size: 11px;")
            self._status_lbl.setText(
                f"{valid_count} points \u00b7 ignored {invalid_count} invalid/incomplete row{'s' if invalid_count != 1 else ''}"
            )
        else:
            self._status_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
            self._status_lbl.setText(f"{valid_count} points \u00b7 Ctrl+C / Ctrl+V Excel compatible")

    def _on_item_changed(self, _item):
        if not self._loading:
            self._sync_to_element()

    def _sync_to_element(self):
        pts, invalid = self._collect_points()
        self._update_status(len(pts), invalid)
        if len(pts) >= 2:
            self.element.points = pts
            self.element.apply()

    def _ok(self):
        pts, invalid = self._collect_points()
        self._update_status(len(pts), invalid)
        if len(pts) < 2:
            return
        self.element.points = pts
        self.element.apply()
        self.accept()

    def reject(self):
        self.element.points = list(self._backup)
        self.element.apply()
        super().reject()


class ElementEditorDialog(QtWidgets.QDialog):
    def __init__(self, element: MarkupElement, parent=None):
        super().__init__(parent)
        self.element = element
        self._backup = element.snapshot()
        self.action: str = "cancel"
        self.reposition_mode: str | None = None
        self._delete_vertex_btn: QtWidgets.QPushButton | None = None

        self.setWindowTitle(f"Edit {element.display_name}")
        self.setMinimumWidth(380)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        is_measure = element.kind in ("measure_v", "measure_h", "measure_d")
        label_group = self._build_label_group(element, is_measure)
        if label_group is not None:
            root.addWidget(label_group)
        pos_group = self._build_position_group(element, is_measure)
        if pos_group is not None:
            root.addWidget(pos_group)
        root.addWidget(self._build_appearance_group(element, is_measure))
        root.addLayout(self._build_footer())

    def _build_label_group(self, element: MarkupElement, is_measure: bool):
        has_label_group = any(
            hasattr(element, attr)
            for attr in ("text", "label_text", "show_delta", "show_dx", "show_label", "show_coords", "show_slope", "decimals", "pct_decimals")
        )
        if not has_label_group:
            return None
        lbl_box = QtWidgets.QGroupBox("Label && Format")
        lbl_lay = QtWidgets.QVBoxLayout(lbl_box)
        lbl_lay.setContentsMargins(10, 8, 10, 8)
        lbl_lay.setSpacing(6)

        if hasattr(element, "text"):
            edit = QtWidgets.QTextEdit()
            edit.setAcceptRichText(False)
            edit.setTabChangesFocus(True)
            edit.setFixedHeight(64)
            edit.setPlainText(element.text)
            if element.kind == "callout":
                edit.setPlaceholderText("Blank = (x, y), or use {x}, {y} (multi-line supported)")
            else:
                edit.setPlaceholderText("Multi-line text supported")
            edit.textChanged.connect(lambda e=edit: self._set("text", e.toPlainText()))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Text"), 0, QtCore.Qt.AlignmentFlag.AlignTop)
            row.addWidget(edit, 1)
            lbl_lay.addLayout(row)
            self._text_edit = edit
        elif hasattr(element, "label_text"):
            edit = QtWidgets.QLineEdit(element.label_text)
            if is_measure:
                edit.setPlaceholderText("Blank = auto, or use {delta}, {pct}, {ref}, {study}")
            else:
                edit.setPlaceholderText("Blank = auto numeric label")
            edit.textChanged.connect(lambda v: self._set("label_text", v))
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Label"))
            row.addWidget(edit, 1)
            lbl_lay.addLayout(row)
            self._text_edit = edit

        if (
            hasattr(element, "show_delta")
            or hasattr(element, "show_dx")
            or hasattr(element, "show_label")
            or hasattr(element, "show_coords")
            or hasattr(element, "show_slope")
        ):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            if hasattr(element, "show_dx"):
                for attr, label in (
                    ("show_dx", "\u0394x"),
                    ("show_dy", "\u0394y"),
                    ("show_dist", "d"),
                    ("show_slope", "m"),
                    ("show_angle", "\u03b8"),
                    ("show_inv_dx", "1/\u0394x"),
                ):
                    chk = QtWidgets.QCheckBox(label)
                    chk.setChecked(bool(getattr(element, attr)))
                    chk.toggled.connect(lambda v, a=attr: self._set(a, v))
                    row.addWidget(chk)
                    setattr(self, f"_{attr}_chk", chk)
            if hasattr(element, "show_delta"):
                d_chk = QtWidgets.QCheckBox("Delta")
                d_chk.setChecked(element.show_delta)
                d_chk.toggled.connect(lambda v: self._set("show_delta", v))
                p_chk = QtWidgets.QCheckBox("%")
                p_chk.setChecked(element.show_pct)
                p_chk.toggled.connect(lambda v: self._set("show_pct", v))
                sym = "\u0394y" if element.orientation == "vertical" else "\u0394x"
                pfx_chk = QtWidgets.QCheckBox(f"{sym}=")
                pfx_chk.setToolTip(f"Show '{sym} = ' prefix")
                pfx_chk.setChecked(element.show_prefix)
                pfx_chk.toggled.connect(lambda v: self._set("show_prefix", v))
                row.addWidget(d_chk)
                row.addWidget(p_chk)
                row.addWidget(pfx_chk)
                self._show_delta_chk = d_chk
                self._show_pct_chk = p_chk
                self._show_prefix_chk = pfx_chk

                def _sync_measure_checks():
                    auto = not (
                        hasattr(self, "_text_edit")
                        and isinstance(self._text_edit, QtWidgets.QLineEdit)
                        and bool(self._text_edit.text().strip())
                    )
                    d_chk.setEnabled(auto)
                    p_chk.setEnabled(auto)
                    pfx_chk.setEnabled(auto and d_chk.isChecked())

                d_chk.toggled.connect(lambda _v: _sync_measure_checks())
                if hasattr(self, "_text_edit") and isinstance(self._text_edit, QtWidgets.QLineEdit):
                    self._text_edit.textChanged.connect(lambda _t: _sync_measure_checks())
                _sync_measure_checks()
            if hasattr(element, "show_label"):
                chk = QtWidgets.QCheckBox("Show numeric label")
                chk.setChecked(element.show_label)
                chk.toggled.connect(lambda v: self._set("show_label", v))
                row.addWidget(chk)
            if hasattr(element, "show_coords"):
                chk = QtWidgets.QCheckBox("Show coordinates")
                chk.setChecked(element.show_coords)
                chk.toggled.connect(lambda v: self._set("show_coords", v))
                row.addWidget(chk)
            if hasattr(element, "show_slope") and element.kind != "measure_d":
                chk = QtWidgets.QCheckBox("Show slope")
                chk.setChecked(element.show_slope)
                chk.toggled.connect(lambda v: self._set("show_slope", v))
                row.addWidget(chk)
                self._show_slope_chk = chk
            row.addStretch(1)
            lbl_lay.addLayout(row)

        if hasattr(element, "decimals") or hasattr(element, "pct_decimals"):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            if hasattr(element, "decimals"):
                spin = QtWidgets.QSpinBox()
                spin.setRange(0, 10)
                spin.setValue(int(element.decimals))
                spin.valueChanged.connect(lambda v: self._set("decimals", int(v)))
                lbl = "Delta dec." if hasattr(element, "pct_decimals") else "Decimals"
                row.addWidget(QtWidgets.QLabel(lbl))
                row.addWidget(spin)
                self._decimals_spin = spin
            if hasattr(element, "pct_decimals"):
                spin = QtWidgets.QSpinBox()
                spin.setRange(0, 10)
                spin.setValue(int(element.pct_decimals))
                spin.valueChanged.connect(lambda v: self._set("pct_decimals", int(v)))
                row.addWidget(QtWidgets.QLabel("Pct dec."))
                row.addWidget(spin)
                self._pct_decimals_spin = spin
            if hasattr(element, "label_side"):
                side_combo = QtWidgets.QComboBox()
                sides = (
                    (("right", "Right"), ("left", "Left"))
                    if element.orientation == "vertical"
                    else (("top", "Top"), ("bottom", "Bottom"))
                )
                for key, label in sides:
                    side_combo.addItem(label, key)
                side_idx = next(
                    (i for i, (k, _l) in enumerate(sides) if k == element.label_side), 0
                )
                side_combo.setCurrentIndex(side_idx)
                side_combo.currentIndexChanged.connect(
                    lambda idx, c=side_combo: self._set("label_side", c.itemData(idx))
                )
                row.addWidget(QtWidgets.QLabel("Side"))
                row.addWidget(side_combo)
                self._label_side_combo = side_combo
            row.addStretch(1)
            lbl_lay.addLayout(row)

        if is_measure and hasattr(element, "box_visible"):
            box_row = QtWidgets.QHBoxLayout()
            box_row.setSpacing(8)
            self._add_box_controls(box_row, element)
            if hasattr(element, "show_pivots"):
                piv_chk = QtWidgets.QCheckBox("Pivots")
                piv_chk.setChecked(bool(element.show_pivots))
                piv_chk.setToolTip("Show dots at reference and study points")
                piv_chk.toggled.connect(lambda v: self._set("show_pivots", v))
                box_row.addWidget(piv_chk)
                self._show_pivots_chk = piv_chk
            box_row.addStretch(1)
            lbl_lay.addLayout(box_row)

        return lbl_box

    def _build_position_group(self, element: MarkupElement, is_measure: bool):
        rep_modes = element.reposition_modes()
        has_coords = (
            element.kind in ("hline", "vline", "hspan", "vspan", "point", "callout", "measure_v", "measure_h", "measure_d")
            or element.kind.startswith("shape_")
        )
        if not (has_coords or rep_modes):
            return None
        pos_box = QtWidgets.QGroupBox("Position")
        pos_lay = QtWidgets.QVBoxLayout(pos_box)
        pos_lay.setContentsMargins(10, 8, 10, 8)
        pos_lay.setSpacing(6)

        if has_coords:
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            if element.kind == "hline":
                grid.addWidget(QtWidgets.QLabel("Y"), 0, 0)
                grid.addWidget(self._make_coord_edit(element.y, lambda v: self._set("y", v)), 0, 1)
                grid.setColumnStretch(1, 1)
            elif element.kind == "vline":
                grid.addWidget(QtWidgets.QLabel("X"), 0, 0)
                grid.addWidget(self._make_coord_edit(element.x, lambda v: self._set("x", v)), 0, 1)
                grid.setColumnStretch(1, 1)
            elif element.kind in ("hspan", "vspan"):
                lbl_prefix = "Y" if element.kind == "hspan" else "X"
                grid.addWidget(QtWidgets.QLabel(f"{lbl_prefix}1"), 0, 0)
                grid.addWidget(self._make_coord_edit(element.v0, lambda v: self._set("v0", v)), 0, 1)
                grid.addWidget(QtWidgets.QLabel(f"{lbl_prefix}2"), 0, 2)
                grid.addWidget(self._make_coord_edit(element.v1, lambda v: self._set("v1", v)), 0, 3)
                grid.setColumnStretch(1, 1)
                grid.setColumnStretch(3, 1)
            elif element.kind.startswith("shape_"):
                if element.shape in ("triangle", "foci_ellipse"):
                    labels = ("F1", "F2", "Pt") if element.shape == "foci_ellipse" else ("V1", "V2", "V3")
                    for vi, (vx, vy) in enumerate(element.vertices):
                        attr = ("p0", "p1", "p2")[vi]
                        grid.addWidget(QtWidgets.QLabel(f"{labels[vi]} X"), vi, 0)
                        grid.addWidget(
                            self._make_coord_edit(vx, lambda v, a=attr: self._set(a, (v, getattr(element, a)[1]))),
                            vi, 1,
                        )
                        grid.addWidget(QtWidgets.QLabel("Y"), vi, 2)
                        grid.addWidget(
                            self._make_coord_edit(vy, lambda v, a=attr: self._set(a, (getattr(element, a)[0], v))),
                            vi, 3,
                        )
                elif element.shape == "square_corners":
                    grid.addWidget(QtWidgets.QLabel("Corner 1 X"), 0, 0)
                    grid.addWidget(self._make_coord_edit(element.p0[0], lambda v: self._set("p0", (v, element.p0[1]))), 0, 1)
                    grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                    grid.addWidget(self._make_coord_edit(element.p0[1], lambda v: self._set("p0", (element.p0[0], v))), 0, 3)
                    grid.addWidget(QtWidgets.QLabel("Side"), 1, 0)
                    grid.addWidget(
                        self._make_coord_edit(
                            element._bounds()[2],
                            lambda v: self._set("p1", (
                                element.p0[0] + (1.0 if element.p1[0] >= element.p0[0] else -1.0) * max(1e-9, abs(v)),
                                element.p0[1] + (1.0 if element.p1[1] >= element.p0[1] else -1.0) * max(1e-9, abs(v)),
                            )),
                        ),
                        1, 1,
                    )
                else:
                    cx, cy = element.center
                    grid.addWidget(QtWidgets.QLabel("Center X"), 0, 0)
                    grid.addWidget(self._make_coord_edit(cx, lambda v: self._set("center", (v, element.center[1]))), 0, 1)
                    grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                    grid.addWidget(self._make_coord_edit(cy, lambda v: self._set("center", (element.center[0], v))), 0, 3)
                    if element.shape == "circle":
                        grid.addWidget(QtWidgets.QLabel("Radius"), 1, 0)
                        grid.addWidget(self._make_coord_edit(element.radius, lambda v: self._set("radius", v)), 1, 1)
                    elif element.shape == "oval":
                        grid.addWidget(QtWidgets.QLabel("Rx"), 1, 0)
                        grid.addWidget(self._make_coord_edit(element.rx, lambda v: self._set("rx", v)), 1, 1)
                        grid.addWidget(QtWidgets.QLabel("Ry"), 1, 2)
                        grid.addWidget(self._make_coord_edit(element.ry, lambda v: self._set("ry", v)), 1, 3)
                    elif element.shape == "square":
                        grid.addWidget(QtWidgets.QLabel("Side"), 1, 0)
                        grid.addWidget(self._make_coord_edit(element.side, lambda v: self._set("side", v)), 1, 1)
                    else:
                        grid.addWidget(QtWidgets.QLabel("Width"), 1, 0)
                        grid.addWidget(self._make_coord_edit(element.rect_width, lambda v: self._set("rect_width", v)), 1, 1)
                        grid.addWidget(QtWidgets.QLabel("Height"), 1, 2)
                        grid.addWidget(self._make_coord_edit(element.rect_height, lambda v: self._set("rect_height", v)), 1, 3)
                grid.setColumnStretch(1, 1)
                grid.setColumnStretch(3, 1)
            elif element.kind == "point":
                grid.addWidget(QtWidgets.QLabel("X"), 0, 0)
                grid.addWidget(self._make_coord_edit(element.x, lambda v: self._set("x", v)), 0, 1)
                grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                grid.addWidget(self._make_coord_edit(element.y, lambda v: self._set("y", v)), 0, 3)
                grid.setColumnStretch(1, 1)
                grid.setColumnStretch(3, 1)
            elif element.kind == "callout":
                grid.addWidget(QtWidgets.QLabel("Anchor X"), 0, 0)
                grid.addWidget(
                    self._make_coord_edit(element.anchor[0], lambda v: self._set("anchor", (v, element.anchor[1]))),
                    0, 1,
                )
                grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                grid.addWidget(
                    self._make_coord_edit(element.anchor[1], lambda v: self._set("anchor", (element.anchor[0], v))),
                    0, 3,
                )
                grid.setColumnStretch(1, 1)
                grid.setColumnStretch(3, 1)
            elif is_measure:
                grid.addWidget(QtWidgets.QLabel("Reference"), 0, 0)
                grid.addWidget(QtWidgets.QLabel("X"), 0, 1)
                grid.addWidget(
                    self._make_coord_edit(element.ref[0], lambda v: self._set("ref", (v, element.ref[1]))),
                    0, 2,
                )
                grid.addWidget(QtWidgets.QLabel("Y"), 0, 3)
                grid.addWidget(
                    self._make_coord_edit(element.ref[1], lambda v: self._set("ref", (element.ref[0], v))),
                    0, 4,
                )
                grid.addWidget(QtWidgets.QLabel("Study"), 1, 0)
                grid.addWidget(QtWidgets.QLabel("X"), 1, 1)
                grid.addWidget(
                    self._make_coord_edit(element.study[0], lambda v: self._set("study", (v, element.study[1]))),
                    1, 2,
                )
                grid.addWidget(QtWidgets.QLabel("Y"), 1, 3)
                grid.addWidget(
                    self._make_coord_edit(element.study[1], lambda v: self._set("study", (element.study[0], v))),
                    1, 4,
                )
                grid.setColumnStretch(2, 1)
                grid.setColumnStretch(4, 1)
            pos_lay.addLayout(grid)

        if rep_modes or element.kind == "polyline":
            btn_row = QtWidgets.QHBoxLayout()
            btn_row.setSpacing(6)
            if element.kind == "polyline":
                tbl_btn = QtWidgets.QPushButton("Coordinates\u2026")
                tbl_btn.clicked.connect(self._open_polyline_table)
                btn_row.addWidget(tbl_btn)
                self._coords_btn = tbl_btn
            for mode_key, label in rep_modes:
                btn = QtWidgets.QPushButton(label)
                if mode_key == "delete_vertex":
                    self._delete_vertex_btn = btn
                    self._sync_delete_vertex_btn()
                btn.clicked.connect(lambda _checked=False, mk=mode_key: self._reposition(mk))
                btn_row.addWidget(btn)
            btn_row.addStretch(1)
            pos_lay.addLayout(btn_row)

        return pos_box

    def _build_appearance_group(self, element: MarkupElement, is_measure: bool):
        app_box = QtWidgets.QGroupBox("Appearance")
        app_grid = QtWidgets.QGridLayout(app_box)
        app_grid.setContentsMargins(10, 8, 10, 8)
        app_grid.setHorizontalSpacing(8)
        app_grid.setVerticalSpacing(6)

        row_idx = 0
        self._color_btn = QtWidgets.QPushButton()
        self._color_btn.clicked.connect(self._pick_color)
        app_grid.addWidget(QtWidgets.QLabel("Border" if element.kind in ("hspan", "vspan") else "Color"), row_idx, 0)
        app_grid.addWidget(self._color_btn, row_idx, 1)
        if element.kind not in ("hspan", "vspan"):
            app_grid.addWidget(QtWidgets.QLabel("Opacity"), row_idx, 2)
            app_grid.addWidget(
                self._make_double_spin(element.alpha, 0.1, 1.0, 2, 0.1, lambda v: self._set("alpha", v)),
                row_idx, 3,
            )
        else:
            app_grid.addWidget(QtWidgets.QLabel("Border W"), row_idx, 2)
            bw_spin = self._make_double_spin(element.linewidth, 0.0, 10.0, 2, 0.25, lambda v: self._set("linewidth", v))
            app_grid.addWidget(bw_spin, row_idx, 3)
            self._span_bw_spin = bw_spin
        row_idx += 1

        swatch_row = QtWidgets.QHBoxLayout()
        swatch_row.setSpacing(4)
        self._color_swatches: list[tuple[str, QtWidgets.QPushButton]] = []
        for hex_code in TAB10_COLORS:
            sw = QtWidgets.QPushButton()
            sw.setFixedSize(20, 18)
            sw.setToolTip(hex_code.upper())
            sw.clicked.connect(lambda _checked=False, hx=hex_code: self._select_color(hx))
            swatch_row.addWidget(sw)
            self._color_swatches.append((hex_code, sw))
        swatch_row.addStretch(1)
        app_grid.addLayout(swatch_row, row_idx, 1, 1, 3)
        self._sync_color_btn()
        row_idx += 1

        if element.kind in ("hspan", "vspan"):
            ls_combo = QtWidgets.QComboBox()
            ls_combo.addItems(LINESTYLES)
            ls_combo.setCurrentText(element.linestyle)
            ls_combo.setEnabled(element.linewidth > 0.0)
            ls_combo.currentTextChanged.connect(lambda v: self._set("linestyle", v))
            self._span_bw_spin.valueChanged.connect(lambda v, c=ls_combo: c.setEnabled(v > 0.0))
            app_grid.addWidget(QtWidgets.QLabel("Style"), row_idx, 0)
            app_grid.addWidget(ls_combo, row_idx, 1)
            self._span_ls_combo = ls_combo
            row_idx += 1
        elif hasattr(element, "linewidth") or hasattr(element, "linestyle"):
            if hasattr(element, "linewidth"):
                lw_min = 0.0 if element.kind in ("hspan", "vspan") else 0.25
                app_grid.addWidget(QtWidgets.QLabel("Width"), row_idx, 0)
                app_grid.addWidget(
                    self._make_double_spin(element.linewidth, lw_min, 10.0, 2, 0.25, lambda v: self._set("linewidth", v)),
                    row_idx, 1,
                )
            if hasattr(element, "linestyle"):
                combo = QtWidgets.QComboBox()
                combo.addItems(LINESTYLES)
                combo.setCurrentText(element.linestyle)
                combo.currentTextChanged.connect(lambda v: self._set("linestyle", v))
                app_grid.addWidget(QtWidgets.QLabel("Style"), row_idx, 2)
                app_grid.addWidget(combo, row_idx, 3)
            row_idx += 1

        if hasattr(element, "marker") or hasattr(element, "markersize"):
            if hasattr(element, "marker"):
                combo = QtWidgets.QComboBox()
                combo.addItems(MARKERS)
                combo.setCurrentText(element.marker)
                combo.currentTextChanged.connect(lambda v: self._set("marker", v))
                app_grid.addWidget(QtWidgets.QLabel("Marker"), row_idx, 0)
                app_grid.addWidget(combo, row_idx, 1)
            if hasattr(element, "markersize"):
                app_grid.addWidget(QtWidgets.QLabel("Size"), row_idx, 2)
                app_grid.addWidget(
                    self._make_double_spin(element.markersize, 1.0, 24.0, 1, 0.5, lambda v: self._set("markersize", v)),
                    row_idx, 3,
                )
            row_idx += 1
            if hasattr(element, "closed"):
                chk = QtWidgets.QCheckBox("Closed polygon")
                chk.setChecked(element.closed)
                chk.toggled.connect(lambda v: self._set("closed", v))
                app_grid.addWidget(chk, row_idx, 0, 1, 4)
                self._closed_chk = chk
                row_idx += 1

        if hasattr(element, "fill_enabled"):
            fill_row = QtWidgets.QHBoxLayout()
            fill_row.setSpacing(6)
            pattern_row = QtWidgets.QHBoxLayout()
            pattern_row.setSpacing(6)
            self._add_fill_controls(
                fill_row, pattern_row, element, closed_chk=getattr(self, "_closed_chk", None)
            )
            fill_row.addStretch(1)
            pattern_row.addStretch(1)
            app_grid.addLayout(fill_row, row_idx, 0, 1, 4)
            row_idx += 1
            app_grid.addLayout(pattern_row, row_idx, 0, 1, 4)
            row_idx += 1

        show_box_here = hasattr(element, "box_visible") and not is_measure
        if hasattr(element, "fontsize") or hasattr(element, "arrowstyle") or show_box_here:
            if hasattr(element, "fontsize"):
                app_grid.addWidget(QtWidgets.QLabel("Font size"), row_idx, 0)
                app_grid.addWidget(
                    self._make_double_spin(element.fontsize, 6.0, 36.0, 1, 0.5, lambda v: self._set("fontsize", v)),
                    row_idx, 1,
                )
            if hasattr(element, "rotation"):
                rot_spin = self._make_double_spin(
                    element.rotation, -360.0, 360.0, 1, 15.0, lambda v: self._set("rotation", v)
                )
                rot_spin.setSuffix("\u00b0")
                app_grid.addWidget(QtWidgets.QLabel("Rotation"), row_idx, 2)
                app_grid.addWidget(rot_spin, row_idx, 3)
                self._rotation_spin = rot_spin
                show_box_here = False
            elif hasattr(element, "arrowstyle"):
                combo = QtWidgets.QComboBox()
                combo.addItems(ARROWSTYLES)
                combo.setCurrentText(element.arrowstyle)
                combo.currentTextChanged.connect(lambda v: self._set("arrowstyle", v))
                app_grid.addWidget(QtWidgets.QLabel("Arrow"), row_idx, 2)
                app_grid.addWidget(combo, row_idx, 3)
            elif show_box_here:
                box_row = QtWidgets.QHBoxLayout()
                box_row.setSpacing(8)
                self._add_box_controls(box_row, element)
                box_row.addStretch(1)
                app_grid.addLayout(box_row, row_idx, 2, 1, 2)
                show_box_here = False
            row_idx += 1
            if hasattr(element, "rotation") and hasattr(element, "box_visible"):
                box_row = QtWidgets.QHBoxLayout()
                box_row.setSpacing(8)
                self._add_box_controls(box_row, element)
                box_row.addStretch(1)
                app_grid.addLayout(box_row, row_idx, 0, 1, 4)
                row_idx += 1
            if show_box_here:
                box_row = QtWidgets.QHBoxLayout()
                box_row.setSpacing(8)
                self._add_box_controls(box_row, element)
                if hasattr(element, "show_point"):
                    pt_chk = QtWidgets.QCheckBox("Anchor point")
                    pt_chk.setChecked(element.show_point)
                    pt_chk.toggled.connect(lambda v: self._set("show_point", v))
                    box_row.addWidget(pt_chk)
                    self._show_point_chk = pt_chk
                box_row.addStretch(1)
                app_grid.addLayout(box_row, row_idx, 0, 1, 4)
                row_idx += 1

        app_grid.setColumnStretch(1, 1)
        app_grid.setColumnStretch(3, 1)
        return app_box

    def _build_footer(self):
        footer = QtWidgets.QHBoxLayout()
        footer.setSpacing(6)
        del_btn = QtWidgets.QPushButton("Delete")
        del_btn.setStyleSheet(
            "QPushButton { color: #DC2626; border: 1px solid #FCA5A5; "
            "border-radius: 4px; padding: 4px 12px; font-weight: 600; } "
            "QPushButton:hover { background-color: #FEF2F2; }"
        )
        del_btn.clicked.connect(self._delete)
        footer.addWidget(del_btn)
        footer.addStretch(1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
            | QtWidgets.QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        return footer

    def _sync_delete_vertex_btn(self):
        if self._delete_vertex_btn is None:
            return
        can_delete = len(self.element.points) > 2
        self._delete_vertex_btn.setEnabled(can_delete)
        self._delete_vertex_btn.setToolTip("" if can_delete else "Polyline needs at least 2 vertices")

    @staticmethod
    def _make_coord_edit(value, on_change):
        edit = QtWidgets.QLineEdit(_fmt_coord(value))

        def _on_edited(text):
            try:
                val = float(text.strip())
                if not math.isfinite(val):
                    raise ValueError
            except ValueError:
                edit.setStyleSheet("border: 1px solid #DC2626;")
                return
            edit.setStyleSheet("")
            on_change(val)

        edit.textEdited.connect(_on_edited)
        return edit

    def _add_box_controls(self, layout: QtWidgets.QHBoxLayout, element: MarkupElement):
        chk = QtWidgets.QCheckBox("Background box")
        chk.setChecked(element.box_visible)
        chk.toggled.connect(lambda v: self._set("box_visible", v))
        layout.addWidget(chk)
        self._box_chk = chk
        if hasattr(element, "box_outline"):
            out_chk = QtWidgets.QCheckBox("Outline")
            out_chk.setChecked(element.box_outline)
            out_chk.setEnabled(bool(element.box_visible))
            out_chk.toggled.connect(lambda v: self._set("box_outline", v))
            chk.toggled.connect(out_chk.setEnabled)
            layout.addWidget(out_chk)
            self._outline_chk = out_chk
            if hasattr(element, "box_linewidth"):
                lw_spin = self._make_double_spin(
                    element.box_linewidth, 0.25, 5.0, 2, 0.25, lambda v: self._set("box_linewidth", v)
                )
                lw_spin.setToolTip("Box outline width")
                lw_spin.setEnabled(bool(element.box_visible and element.box_outline))
                chk.toggled.connect(lambda v, s=lw_spin, oc=out_chk: s.setEnabled(bool(v and oc.isChecked())))
                out_chk.toggled.connect(lambda v, s=lw_spin, c=chk: s.setEnabled(bool(v and c.isChecked())))
                layout.addWidget(lw_spin)
                self._outline_width_spin = lw_spin
        if hasattr(element, "box_shape"):
            shape_combo = QtWidgets.QComboBox()
            for key, label in BOX_SHAPES:
                shape_combo.addItem(label, key)
            cur_idx = next(
                (i for i, (k, _l) in enumerate(BOX_SHAPES) if k == element.box_shape),
                0,
            )
            shape_combo.setCurrentIndex(cur_idx)
            shape_combo.setEnabled(bool(element.box_visible))
            shape_combo.currentIndexChanged.connect(
                lambda idx, c=shape_combo: self._set("box_shape", c.itemData(idx))
            )
            chk.toggled.connect(shape_combo.setEnabled)
            layout.addWidget(shape_combo)
            self._box_shape_combo = shape_combo

    def _add_fill_controls(
        self,
        fill_layout: QtWidgets.QHBoxLayout,
        pattern_layout: QtWidgets.QHBoxLayout,
        element: MarkupElement,
        closed_chk=None,
    ):
        fill_chk = QtWidgets.QCheckBox("Fill")
        fill_chk.setChecked(bool(element.fill_enabled))
        fill_chk.toggled.connect(lambda v: self._set("fill_enabled", v))
        fill_layout.addWidget(fill_chk)
        self._fill_chk = fill_chk

        fc_btn = QtWidgets.QPushButton()
        fc_btn.setFixedWidth(68)
        fc_btn.setToolTip("Fill color")

        def _sync_fc():
            hx = element.fill_color or element.color
            c = QtGui.QColor(hx)
            lum = color_luminance((c.redF(), c.greenF(), c.blueF(), 1.0))
            fg = "#0F172A" if lum > 0.45 else "#FFFFFF"
            fc_btn.setText(hx.upper())
            fc_btn.setStyleSheet(
                f"background-color: {hx}; color: {fg}; border-radius: 3px; padding: 2px 6px; font-size: 11px;"
            )

        def _pick_fc():
            for i, hex_code in enumerate(TAB10_COLORS):
                QtWidgets.QColorDialog.setCustomColor(i, QtGui.QColor(hex_code))
            chosen = QtWidgets.QColorDialog.getColor(
                QtGui.QColor(element.fill_color or element.color), self, "Choose fill color"
            )
            if chosen.isValid():
                self._set("fill_color", chosen.name())
                _sync_fc()

        fc_btn.clicked.connect(_pick_fc)
        _sync_fc()
        self._sync_fill_color_btn = _sync_fc
        fill_layout.addWidget(fc_btn)
        self._fill_color_btn = fc_btn

        alpha_spin = self._make_double_spin(
            element.fill_alpha, 0.05, 1.0, 2, 0.05, lambda v: self._set("fill_alpha", v)
        )
        alpha_spin.setToolTip("Fill opacity")
        fill_layout.addWidget(QtWidgets.QLabel("\u03b1"))
        fill_layout.addWidget(alpha_spin)
        self._fill_alpha_spin = alpha_spin

        hatch_combo = QtWidgets.QComboBox()
        for key, label in HATCH_PATTERNS:
            hatch_combo.addItem(label, key)
        cur_idx = next((i for i, (k, _l) in enumerate(HATCH_PATTERNS) if k == element.hatch), 0)
        hatch_combo.setCurrentIndex(cur_idx)
        hatch_combo.setToolTip("Fill pattern")
        hatch_combo.currentIndexChanged.connect(
            lambda idx, c=hatch_combo: self._set("hatch", c.itemData(idx))
        )
        pattern_layout.addWidget(QtWidgets.QLabel("Pattern"))
        pattern_layout.addWidget(hatch_combo)
        self._fill_hatch_combo = hatch_combo

        density_spin = QtWidgets.QSpinBox()
        density_spin.setRange(1, 6)
        density_spin.setValue(int(element.hatch_density))
        density_spin.setToolTip("Pattern density (1 = sparse, 6 = dense)")
        density_spin.valueChanged.connect(lambda v: self._set("hatch_density", int(v)))
        pattern_layout.addWidget(QtWidgets.QLabel("Density"))
        pattern_layout.addWidget(density_spin)
        self._fill_density_spin = density_spin

        def _sync_enabled():
            can_fill = closed_chk.isChecked() if closed_chk is not None else True
            fill_chk.setEnabled(can_fill)
            active = can_fill and fill_chk.isChecked()
            fc_btn.setEnabled(active)
            alpha_spin.setEnabled(active)
            hatch_combo.setEnabled(active)
            density_spin.setEnabled(active and bool(hatch_combo.currentData()))

        fill_chk.toggled.connect(lambda _v: _sync_enabled())
        hatch_combo.currentIndexChanged.connect(lambda _i: _sync_enabled())
        if closed_chk is not None:
            closed_chk.toggled.connect(lambda _v: _sync_enabled())
        _sync_enabled()

    @staticmethod
    def _make_double_spin(value, lo, hi, decimals, step, on_change):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(float(value))
        spin.valueChanged.connect(lambda v: on_change(float(v)))
        return spin

    def _select_color(self, hex_code: str):
        self._set("color", hex_code)
        self._sync_color_btn()
        sync_fc = getattr(self, "_sync_fill_color_btn", None)
        if sync_fc is not None:
            sync_fc()

    def _sync_color_btn(self):
        c = QtGui.QColor(self.element.color)
        lum = color_luminance((c.redF(), c.greenF(), c.blueF(), 1.0))
        fg = "#0F172A" if lum > 0.45 else "#FFFFFF"
        self._color_btn.setText(self.element.color.upper())
        self._color_btn.setStyleSheet(
            f"background-color: {self.element.color}; color: {fg}; "
            "border-radius: 4px; padding: 3px 10px; font-weight: 600;"
        )
        cur_hex = self.element.color.lower()
        for hex_code, sw in getattr(self, "_color_swatches", ()):
            sc = QtGui.QColor(hex_code)
            if hex_code.lower() == cur_hex:
                sw_lum = color_luminance((sc.redF(), sc.greenF(), sc.blueF(), 1.0))
                border = "#0F172A" if sw_lum > 0.45 else "#FFFFFF"
                sw.setStyleSheet(
                    f"background-color: {hex_code}; border: 2px solid {border}; border-radius: 3px;"
                )
            else:
                sw.setStyleSheet(
                    f"background-color: {hex_code}; border: 1px solid #94A3B8; border-radius: 3px;"
                )

    def _pick_color(self):
        for i, hex_code in enumerate(TAB10_COLORS):
            QtWidgets.QColorDialog.setCustomColor(i, QtGui.QColor(hex_code))
        chosen = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self.element.color), self, "Choose color"
        )
        if chosen.isValid():
            self._select_color(chosen.name())

    def _set(self, field: str, value):
        setattr(self.element, field, value)
        self.element.apply()

    def _open_polyline_table(self):
        dlg = PolylinePointsDialog(self.element, parent=self)
        dlg.exec()
        self._sync_delete_vertex_btn()

    def _reposition(self, mode_key: str):
        self.action = "reposition"
        self.reposition_mode = mode_key
        self.accept()

    def _delete(self):
        self.action = "delete"
        self.accept()

    def _ok(self):
        self.action = "ok"
        self.accept()

    def reject(self):
        self.element.restore(self._backup)
        self.element.apply()
        self.action = "cancel"
        super().reject()
