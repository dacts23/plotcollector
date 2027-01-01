from __future__ import annotations

from contextlib import contextmanager
import math

from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets

from .elements import (
    ARROWSTYLES,
    BOX_SHAPES,
    LINESTYLES,
    MARKERS,
    MEASURE_DISPLAY_MODES,
    TAB10_COLORS,
    MarkupElement,
)
from .spatial import color_luminance


def _is_header_row(row: list[str]) -> bool:
    cells = row[:2] if len(row) >= 2 else row[:1]
    return bool(cells) and all(c[:1].isalpha() for c in cells)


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

        is_measure = element.kind in ("measure_v", "measure_h")

        # --- Group 1: Label & Format ---
        has_label_group = any(
            hasattr(element, attr)
            for attr in ("text", "label_text", "display_mode", "show_label", "show_coords", "decimals", "pct_decimals")
        )
        if has_label_group:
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

            # Display mode + toggles row
            if hasattr(element, "display_mode") or hasattr(element, "show_label") or hasattr(element, "show_coords"):
                row = QtWidgets.QHBoxLayout()
                row.setSpacing(10)
                if hasattr(element, "display_mode"):
                    combo = QtWidgets.QComboBox()
                    for key, label in MEASURE_DISPLAY_MODES:
                        combo.addItem(label, key)
                    cur_idx = next(
                        (i for i, (k, _l) in enumerate(MEASURE_DISPLAY_MODES) if k == element.display_mode),
                        0,
                    )
                    combo.setCurrentIndex(cur_idx)
                    combo.currentIndexChanged.connect(
                        lambda idx, c=combo: self._set("display_mode", c.itemData(idx))
                    )
                    row.addWidget(QtWidgets.QLabel("Display"))
                    row.addWidget(combo, 1)
                    self._display_combo = combo
                    if hasattr(self, "_text_edit") and isinstance(self._text_edit, QtWidgets.QLineEdit):
                        self._display_combo.setEnabled(not bool(self._text_edit.text().strip()))
                        self._text_edit.textChanged.connect(
                            lambda t, c=combo: c.setEnabled(not bool(t.strip()))
                        )
                    if hasattr(element, "box_visible"):
                        self._add_box_controls(row, element)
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
                row.addStretch(1)
                lbl_lay.addLayout(row)

            # Decimal places row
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
                row.addStretch(1)
                lbl_lay.addLayout(row)

            root.addWidget(lbl_box)

        # --- Group 2: Position ---
        rep_modes = element.reposition_modes()
        has_coords = element.kind in ("hline", "vline", "point", "callout", "measure_v", "measure_h")
        if has_coords or rep_modes:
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
                    grid.addWidget(
                        self._make_double_spin(element.y, -1e12, 1e12, 6, 0.1, lambda v: self._set("y", v)),
                        0,
                        1,
                    )
                    grid.setColumnStretch(1, 1)
                elif element.kind == "vline":
                    grid.addWidget(QtWidgets.QLabel("X"), 0, 0)
                    grid.addWidget(
                        self._make_double_spin(element.x, -1e12, 1e12, 6, 0.1, lambda v: self._set("x", v)),
                        0,
                        1,
                    )
                    grid.setColumnStretch(1, 1)
                elif element.kind == "point":
                    grid.addWidget(QtWidgets.QLabel("X"), 0, 0)
                    grid.addWidget(
                        self._make_double_spin(element.x, -1e12, 1e12, 6, 0.1, lambda v: self._set("x", v)),
                        0,
                        1,
                    )
                    grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                    grid.addWidget(
                        self._make_double_spin(element.y, -1e12, 1e12, 6, 0.1, lambda v: self._set("y", v)),
                        0,
                        3,
                    )
                    grid.setColumnStretch(1, 1)
                    grid.setColumnStretch(3, 1)
                elif element.kind == "callout":
                    grid.addWidget(QtWidgets.QLabel("Anchor X"), 0, 0)
                    grid.addWidget(
                        self._make_double_spin(
                            element.anchor[0],
                            -1e12,
                            1e12,
                            6,
                            0.1,
                            lambda v: self._set("anchor", (v, element.anchor[1])),
                        ),
                        0,
                        1,
                    )
                    grid.addWidget(QtWidgets.QLabel("Y"), 0, 2)
                    grid.addWidget(
                        self._make_double_spin(
                            element.anchor[1],
                            -1e12,
                            1e12,
                            6,
                            0.1,
                            lambda v: self._set("anchor", (element.anchor[0], v)),
                        ),
                        0,
                        3,
                    )
                    grid.setColumnStretch(1, 1)
                    grid.setColumnStretch(3, 1)
                elif is_measure:
                    grid.addWidget(QtWidgets.QLabel("Reference"), 0, 0)
                    grid.addWidget(QtWidgets.QLabel("X"), 0, 1)
                    grid.addWidget(
                        self._make_double_spin(
                            element.ref[0], -1e12, 1e12, 6, 0.1, lambda v: self._set("ref", (v, element.ref[1]))
                        ),
                        0,
                        2,
                    )
                    grid.addWidget(QtWidgets.QLabel("Y"), 0, 3)
                    grid.addWidget(
                        self._make_double_spin(
                            element.ref[1], -1e12, 1e12, 6, 0.1, lambda v: self._set("ref", (element.ref[0], v))
                        ),
                        0,
                        4,
                    )
                    grid.addWidget(QtWidgets.QLabel("Study"), 1, 0)
                    grid.addWidget(QtWidgets.QLabel("X"), 1, 1)
                    grid.addWidget(
                        self._make_double_spin(
                            element.study[0],
                            -1e12,
                            1e12,
                            6,
                            0.1,
                            lambda v: self._set("study", (v, element.study[1])),
                        ),
                        1,
                        2,
                    )
                    grid.addWidget(QtWidgets.QLabel("Y"), 1, 3)
                    grid.addWidget(
                        self._make_double_spin(
                            element.study[1],
                            -1e12,
                            1e12,
                            6,
                            0.1,
                            lambda v: self._set("study", (element.study[0], v)),
                        ),
                        1,
                        4,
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
                        btn.setEnabled(len(element.points) > 2)
                        btn.setToolTip("Polyline needs at least 2 vertices")
                    btn.clicked.connect(lambda _checked=False, mk=mode_key: self._reposition(mk))
                    btn_row.addWidget(btn)
                btn_row.addStretch(1)
                pos_lay.addLayout(btn_row)

            root.addWidget(pos_box)

        # --- Group 3: Appearance ---
        app_box = QtWidgets.QGroupBox("Appearance")
        app_grid = QtWidgets.QGridLayout(app_box)
        app_grid.setContentsMargins(10, 8, 10, 8)
        app_grid.setHorizontalSpacing(8)
        app_grid.setVerticalSpacing(6)

        row_idx = 0
        self._color_btn = QtWidgets.QPushButton()
        self._color_btn.clicked.connect(self._pick_color)
        app_grid.addWidget(QtWidgets.QLabel("Color"), row_idx, 0)
        app_grid.addWidget(self._color_btn, row_idx, 1)
        app_grid.addWidget(QtWidgets.QLabel("Opacity"), row_idx, 2)
        app_grid.addWidget(
            self._make_double_spin(element.alpha, 0.1, 1.0, 2, 0.1, lambda v: self._set("alpha", v)),
            row_idx,
            3,
        )
        row_idx += 1

        # Quick tab10 palette swatches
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

        if hasattr(element, "linewidth") or hasattr(element, "linestyle"):
            if hasattr(element, "linewidth"):
                app_grid.addWidget(QtWidgets.QLabel("Width"), row_idx, 0)
                app_grid.addWidget(
                    self._make_double_spin(element.linewidth, 0.25, 10.0, 2, 0.25, lambda v: self._set("linewidth", v)),
                    row_idx,
                    1,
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
                    row_idx,
                    3,
                )
            row_idx += 1
            if hasattr(element, "closed"):
                chk = QtWidgets.QCheckBox("Closed polygon")
                chk.setChecked(element.closed)
                chk.toggled.connect(lambda v: self._set("closed", v))
                app_grid.addWidget(chk, row_idx, 0, 1, 4)
                row_idx += 1

        # Typography / arrow / box (for non-measurements where box_visible is not in Label & Format)
        show_box_here = hasattr(element, "box_visible") and not is_measure
        if hasattr(element, "fontsize") or hasattr(element, "arrowstyle") or show_box_here:
            if hasattr(element, "fontsize"):
                app_grid.addWidget(QtWidgets.QLabel("Font size"), row_idx, 0)
                app_grid.addWidget(
                    self._make_double_spin(element.fontsize, 6.0, 36.0, 1, 0.5, lambda v: self._set("fontsize", v)),
                    row_idx,
                    1,
                )
            if hasattr(element, "arrowstyle"):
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
            if show_box_here:
                box_row = QtWidgets.QHBoxLayout()
                box_row.setSpacing(8)
                self._add_box_controls(box_row, element)
                box_row.addStretch(1)
                app_grid.addLayout(box_row, row_idx, 0, 1, 4)
                row_idx += 1

        app_grid.setColumnStretch(1, 1)
        app_grid.setColumnStretch(3, 1)
        root.addWidget(app_box)

        # --- Footer: Delete (left) | Cancel / OK (right) ---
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
        root.addLayout(footer)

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
        if self._delete_vertex_btn is not None:
            self._delete_vertex_btn.setEnabled(len(self.element.points) > 2)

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
