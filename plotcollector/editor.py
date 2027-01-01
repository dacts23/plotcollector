from matplotlib.backends.qt_compat import QtGui, QtWidgets

from .elements import (
    ARROWSTYLES,
    LINESTYLES,
    MARKERS,
    MEASURE_DISPLAY_MODES,
    MarkupElement,
)
from .spatial import color_luminance


class ElementEditorDialog(QtWidgets.QDialog):
    def __init__(self, element: MarkupElement, parent=None):
        super().__init__(parent)
        self.element = element
        self._backup = element.snapshot()
        self.action: str = "cancel"
        self.reposition_mode: str | None = None

        self.setWindowTitle(f"Edit {element.display_name}")
        self.setMinimumWidth(320)

        root = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        root.addLayout(form)

        # Text / label
        if hasattr(element, "text"):
            edit = QtWidgets.QLineEdit(element.text)
            if element.kind == "callout":
                edit.setPlaceholderText("Blank = (x, y), or use {x}, {y}")
            edit.textChanged.connect(lambda v: self._set("text", v))
            form.addRow("Text", edit)
            self._text_edit = edit
        elif hasattr(element, "label_text"):
            edit = QtWidgets.QLineEdit(element.label_text)
            if element.kind in ("measure_v", "measure_h"):
                edit.setPlaceholderText("Blank = auto, or use {delta}, {pct}, {ref}, {study}")
            else:
                edit.setPlaceholderText("Blank = auto numeric label")
            edit.textChanged.connect(lambda v: self._set("label_text", v))
            form.addRow("Label text", edit)
            self._text_edit = edit

        # Measurement display mode (both / delta / pct)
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
            form.addRow("Display", combo)
            self._display_combo = combo
            if hasattr(self, "_text_edit"):
                self._display_combo.setEnabled(not bool(self._text_edit.text().strip()))
                self._text_edit.textChanged.connect(
                    lambda t, c=combo: c.setEnabled(not bool(t.strip()))
                )

        # Show label / coords toggle
        if hasattr(element, "show_label"):
            chk = QtWidgets.QCheckBox("Show numeric label")
            chk.setChecked(element.show_label)
            chk.toggled.connect(lambda v: self._set("show_label", v))
            form.addRow("", chk)
        if hasattr(element, "show_coords"):
            chk = QtWidgets.QCheckBox("Show coordinates")
            chk.setChecked(element.show_coords)
            chk.toggled.connect(lambda v: self._set("show_coords", v))
            form.addRow("", chk)

        # Decimal places
        if hasattr(element, "decimals"):
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, 10)
            spin.setValue(int(element.decimals))
            spin.valueChanged.connect(lambda v: self._set("decimals", int(v)))
            lbl = "Delta decimals" if hasattr(element, "pct_decimals") else "Decimal places"
            form.addRow(lbl, spin)
            self._decimals_spin = spin
        if hasattr(element, "pct_decimals"):
            spin = QtWidgets.QSpinBox()
            spin.setRange(0, 10)
            spin.setValue(int(element.pct_decimals))
            spin.valueChanged.connect(lambda v: self._set("pct_decimals", int(v)))
            form.addRow("Percent decimals", spin)
            self._pct_decimals_spin = spin

        # Exact numeric coordinate fields
        if element.kind == "hline":
            form.addRow("Y value", self._make_double_spin(element.y, -1e12, 1e12, 6, 0.1, lambda v: self._set("y", v)))
        elif element.kind == "vline":
            form.addRow("X value", self._make_double_spin(element.x, -1e12, 1e12, 6, 0.1, lambda v: self._set("x", v)))
        elif element.kind == "point":
            form.addRow("X", self._make_double_spin(element.x, -1e12, 1e12, 6, 0.1, lambda v: self._set("x", v)))
            form.addRow("Y", self._make_double_spin(element.y, -1e12, 1e12, 6, 0.1, lambda v: self._set("y", v)))
        elif element.kind == "callout":
            form.addRow(
                "Anchor X",
                self._make_double_spin(
                    element.anchor[0],
                    -1e12,
                    1e12,
                    6,
                    0.1,
                    lambda v: self._set("anchor", (v, element.anchor[1])),
                ),
            )
            form.addRow(
                "Anchor Y",
                self._make_double_spin(
                    element.anchor[1],
                    -1e12,
                    1e12,
                    6,
                    0.1,
                    lambda v: self._set("anchor", (element.anchor[0], v)),
                ),
            )

        elif element.kind in ("measure_v", "measure_h"):
            form.addRow(
                "Ref X",
                self._make_double_spin(
                    element.ref[0], -1e12, 1e12, 6, 0.1, lambda v: self._set("ref", (v, element.ref[1]))
                ),
            )
            form.addRow(
                "Ref Y",
                self._make_double_spin(
                    element.ref[1], -1e12, 1e12, 6, 0.1, lambda v: self._set("ref", (element.ref[0], v))
                ),
            )
            form.addRow(
                "Study X",
                self._make_double_spin(
                    element.study[0],
                    -1e12,
                    1e12,
                    6,
                    0.1,
                    lambda v: self._set("study", (v, element.study[1])),
                ),
            )
            form.addRow(
                "Study Y",
                self._make_double_spin(
                    element.study[1],
                    -1e12,
                    1e12,
                    6,
                    0.1,
                    lambda v: self._set("study", (element.study[0], v)),
                ),
            )

        # Color picker
        self._color_btn = QtWidgets.QPushButton()
        self._sync_color_btn()
        self._color_btn.clicked.connect(self._pick_color)
        form.addRow("Color", self._color_btn)

        # Line properties
        if hasattr(element, "linewidth"):
            form.addRow(
                "Line width",
                self._make_double_spin(element.linewidth, 0.5, 10.0, 2, 0.25, lambda v: self._set("linewidth", v)),
            )
        if hasattr(element, "linestyle"):
            combo = QtWidgets.QComboBox()
            combo.addItems(LINESTYLES)
            combo.setCurrentText(element.linestyle)
            combo.currentTextChanged.connect(lambda v: self._set("linestyle", v))
            form.addRow("Line style", combo)

        # Marker properties
        if hasattr(element, "marker"):
            combo = QtWidgets.QComboBox()
            combo.addItems(MARKERS)
            combo.setCurrentText(element.marker)
            combo.currentTextChanged.connect(lambda v: self._set("marker", v))
            form.addRow("Marker", combo)
        if hasattr(element, "markersize"):
            form.addRow(
                "Marker size",
                self._make_double_spin(element.markersize, 1.0, 24.0, 1, 0.5, lambda v: self._set("markersize", v)),
            )
        if hasattr(element, "closed"):
            chk = QtWidgets.QCheckBox("Closed polygon")
            chk.setChecked(element.closed)
            chk.toggled.connect(lambda v: self._set("closed", v))
            form.addRow("", chk)

        # Typography / box / arrow
        if hasattr(element, "fontsize"):
            form.addRow(
                "Font size",
                self._make_double_spin(element.fontsize, 6.0, 36.0, 1, 0.5, lambda v: self._set("fontsize", v)),
            )
        if hasattr(element, "box_visible"):
            chk = QtWidgets.QCheckBox("Background box")
            chk.setChecked(element.box_visible)
            chk.toggled.connect(lambda v: self._set("box_visible", v))
            form.addRow("", chk)
        if hasattr(element, "arrowstyle"):
            combo = QtWidgets.QComboBox()
            combo.addItems(ARROWSTYLES)
            combo.setCurrentText(element.arrowstyle)
            combo.currentTextChanged.connect(lambda v: self._set("arrowstyle", v))
            form.addRow("Arrow style", combo)

        # Opacity
        form.addRow(
            "Opacity",
            self._make_double_spin(element.alpha, 0.1, 1.0, 2, 0.1, lambda v: self._set("alpha", v)),
        )

        # Action row: reposition + delete
        action_row = QtWidgets.QHBoxLayout()
        for mode_key, label in element.reposition_modes():
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda _checked=False, mk=mode_key: self._reposition(mk))
            action_row.addWidget(btn)
        action_row.addStretch(1)
        del_btn = QtWidgets.QPushButton("Delete")
        del_btn.clicked.connect(self._delete)
        action_row.addWidget(del_btn)
        root.addLayout(action_row)

        # OK / Cancel
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    @staticmethod
    def _make_double_spin(value, lo, hi, decimals, step, on_change):
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(float(value))
        spin.valueChanged.connect(lambda v: on_change(float(v)))
        return spin

    def _sync_color_btn(self):
        c = QtGui.QColor(self.element.color)
        lum = color_luminance((c.redF(), c.greenF(), c.blueF(), 1.0))
        fg = "#0F172A" if lum > 0.45 else "#FFFFFF"
        self._color_btn.setText(self.element.color.upper())
        self._color_btn.setStyleSheet(
            f"background-color: {self.element.color}; color: {fg}; "
            "border-radius: 4px; padding: 3px 10px; font-weight: 600;"
        )

    def _pick_color(self):
        chosen = QtWidgets.QColorDialog.getColor(
            QtGui.QColor(self.element.color), self, "Choose color"
        )
        if chosen.isValid():
            self._set("color", chosen.name())
            self._sync_color_btn()

    def _set(self, field: str, value):
        setattr(self.element, field, value)
        self.element.apply()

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
