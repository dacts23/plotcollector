import gc
import os
import tempfile
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QT_API"] = "pyside6"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from plotcollector import plotcollector as pc
from plotcollector.editor import ElementEditorDialog
from plotcollector.elements import MeasurementElement, data_to_qt
from plotcollector.snap import find_snap


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def clean_pyplot():
    plt.close("all")
    yield
    plt.close("all")


def _make_viewer(qapp, xlim=(0, 10), ylim=(0, 10), autoscale=False):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], color="#0F172A")
    if not autoscale:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()
    return viewer, canvas, ax


def _qt_pt(ax, x, y, canvas):
    pt = data_to_qt(ax, x, y, float(canvas.height()), float(canvas.device_pixel_ratio))
    assert pt is not None
    return QtCore.QPointF(pt[0], pt[1])


def _send_key(widget, key):
    ev = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, QtCore.Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(widget, ev)


def test_three_click_vertical_measurement_positive_negative_and_zero_ref(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # Positive delta: ref=(2, 4), study=(6, 5), bar_x=8 -> Δy = +1.000\n+25.00%
    ctrl.start_tool("measure_v")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 4.0, canvas))
    assert ctrl.mode == "measure_v"
    ctrl.on_left_click(_qt_pt(ax, 6.0, 5.0, canvas))
    assert ctrl.mode == "measure_v"
    ctrl.on_left_click(_qt_pt(ax, 8.0, 4.5, canvas))
    assert ctrl.mode is None
    m = ctrl.store.elements[-1]
    assert isinstance(m, MeasurementElement)
    assert m.orientation == "vertical"
    assert m.delta() == pytest.approx(1.0, abs=1e-5)
    assert m.pct_delta() == pytest.approx(25.0, abs=1e-3)
    assert m.box_visible is True
    assert m.box_outline is False
    lbl = m.artists[-1]
    assert lbl.get_bbox_patch() is not None
    assert lbl.get_bbox_patch().get_linewidth() == pytest.approx(0.0)
    assert lbl.get_ha() == "left"
    assert lbl.get_va() == "center"
    assert lbl._multialignment == "left"
    assert lbl.get_fontsize() == pytest.approx(8.0)
    assert lbl.get_fontfamily() == ["monospace"]
    assert m.formatted_text() == "+1.000\n+25.00%"
    assert lbl.get_text() == "+1.000\n+25.00%"
    line1, line2 = m.formatted_text().splitlines()
    assert line1.index("+") == line2.index("+")

    # Negative delta: ref=(2, 8), study=(6, 6), bar_x=8 -> Δy = -2.000\n     -25.00%
    m_neg = MeasurementElement(ax, "vertical", (2.0, 8.0), (6.0, 6.0), 8.0)
    assert m_neg.delta() == pytest.approx(-2.0)
    assert m_neg.pct_delta() == pytest.approx(-25.0)
    assert m_neg.formatted_text() == "-2.000\n-25.00%"
    n1, n2 = m_neg.formatted_text().splitlines()
    assert n1.index("-") == n2.index("-")

    # Zero reference: no division by zero
    m_zero = MeasurementElement(ax, "vertical", (2.0, 0.0), (6.0, 5.0), 8.0)
    assert m_zero.pct_delta() is None
    assert m_zero.formatted_text() == "+5.000"
    m_zero.display_mode = "pct"
    assert m_zero.formatted_text() == "N/A"

    # Identical ref == study (zero-length bar) must not crash apply()
    m_same = MeasurementElement(ax, "vertical", (2.0, 5.0), (6.0, 5.0), 8.0)
    m_same.apply()
    assert m_same.formatted_text() == "+0.000\n+0.00%"

    viewer.close()
    qapp.processEvents()



def test_three_click_horizontal_measurement(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # Click 1: ref=(4, 2), Click 2: study=(6, 8), Click 3: bar_y=9 -> Δx = +2.000\n+50.00%
    ctrl.start_tool("measure_h")
    ctrl.on_left_click(_qt_pt(ax, 4.0, 2.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 6.0, 8.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 5.0, 9.0, canvas))
    assert ctrl.mode is None
    m = ctrl.store.elements[-1]
    assert isinstance(m, MeasurementElement)
    assert m.orientation == "horizontal"
    assert m.delta() == pytest.approx(2.0, abs=1e-5)
    assert m.pct_delta() == pytest.approx(50.0, abs=1e-3)
    lbl = m.artists[-1]
    assert lbl.get_ha() == "center"
    assert lbl.get_va() == "bottom"
    assert lbl._multialignment == "left"
    assert m.formatted_text() == "+2.000\n+50.00%"

    viewer.close()
    qapp.processEvents()



def test_editor_display_modes_decimals_cancel_and_delete(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    m = MeasurementElement(ax, "vertical", (2.0, 4.0), (6.0, 5.0), 8.0)
    m.apply()
    ctrl.store.add(m)

    dlg = ElementEditorDialog(m, parent=canvas)
    # Default: Delta and % checked, prefix off; box_visible True; box_outline False; side Right
    assert dlg._show_delta_chk.isChecked() is True
    assert dlg._show_pct_chk.isChecked() is True
    assert dlg._show_prefix_chk.isChecked() is False
    assert dlg._label_side_combo.currentData() == "right"
    assert dlg._box_chk.isChecked() is True
    assert dlg._outline_chk.isChecked() is False
    assert dlg._outline_width_spin.isEnabled() is False
    assert dlg._box_shape_combo.isEnabled() is True
    assert m.artists[-1].get_text() == "+1.000\n+25.00%"

    # Check prefix -> adds "Δy = "
    dlg._show_prefix_chk.setChecked(True)
    assert m.show_prefix is True
    assert m.artists[-1].get_text() == "\u0394y = +1.000\n     +25.00%"
    dlg._show_prefix_chk.setChecked(False)

    # Uncheck % -> Delta only
    dlg._show_pct_chk.setChecked(False)
    assert m.display_mode == "delta"
    assert m.artists[-1].get_text() == "+1.000"

    # Check %, uncheck Delta -> % only (prefix checkbox disables)
    dlg._show_pct_chk.setChecked(True)
    dlg._show_delta_chk.setChecked(False)
    assert m.display_mode == "pct"
    assert dlg._show_prefix_chk.isEnabled() is False
    assert m.artists[-1].get_text() == "+25.00%"

    # Uncheck both -> empty label, no crash
    dlg._show_pct_chk.setChecked(False)
    assert m.display_mode == "none"
    assert m.formatted_text() == ""

    # Back to both and change delta/percent decimals
    dlg._show_delta_chk.setChecked(True)
    dlg._show_pct_chk.setChecked(True)
    dlg._decimals_spin.setValue(1)
    dlg._pct_decimals_spin.setValue(3)
    assert m.artists[-1].get_text() == "+1.0\n+25.000%"

    # Switch label side to Left (LHS of vertical arrow)
    dlg._label_side_combo.setCurrentIndex(1)
    assert m.label_side == "left"
    assert m.artists[-1].get_ha() == "right"
    assert m.artists[-1].get_va() == "center"
    assert m.artists[-1]._multialignment == "right"
    assert m.artists[-1].get_position() == (-8, 0)

    # Enable box outline and switch shape (square / rounded / pill); label stays on left
    dlg._outline_chk.setChecked(True)
    assert m.artists[-1].get_bbox_patch() is not None
    assert m.artists[-1].get_bbox_patch().get_linewidth() == pytest.approx(0.5)
    assert dlg._outline_width_spin.isEnabled() is True
    dlg._outline_width_spin.setValue(1.5)
    assert m.box_linewidth == pytest.approx(1.5)
    assert m.artists[-1].get_bbox_patch().get_linewidth() == pytest.approx(1.5)
    assert m.artists[-1].get_ha() == "right"
    assert m.artists[-1].get_va() == "center"
    assert m.artists[-1]._multialignment == "right"
    assert m.artists[-1].get_position() == (-8, 0)
    for idx, expected_shape in ((1, "square"), (0, "rounded"), (2, "pill")):
        dlg._box_shape_combo.setCurrentIndex(idx)
        assert m.box_shape == expected_shape
        assert m.artists[-1].get_bbox_patch() is not None

    # Cancel reverts everything cleanly
    dlg.reject()
    assert m.display_mode == "both"
    assert m.show_prefix is False
    assert m.label_side == "right"
    assert m.decimals == 3
    assert m.pct_decimals == 2
    assert m.box_visible is True
    assert m.box_outline is False
    assert m.box_shape == "rounded"
    assert m.box_linewidth == pytest.approx(0.5)
    assert m.artists[-1].get_bbox_patch() is not None
    assert m.artists[-1].get_bbox_patch().get_linewidth() == pytest.approx(0.0)
    assert m.artists[-1].get_text() == "+1.000\n+25.00%"

    # Horizontal measurement supports Bottom side
    mh = MeasurementElement(ax, "horizontal", (1.0, 2.0), (5.0, 6.0), 7.0, label_side="bottom")
    mh.apply()
    assert mh.artists[-1].get_ha() == "center"
    assert mh.artists[-1].get_va() == "top"
    assert mh.artists[-1].get_position() == (0, -8)

    # Delete removes all artists
    ctrl.store.remove(m)
    assert m.artists == []
    assert m not in ctrl.store.elements

    viewer.close()
    qapp.processEvents()



def test_measurement_reposition_move_bar_ref_study_and_esc_restore(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    m = MeasurementElement(ax, "vertical", (2.0, 4.0), (6.0, 5.0), 8.0)
    m.apply()
    ctrl.store.add(m)

    # Go back to Click 3 (move_bar)
    ctrl.start_reposition(m, "move_bar")
    ctrl.on_left_click(_qt_pt(ax, 1.5, 4.5, canvas))
    assert ctrl.mode is None
    assert m.bar_pos == pytest.approx(1.5, abs=1e-5)
    assert m.ref == (2.0, 4.0)
    assert m.study == (6.0, 5.0)

    # Start move_bar and press Esc -> restores prior bar_pos
    saved = m.bar_pos
    ctrl.start_reposition(m, "move_bar")
    _send_key(canvas, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert ctrl.mode is None
    assert m.bar_pos == saved

    # Move reference and study -> recomputes delta & percent
    ctrl.start_reposition(m, "move_ref")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    assert m.delta() == pytest.approx(3.0, abs=1e-5)
    assert m.pct_delta() == pytest.approx(150.0, abs=1e-2)

    ctrl.start_reposition(m, "move_study")
    ctrl.on_left_click(_qt_pt(ax, 6.0, 4.0, canvas))
    assert m.delta() == pytest.approx(2.0, abs=1e-5)
    assert m.pct_delta() == pytest.approx(100.0, abs=1e-2)

    viewer.close()
    qapp.processEvents()



def test_witness_lines_non_snappable_no_autoscale_jump_and_log_scale(qapp):
    viewer, canvas, ax = _make_viewer(qapp, xlim=(0, 10), ylim=(0, 10), autoscale=True)
    xlim_before = ax.get_xlim()
    ylim_before = ax.get_ylim()
    datalim_before = ax.dataLim.get_points().copy()

    # Place measurement with bar_pos outside original data bounds
    m = MeasurementElement(ax, "vertical", (2.0, 4.0), (6.0, 5.0), 12.0)
    m.apply()
    canvas.tool_controller.store.add(m)

    assert ax.get_xlim() == xlim_before
    assert ax.get_ylim() == ylim_before
    assert (ax.dataLim.get_points() == datalim_before).all()

    # Witness lines and anchor dots must be ignored by snap engine
    w_pt = _qt_pt(ax, 4.0, 4.0, canvas)  # right on bottom witness line, off the diagonal y=x
    res = find_snap(
        canvas.figure, w_pt.x(), w_pt.y(), canvas.size(), canvas.device_pixel_ratio, canvas.magnifier._spatial, mode="ALL"
    )
    assert res is not None and res.artist is ax.lines[0]  # snapped to diagonal curve, NOT witness line!

    # Log scale midpoint
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=100)
    ax2.set_yscale("log")
    ax2.set_xlim(1, 10)
    ax2.set_ylim(1, 1000)
    ax2.plot([1, 10], [1, 1000])
    m_log = MeasurementElement(ax2, "vertical", (2.0, 10.0), (6.0, 1000.0), 8.0)
    m_log.apply()
    _bar, _w1, _w2, label_pos = m_log._bar_and_witness_segments_data()
    assert label_pos[1] == pytest.approx(100.0, rel=1e-6)  # geometric mean on log scale!

    viewer.close()
    qapp.processEvents()



def test_context_menu_export_and_no_leaks(qapp, monkeypatch):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10], color="black")
    fig_ref = weakref.ref(fig)
    viewer = pc._Viewer(pc._take_figures())
    del fig
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    # Context menu contains Measure submenu
    ctrl = canvas.tool_controller
    menu = ctrl.build_context_menu(_qt_pt(ax, 5.0, 5.0, canvas), parent=canvas)
    assert "Measure" in [a.text() for a in menu.actions() if a.text()]

    with tempfile.TemporaryDirectory() as tmp:
        before_path = os.path.join(tmp, "before.png")
        after_path = os.path.join(tmp, "after.png")
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (before_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        m = MeasurementElement(ax, "vertical", (2.0, 4.0), (6.0, 8.0), 8.5)
        m.apply()
        ctrl.store.add(m)
        canvas.draw()
        qapp.processEvents()

        # Right-clicking over measurement exposes concise edit, reposition & delete actions
        m_menu = ctrl.build_context_menu(_qt_pt(ax, 8.5, 6.0, canvas), parent=canvas)
        m_texts = [a.text() for a in m_menu.actions() if a.text()]
        assert "Edit\u2026" in m_texts
        assert "Move Bar" in m_texts
        assert "Move Ref" in m_texts
        assert "Move Study" in m_texts
        assert "Delete" in m_texts

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (after_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")
        with open(before_path, "rb") as f1, open(after_path, "rb") as f2:
            assert f1.read() != f2.read()

    del ax, m, ctrl
    viewer.close()
    del canvas, viewer
    qapp.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    assert fig_ref() is None


def test_measurement_preview_clipping_custom_template_and_offscreen_hit(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)

    # Exercise live preview during Click 2 and Click 3
    ctrl.start_tool("measure_v")
    p1 = _qt_pt(ax, 2.0, 4.0, canvas)
    p2 = _qt_pt(ax, 6.0, 5.0, canvas)
    p3 = _qt_pt(ax, 8.0, 4.5, canvas)
    ctrl.on_left_click(p1)
    canvas.tool_overlay.update_cursor(p2)
    assert not canvas.grab().isNull()
    ctrl.on_left_click(p2)
    canvas.tool_overlay.update_cursor(p3)
    assert not canvas.grab().isNull()
    ctrl.on_left_click(p3)
    m = ctrl.store.elements[-1]
    assert isinstance(m, MeasurementElement)

    # Arrow patch must be clipped to axes bbox with annotation_clip=False, one-sided toward study
    arrow = m.artists[3]
    assert arrow.get_annotation_clip() is False
    assert arrow.arrow_patch is not None
    assert arrow.arrow_patch.get_clip_on() is True
    assert arrow.xy == pytest.approx((8.0, 5.0), abs=1e-5)
    assert arrow.arrowprops["arrowstyle"] == "-|>"
    assert m.artists[0].get_linewidth() >= 0.85
    caps = m.artists[4]
    assert caps.get_marker() == "_"
    assert getattr(caps, "_pc_markup", False) is True
    assert getattr(caps, "_pc_non_snappable", False) is False
    assert list(caps.get_xdata()) == pytest.approx([8.0, 8.0])
    assert list(caps.get_ydata()) == pytest.approx([4.0, 5.0])

    # Custom template disables auto checkboxes in editor & renders during reposition preview
    dlg = ElementEditorDialog(m, parent=canvas)
    assert dlg._show_delta_chk.isEnabled() is True
    assert dlg._show_pct_chk.isEnabled() is True
    assert dlg._show_prefix_chk.isEnabled() is True
    dlg._text_edit.setText("d={delta} / {pct}")
    assert dlg._show_delta_chk.isEnabled() is False
    assert dlg._show_pct_chk.isEnabled() is False
    assert dlg._show_prefix_chk.isEnabled() is False
    assert m.artists[-1].get_text() == "d=+1.000 / +25.00%"
    dlg._ok()

    ctrl.start_reposition(m, "move_bar")
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 3.0, 4.5, canvas))
    assert not canvas.grab().isNull()
    ctrl.cancel()

    # Off-screen measurement in margin must reject hit_test
    m_off = MeasurementElement(ax, "vertical", (2.0, 14.0), (6.0, 16.0), 8.0)
    m_off.apply()
    margin_pt = _qt_pt(ax, 8.0, 15.0, canvas)
    assert m_off.hit_test(margin_pt.x(), margin_pt.y(), h, dpr) is None

    viewer.close()
    qapp.processEvents()



def test_measurement_axis_lock_default_and_space_unlock(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot([0.0, 10.0], [0.0, 10.0], color="#0F172A")
    ax.plot([0.0, 5.0], [0.0, 10.0], color="#2563EB")  # y = 2x
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()
    ctrl = canvas.tool_controller

    # Vertical measurement locks X to ref.x by default (Click 1 at (2, 2))
    ctrl.start_tool("measure_v")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    assert canvas.tool_overlay.axis_lock is not None
    assert canvas.tool_overlay.axis_lock[1] == "x"
    assert canvas.tool_overlay.axis_lock[2] == pytest.approx(2.0, abs=1e-5)

    # Non-crossing line under vertical lock (y=2x at x=2 is y=4, far from cursor at y=8) must return None
    ax.plot([2.2, 2.2], [7.0, 9.0], color="#DC2626")
    canvas.draw()
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 2.2, 8.0, canvas))
    assert canvas.tool_overlay.snap_result is None

    # Hovering near sloped curve y = 2x around (6.0, 4.0) snaps to exact curve value at x=2.0 -> (2.0, 4.0)
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 6.0, 4.0, canvas))
    snap = canvas.tool_overlay.snap_result
    assert snap is not None
    assert snap.x_data == pytest.approx(2.0, abs=1e-5)
    assert snap.y_data == pytest.approx(4.0, abs=1e-2)

    # Clicking unsnapped at (6.0, 7.0) while locked still records study.x == 2.0
    ctrl.on_left_click(_qt_pt(ax, 6.0, 7.0, canvas))
    assert canvas.tool_overlay.axis_lock is None  # cleared for Click 3/3
    ctrl.on_left_click(_qt_pt(ax, 8.0, 5.0, canvas))
    m_locked = ctrl.store.elements[-1]
    assert m_locked.study[0] == pytest.approx(2.0, abs=1e-5)
    assert m_locked.study[1] == pytest.approx(7.0, abs=1e-2)

    # Press Space on Click 2/3 to unlock -> Click 2 at (6.0, 5.0) stays free (study.x == 6.0)
    ctrl.start_tool("measure_v")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    assert ctrl._axis_locked is True
    _send_key(canvas, QtCore.Qt.Key.Key_Space)
    qapp.processEvents()
    assert ctrl._axis_locked is False
    assert canvas.tool_overlay.axis_lock is None
    ctrl.on_left_click(_qt_pt(ax, 6.0, 5.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 8.0, 4.0, canvas))
    m_free = ctrl.store.elements[-1]
    assert m_free.study[0] == pytest.approx(6.0, abs=1e-2)

    # Horizontal measurement locks Y to ref.y by default
    ctrl.start_tool("measure_h")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 3.0, canvas))
    assert canvas.tool_overlay.axis_lock[1] == "y"
    ctrl.on_left_click(_qt_pt(ax, 7.0, 8.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 5.0, 9.0, canvas))
    m_h = ctrl.store.elements[-1]
    assert m_h.study[1] == pytest.approx(3.0, abs=1e-5)

    viewer.close()
    qapp.processEvents()


def test_axis_lock_returns_none_when_line_index_is_pending(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    line = ax.lines[0]
    called = False

    def _boom():
        nonlocal called
        called = True
        raise AssertionError("get_transform should not be called while index is pending")

    monkeypatch.setattr(line, "get_transform", _boom)

    class _PendingCache:
        def get_line_index(self, _ax, _line):
            return None, True

    res = canvas.tool_overlay._intersect_line_with_axis_lock(
        line,
        ax,
        "x",
        5.0,
        200.0,
        200.0,
        float(canvas.height()),
        float(canvas.device_pixel_ratio),
        _PendingCache(),
    )
    assert res is None
    assert called is False

    viewer.close()
    qapp.processEvents()


def test_intersection_tether_uses_constrained_pos(qapp):
    from plotcollector.snap import SnapResult

    viewer, canvas, ax = _make_viewer(qapp)
    overlay = canvas.tool_overlay
    overlay.activate("Test", "Tether check")
    overlay.cursor_pos = None
    overlay.constrained_pos = QtCore.QPointF(150.0, 150.0)
    overlay.snap_result = SnapResult(
        kind="intersection",
        x_qt=160.0,
        y_qt=150.0,
        x_data=5.0,
        y_data=5.0,
        axes=ax,
        distance_px=10.0,
        artist=ax.lines[0],
        second_artist=ax.lines[0],
    )
    drawn = []

    class _SpyPainter(QtGui.QPainter):
        def drawLine(self, line):
            drawn.append((line.x1(), line.y1(), line.x2(), line.y2()))
            super().drawLine(line)

    img = QtGui.QImage(canvas.width(), canvas.height(), QtGui.QImage.Format.Format_RGBA8888)
    painter = _SpyPainter(img)
    overlay.paint(painter, canvas.figure, canvas.size(), float(canvas.device_pixel_ratio))
    painter.end()

    assert any(
        p == pytest.approx((150.0, 150.0, 160.0, 150.0)) for p in drawn
    )

    viewer.close()
    qapp.processEvents()


def test_axis_lock_drops_off_line_scatter_snap(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.scatter([0.5], [1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 2.0)
    plt.close(fig)
    viewer = pc._Viewer([fig])
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.resize(600, 400)
    canvas.draw()
    qapp.processEvents()

    ctrl, overlay = canvas.tool_controller, canvas.tool_overlay
    ctrl.start_tool("measure_v")
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    p_ref = data_to_qt(ax, 0.49, 0.0, ch, dpr)
    p_scat = data_to_qt(ax, 0.5, 1.0, ch, dpr)
    ctrl.on_left_click(QtCore.QPointF(*p_ref))
    overlay.update_cursor(QtCore.QPointF(p_ref[0], p_scat[1]))
    assert overlay.snap_result is None

    viewer.close()
    qapp.processEvents()


def test_axis_lock_intersects_steps_post_beyond_first_segment(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot([0, 1, 2, 3], [0, 10, 0, 10], drawstyle="steps-post")
    plt.close(fig)
    viewer = pc._Viewer([fig])
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.resize(600, 400)
    canvas.draw()
    qapp.processEvents()

    ctrl, overlay = canvas.tool_controller, canvas.tool_overlay
    ctrl.start_tool("measure_v")
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    p_ref = data_to_qt(ax, 1.5, 10.0, ch, dpr)
    ctrl.on_left_click(QtCore.QPointF(*p_ref))
    overlay.update_cursor(QtCore.QPointF(*p_ref))
    assert overlay.snap_result is not None
    assert overlay.snap_result.x_data == pytest.approx(1.5, abs=1e-5)
    assert overlay.snap_result.y_data == pytest.approx(10.0, abs=1e-5)

    viewer.close()
    qapp.processEvents()


def test_scale_midpoint_and_axis_lock_with_logit_other_axis(qapp):
    from plotcollector.elements import scale_midpoint

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot([1, 10, 100], [0.2, 0.5, 0.8])
    ax.set_xscale("log")
    ax.set_yscale("logit")
    plt.close(fig)
    assert scale_midpoint(ax, 1.0, 100.0, is_x=True) == pytest.approx(10.0)

    viewer = pc._Viewer([fig])
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.resize(600, 400)
    canvas.draw()
    qapp.processEvents()

    overlay = canvas.tool_overlay
    overlay.axis_lock = (ax, "x", 10.0)
    cx, _cy = overlay._apply_axis_lock(0.0, 0.0, float(canvas.height()), float(canvas.device_pixel_ratio))
    expected_x, _expected_y = data_to_qt(ax, 10.0, 0.5, float(canvas.height()), float(canvas.device_pixel_ratio))
    assert cx == pytest.approx(expected_x)

    viewer.close()
    qapp.processEvents()


def test_axis_lock_log_x_large_value_and_curve_fallback(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot([1.0, 1000.0, 1e4], [0.0, 5.0, 10.0])
    ax.set_xscale("log")
    ax.set_xlim(1.0, 1e4)
    ax.set_ylim(0.0, 10.0)
    plt.close(fig)
    viewer = pc._Viewer([fig])
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.resize(600, 400)
    canvas.draw()
    qapp.processEvents()

    overlay = canvas.tool_overlay
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    p = data_to_qt(ax, 1000.0, 5.0, ch, dpr)
    res = overlay._intersect_line_with_axis_lock(
        ax.get_lines()[0], ax, "x", 1000.0, p[0], p[1], ch, dpr, canvas.magnifier._spatial
    )
    assert res is not None
    assert res[2] == pytest.approx(1000.0)
    assert res[3] == pytest.approx(5.0, abs=1e-4)

    # Off-line scatter point near a curve crossing should fall back to the curve crossing.
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=100)
    ax2.plot([1.0, 1e4], [0.0, 10.0])
    ax2.scatter([1030.0], [7.5])
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 1e4)
    ax2.set_ylim(0.0, 10.0)
    plt.close(fig2)
    viewer2 = pc._Viewer([fig2])
    viewer2.show()
    qapp.processEvents()
    c2 = viewer2._current_page.canvas
    c2.resize(600, 400)
    c2.draw()
    qapp.processEvents()
    ov2, ctrl2 = c2.tool_overlay, c2.tool_controller
    ch2, dpr2 = float(c2.height()), float(c2.device_pixel_ratio)
    p_cross = data_to_qt(ax2, 1000.0, 7.5, ch2, dpr2)
    p_ref = data_to_qt(ax2, 1000.0, 0.0, ch2, dpr2)
    ctrl2.start_tool("measure_v")
    ctrl2.on_left_click(QtCore.QPointF(*p_ref))
    ov2.update_cursor(QtCore.QPointF(*p_cross))
    assert ov2.snap_result is not None
    assert ov2.snap_result.kind == "line"
    assert ov2.snap_result.x_data == pytest.approx(1000.0)
    assert ov2.snap_result.y_data == pytest.approx(7.5, abs=1e-4)
    viewer2.close()

    viewer.close()
    qapp.processEvents()


def test_axis_lock_does_not_extend_finite_two_point_dynamic_line(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    (finite_line,) = ax.plot([0.2, 0.4], [0.2, 0.4], transform=ax.transAxes)
    inf_line = ax.axline((0.0, 2.0), (1.0, 3.0))
    canvas.draw()
    qapp.processEvents()

    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    ov = canvas.tool_overlay
    cache = canvas.magnifier._spatial
    p_outside = data_to_qt(ax, 6.0, 6.0, ch, dpr)
    assert ov._intersect_line_with_axis_lock(
        finite_line, ax, "x", 6.0, p_outside[0], p_outside[1], ch, dpr, cache
    ) is None

    p_on_inf = data_to_qt(ax, 6.0, 8.0, ch, dpr)
    hit = ov._intersect_line_with_axis_lock(
        inf_line, ax, "x", 6.0, p_on_inf[0], p_on_inf[1], ch, dpr, cache
    )
    assert hit is not None
    assert hit[2] == pytest.approx(6.0, abs=1e-6)
    assert hit[3] == pytest.approx(8.0, abs=1e-6)

    viewer.close()
    qapp.processEvents()


def test_callout_anchor_point_defaults_off_and_toggles_in_editor(qapp):
    from plotcollector.elements import CalloutElement

    viewer, canvas, ax = _make_viewer(qapp)
    co = CalloutElement(ax, (2.0, 3.0), (5.0, 6.0), text="Peak")
    co.apply()
    assert co.show_point is False
    assert len(co.artists) == 1

    dlg = ElementEditorDialog(co, parent=canvas)
    assert dlg._show_point_chk.isChecked() is False
    dlg._show_point_chk.setChecked(True)
    assert co.show_point is True
    assert len(co.artists) == 2
    assert getattr(co.artists[1], "_pc_markup", False) is True
    assert co.artists[1].get_xdata()[0] == pytest.approx(2.0)
    assert co.artists[1].get_ydata()[0] == pytest.approx(3.0)

    dlg.reject()
    assert co.show_point is False
    assert len(co.artists) == 1

    viewer.close()
    qapp.processEvents()
