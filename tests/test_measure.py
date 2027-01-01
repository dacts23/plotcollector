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

    # Positive delta: ref=(2, 4), study=(6, 5), bar_x=8 -> Δy = +1.000\n(+25.00%)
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
    assert m.formatted_text() == "\u0394y = +1.000\n(+25.00%)"
    assert m.artists[-1].get_text() == "\u0394y = +1.000\n(+25.00%)"

    # Negative delta: ref=(2, 8), study=(6, 6), bar_x=8 -> Δy = -2.000\n(-25.00%)
    m_neg = MeasurementElement(ax, "vertical", (2.0, 8.0), (6.0, 6.0), 8.0)
    assert m_neg.delta() == pytest.approx(-2.0)
    assert m_neg.pct_delta() == pytest.approx(-25.0)
    assert m_neg.formatted_text() == "\u0394y = -2.000\n(-25.00%)"

    # Zero reference: no division by zero
    m_zero = MeasurementElement(ax, "vertical", (2.0, 0.0), (6.0, 5.0), 8.0)
    assert m_zero.pct_delta() is None
    assert m_zero.formatted_text() == "\u0394y = +5.000"
    m_zero.display_mode = "pct"
    assert m_zero.formatted_text() == "N/A"

    # Identical ref == study (zero-length bar) must not crash apply()
    m_same = MeasurementElement(ax, "vertical", (2.0, 5.0), (6.0, 5.0), 8.0)
    m_same.apply()
    assert m_same.formatted_text() == "\u0394y = +0.000\n(+0.00%)"

    viewer.close()
    qapp.processEvents()


def test_three_click_horizontal_measurement(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # Click 1: ref=(4, 2), Click 2: study=(6, 8), Click 3: bar_y=9 -> Δx = +2.000\n(+50.00%)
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
    assert m.formatted_text() == "\u0394x = +2.000\n(+50.00%)"

    viewer.close()
    qapp.processEvents()


def test_editor_display_modes_decimals_cancel_and_delete(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    m = MeasurementElement(ax, "vertical", (2.0, 4.0), (6.0, 5.0), 8.0)
    m.apply()
    ctrl.store.add(m)

    dlg = ElementEditorDialog(m, parent=canvas)
    # Default is "both"
    assert dlg._display_combo.currentData() == "both"
    assert m.artists[-1].get_text() == "\u0394y = +1.000\n(+25.00%)"

    # Switch to Delta only
    dlg._display_combo.setCurrentIndex(1)
    assert m.display_mode == "delta"
    assert m.artists[-1].get_text() == "\u0394y = +1.000"

    # Switch to % only
    dlg._display_combo.setCurrentIndex(2)
    assert m.display_mode == "pct"
    assert m.artists[-1].get_text() == "+25.00%"

    # Back to both and change delta/percent decimals
    dlg._display_combo.setCurrentIndex(0)
    dlg._decimals_spin.setValue(1)
    dlg._pct_decimals_spin.setValue(3)
    assert m.artists[-1].get_text() == "\u0394y = +1.0\n(+25.000%)"

    # Cancel reverts everything cleanly
    dlg.reject()
    assert m.display_mode == "both"
    assert m.decimals == 3
    assert m.pct_decimals == 2
    assert m.artists[-1].get_text() == "\u0394y = +1.000\n(+25.00%)"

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

        # Right-clicking over measurement exposes all reposition & edit actions
        m_menu = ctrl.build_context_menu(_qt_pt(ax, 8.5, 6.0, canvas), parent=canvas)
        m_texts = [a.text() for a in m_menu.actions() if a.text()]
        assert any("Edit Vertical Measurement" in t for t in m_texts)
        assert "Move Dimension Bar" in m_texts
        assert "Move Reference" in m_texts
        assert "Move Study" in m_texts
        assert any("Delete Vertical Measurement" in t for t in m_texts)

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

    # Arrow patch must be clipped to axes bbox with annotation_clip=False
    arrow = m.artists[3]
    assert arrow.get_annotation_clip() is False
    assert arrow.arrow_patch is not None
    assert arrow.arrow_patch.get_clip_on() is True

    # Custom template disables Display dropdown in editor & renders during reposition preview
    dlg = ElementEditorDialog(m, parent=canvas)
    assert dlg._display_combo.isEnabled() is True
    dlg._text_edit.setText("d={delta} / {pct}")
    assert dlg._display_combo.isEnabled() is False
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
