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
from plotcollector.elements import (
    AxLineElement,
    CalloutElement,
    HLineElement,
    PointElement,
    PolylineElement,
    TextElement,
    VLineElement,
    data_to_qt,
)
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


def _make_viewer(qapp, xlim=(0, 10), ylim=(0, 10), plot_diag=True):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if plot_diag:
        ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], color="#0F172A")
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


def test_place_all_seven_element_types_create_real_artists(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    base_lines = len(ax.lines)
    base_texts = len(ax.texts)

    # 1. hline
    ctrl.start_tool("hline")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 4.0, canvas))
    assert ctrl.mode is None
    assert isinstance(ctrl.store.elements[-1], HLineElement)
    assert ctrl.store.elements[-1].y == pytest.approx(4.0, abs=1e-6)

    # 2. vline
    ctrl.start_tool("vline")
    ctrl.on_left_click(_qt_pt(ax, 3.0, 5.0, canvas))
    assert isinstance(ctrl.store.elements[-1], VLineElement)
    assert ctrl.store.elements[-1].x == pytest.approx(3.0, abs=1e-6)

    # 3. axline (2 clicks)
    ctrl.start_tool("axline")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 2.0, canvas))
    assert ctrl.mode == "axline"
    ctrl.on_left_click(_qt_pt(ax, 5.0, 6.0, canvas))
    assert ctrl.mode is None
    assert isinstance(ctrl.store.elements[-1], AxLineElement)

    # 4. polyline (Enter finish)
    ctrl.start_tool("polyline")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 8.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 4.0, 7.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 6.0, 9.0, canvas))
    assert ctrl.on_confirm() is True
    assert ctrl.mode is None
    assert isinstance(ctrl.store.elements[-1], PolylineElement)
    assert len(ctrl.store.elements[-1].points) == 3

    # 4b. polyline (double-click finish deduplicates final click)
    ctrl.start_tool("polyline")
    p_a = _qt_pt(ax, 2.0, 2.0, canvas)
    p_b = _qt_pt(ax, 8.0, 2.0, canvas)
    ctrl.on_left_click(p_a)
    ctrl.on_left_click(p_b)
    ctrl.on_left_click(p_b)  # Qt sends press before double-click
    assert ctrl.on_double_click(p_b) is True
    assert isinstance(ctrl.store.elements[-1], PolylineElement)
    assert len(ctrl.store.elements[-1].points) == 2

    # 5. point
    ctrl.start_tool("point")
    ctrl.on_left_click(_qt_pt(ax, 7.5, 2.5, canvas))
    assert isinstance(ctrl.store.elements[-1], PointElement)

    # 6. callout (2 clicks)
    ctrl.start_tool("callout")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 5.0, canvas))
    assert ctrl.mode == "callout"
    ctrl.on_left_click(_qt_pt(ax, 7.0, 8.0, canvas))
    assert ctrl.mode is None
    assert isinstance(ctrl.store.elements[-1], CalloutElement)

    # 7. text (opens editor immediately; simulate OK)
    def _fake_exec_ok(self):
        self._text_edit.setText("Peak A")
        self._ok()
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ElementEditorDialog, "exec", _fake_exec_ok)
    ctrl.start_tool("text")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 9.0, canvas))
    assert isinstance(ctrl.store.elements[-1], TextElement)
    assert ctrl.store.elements[-1].text == "Peak A"

    assert len(ctrl.store.elements) == 8
    assert len(ax.lines) > base_lines
    assert len(ax.texts) > base_texts

    viewer.close()
    qapp.processEvents()


def test_construction_elements_participate_in_snap_engine_and_delete_removes_them(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)
    size = canvas.size()

    # Place construction hline at y = 5.0 crossing diagonal y = x
    ctrl.start_tool("hline")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 5.0, canvas))
    hline = ctrl.store.elements[-1]
    q_int = _qt_pt(ax, 5.0, 5.0, canvas)
    res = find_snap(canvas.figure, q_int.x() + 1.0, q_int.y(), size, dpr, canvas.magnifier._spatial, mode="ALL")
    assert res is not None and res.kind == "intersection"
    assert res.x_data == pytest.approx(5.0, abs=1e-5)
    assert res.y_data == pytest.approx(5.0, abs=1e-5)

    # Place construction point at (2.0, 8.0) -> snaps in SCATTER mode
    ctrl.start_tool("point")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 8.0, canvas))
    q_pt = _qt_pt(ax, 2.0, 8.0, canvas)
    res_pt = find_snap(canvas.figure, q_pt.x() + 1.0, q_pt.y(), size, dpr, canvas.magnifier._spatial, mode="SCATTER")
    assert res_pt is not None and res_pt.kind == "scatter"
    assert res_pt.x_data == pytest.approx(2.0, abs=1e-5)
    assert res_pt.y_data == pytest.approx(8.0, abs=1e-5)

    # Delete hline -> intersection disappears
    ctrl.store.remove(hline)
    res_after = find_snap(canvas.figure, q_int.x() + 1.0, q_int.y(), size, dpr, canvas.magnifier._spatial, mode="ALL")
    assert res_after is None or res_after.kind != "intersection"

    viewer.close()
    qapp.processEvents()


def test_hit_test_editor_decimal_places_cancel_and_delete(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)

    hl = HLineElement(ax, 4.0)
    vl = VLineElement(ax, 6.0)
    al = AxLineElement(ax, (0.0, 2.0), (10.0, 2.0))
    pl = PolylineElement(ax, [(1.0, 7.0), (5.0, 9.0)])
    pt = PointElement(ax, 8.0, 8.0)
    co = CalloutElement(ax, (3.123456, 3.654321), (5.0, 1.0), decimals=3)
    tx = TextElement(ax, (1.0, 1.0), text="Hello")
    for elem in (hl, vl, al, pl, pt, co, tx):
        elem.apply()
        ctrl.store.add(elem)
    canvas.draw()
    qapp.processEvents()

    for elem, (dx, dy) in (
        (hl, (2.0, 4.0)),
        (vl, (6.0, 7.0)),
        (al, (5.0, 2.0)),
        (pl, (3.0, 8.0)),
        (pt, (8.0, 8.0)),
        (co, (3.123456, 3.654321)),
        (tx, (1.0, 1.0)),
    ):
        qp = _qt_pt(ax, dx, dy, canvas)
        assert elem.hit_test(qp.x(), qp.y(), h, dpr) is not None, f"hit_test failed for {elem.kind}"

    # Callout decimal places & template formatting + Cancel revert
    assert co.formatted_text() == "(3.123, 3.654)"
    dlg = ElementEditorDialog(co, parent=canvas)
    dlg._decimals_spin.setValue(5)
    assert co.formatted_text() == "(3.12346, 3.65432)"
    dlg._text_edit.setText("x={x}, y={y}")
    dlg._decimals_spin.setValue(1)
    assert co.formatted_text() == "x=3.1, y=3.7"
    dlg._set("color", "#00FF00")
    dlg.reject()  # Cancel must revert ALL edits
    assert co.decimals == 3
    assert co.text == ""
    assert co.color != "#00FF00"
    assert co.artists[0].get_text() == "(3.123, 3.654)"

    # HLine show_label + Delete via dialog
    dlg2 = ElementEditorDialog(hl, parent=canvas)
    dlg2._set("show_label", True)
    dlg2._set("decimals", 2)
    assert hl.formatted_label() == "y = 4.00"
    assert len(hl.artists) == 2
    dlg2._delete()
    assert dlg2.action == "delete"
    ctrl.store.remove(hl)
    assert hl.artists == []
    assert hl not in ctrl.store.elements

    viewer.close()
    qapp.processEvents()


def test_reposition_and_esc_restore(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # Callout move_label: commit moves text_pos while preserving anchor
    co = CalloutElement(ax, (3.0, 3.0), (5.0, 7.0))
    co.apply()
    ctrl.store.add(co)
    ctrl.start_reposition(co, "move_label")
    ctrl.on_left_click(_qt_pt(ax, 8.0, 2.0, canvas))
    assert ctrl.mode is None
    assert co.anchor == (3.0, 3.0)
    assert co.text_pos[0] == pytest.approx(8.0, abs=1e-5)
    assert co.text_pos[1] == pytest.approx(2.0, abs=1e-5)

    # Start move_label again, then press Esc -> restores previous text_pos!
    saved_pos = co.text_pos
    ctrl.start_reposition(co, "move_label")
    assert ctrl.mode == "reposition"
    _send_key(canvas, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert ctrl.mode is None
    assert co.text_pos == saved_pos

    # HLine move
    hl = HLineElement(ax, 2.0)
    hl.apply()
    ctrl.store.add(hl)
    ctrl.start_reposition(hl, "move")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 6.5, canvas))
    assert hl.y == pytest.approx(6.5, abs=1e-5)

    # Polyline move_vertex
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 5.0), (9.0, 1.0)])
    pl.apply()
    ctrl.store.add(pl)
    ctrl.start_reposition(pl, "move_vertex")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 5.0, canvas))  # pick middle vertex
    ctrl.on_left_click(_qt_pt(ax, 5.0, 8.5, canvas))  # move it
    assert pl.points[1][0] == pytest.approx(5.0, abs=1e-5)
    assert pl.points[1][1] == pytest.approx(8.5, abs=1e-5)

    viewer.close()
    qapp.processEvents()


def test_context_menu_pan_zoom_suppression_and_delete_key(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    hl = HLineElement(ax, 5.0)
    hl.apply()
    ctrl.store.add(hl)
    q_hl = _qt_pt(ax, 3.0, 5.0, canvas)

    menu = ctrl.build_context_menu(q_hl, parent=canvas)
    texts = [a.text() for a in menu.actions() if a.text()]
    assert any("Edit Horizontal Line" in t for t in texts)
    assert any("Reposition" in t for t in texts)
    assert any("Delete Horizontal Line" in t for t in texts)
    assert "Construction" in texts
    assert "Annotation" in texts

    # Context menu must be ignored while Matplotlib Pan or Zoom is active
    viewer._btn_pan.click()
    qapp.processEvents()
    ev = QtGui.QContextMenuEvent(
        QtGui.QContextMenuEvent.Reason.Mouse,
        q_hl.toPoint(),
        canvas.mapToGlobal(q_hl.toPoint()),
    )
    canvas.contextMenuEvent(ev)
    assert ev.isAccepted() is False

    # Turn off Pan, enter Edit mode, hover hline, press Delete
    viewer._btn_pan.click()
    qapp.processEvents()
    ctrl.start_tool("edit")
    ctrl.on_mouse_move(q_hl)
    assert ctrl._hovered_element is hl
    _send_key(canvas, QtCore.Qt.Key.Key_Delete)
    qapp.processEvents()
    assert hl not in ctrl.store.elements
    assert hl.artists == []

    viewer.close()
    qapp.processEvents()


def test_export_includes_committed_markup_and_close_has_no_leaks(qapp, monkeypatch):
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

    with tempfile.TemporaryDirectory() as tmp:
        before_path = os.path.join(tmp, "before.png")
        after_path = os.path.join(tmp, "after.png")

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (before_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        hl = HLineElement(ax, 5.0, color="#FF0000", linewidth=2.5)
        hl.apply()
        canvas.tool_controller.store.add(hl)

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (after_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        with open(before_path, "rb") as f1, open(after_path, "rb") as f2:
            assert f1.read() != f2.read()

    del ax, hl
    viewer.close()
    del canvas, viewer
    qapp.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    assert fig_ref() is None


def test_markup_apply_preserves_autoscaled_axes_limits_and_datalim():
    fig, ax = plt.subplots()
    ax.plot([0.0, 10.0], [0.0, 10.0])
    fig.canvas.draw()
    xlim_before = ax.get_xlim()
    ylim_before = ax.get_ylim()
    auto_x = ax.get_autoscalex_on()
    auto_y = ax.get_autoscaley_on()
    datalim_before = ax.dataLim.get_points().copy()

    for elem in (
        HLineElement(ax, 12.0),
        VLineElement(ax, 12.0),
        AxLineElement(ax, (1.0, 2.0), (12.0, 12.0)),
        PolylineElement(ax, [(11.0, 11.0), (13.0, 12.0)]),
        PointElement(ax, 14.0, 14.0),
    ):
        elem.apply()

    assert ax.get_xlim() == xlim_before
    assert ax.get_ylim() == ylim_before
    assert ax.get_autoscalex_on() == auto_x
    assert ax.get_autoscaley_on() == auto_y
    assert (ax.dataLim.get_points() == datalim_before).all()


def test_edit_mode_keeps_cursor_visible_and_disables_crosshair_snap(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    p = _qt_pt(ax, 5.0, 5.0, canvas)

    ctrl.start_tool("edit")
    assert canvas.tool_overlay.show_crosshair is False
    canvas.tool_overlay.update_cursor(p)
    qapp.processEvents()
    assert canvas.tool_overlay.in_axes is True
    assert canvas.tool_overlay.snap_result is None
    assert canvas.cursor().shape() != QtCore.Qt.CursorShape.BlankCursor

    viewer.close()
    qapp.processEvents()


def test_resolve_point_refreshes_snap_after_stale_hover(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    ax.scatter([2.0], [8.0], s=20)
    ctrl.start_tool("point")
    # Stale hover far away at (9, 1)
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 9.0, 1.0, canvas))
    # Click right next to scatter (2, 8) without an intervening mouseMoveEvent
    near = _qt_pt(ax, 2.0, 8.0, canvas)
    resolved = ctrl.resolve_point(QtCore.QPointF(near.x() + 2.0, near.y() - 1.0))
    assert resolved is not None
    assert resolved[1] == pytest.approx(2.0, abs=1e-6)
    assert resolved[2] == pytest.approx(8.0, abs=1e-6)

    viewer.close()
    qapp.processEvents()


def test_offscreen_hline_and_vline_reject_hit_test_in_margin(qapp):
    viewer, canvas, ax = _make_viewer(qapp, xlim=(0.0, 10.0), ylim=(0.0, 10.0))
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)
    hl = HLineElement(ax, 15.0)
    vl = VLineElement(ax, -5.0)
    hl.apply()
    vl.apply()

    # Point at line's screen y/x is outside the axes frame (in margin)
    from plotcollector.elements import data_to_qt

    hp = data_to_qt(ax, 5.0, 15.0, h, dpr)
    vp = data_to_qt(ax, -5.0, 5.0, h, dpr)
    assert hp is not None and hl.hit_test(hp[0], hp[1], h, dpr) is None
    assert vp is not None and vl.hit_test(vp[0], vp[1], h, dpr) is None

    viewer.close()
    qapp.processEvents()


def test_editor_dialog_uses_grouped_sections(qapp):
    from plotcollector.elements import MeasurementElement

    viewer, canvas, ax = _make_viewer(qapp)
    meas = MeasurementElement(ax, "vertical", (2.0, 2.0), (5.0, 6.0), bar_pos=6.0)
    meas.apply()
    dlg = ElementEditorDialog(meas, parent=canvas)
    titles = {box.title().replace("&&", "&") for box in dlg.findChildren(QtWidgets.QGroupBox)}
    assert {"Label & Format", "Position", "Appearance"}.issubset(titles)
    assert dlg.minimumWidth() >= 380

    viewer.close()
    qapp.processEvents()


def test_reposition_dims_original_restores_on_cancel_and_renders_ghosts(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    hl = HLineElement(ax, 4.0, alpha=0.9, show_label=True)
    vl = VLineElement(ax, 5.0, alpha=1.0, show_label=True)
    al = AxLineElement(ax, (1.0, 1.0), (8.0, 6.0))
    pl = PolylineElement(ax, [(1.0, 2.0), (5.0, 7.0), (8.0, 3.0)], closed=True)
    pt = PointElement(ax, 3.0, 3.0, marker="s", markersize=8.0, show_coords=True)
    co = CalloutElement(ax, (2.0, 2.0), (6.0, 8.0), text="Peak {x}")
    tx = TextElement(ax, (2.0, 7.0), text="Hello Ghost")
    for elem in (hl, vl, al, pl, pt, co, tx):
        elem.apply()
        ctrl.store.add(elem)

    # Check dimming on start_reposition and restore on cancel
    ctrl.start_reposition(hl, "move")
    assert hl.artists[0].get_alpha() < hl.alpha
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 6.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.cancel()
    assert hl.artists[0].get_alpha() == pytest.approx(hl.alpha)

    # Check dimming restore on commit
    ctrl.start_reposition(pt, "move")
    assert pt.artists[0].get_alpha() < pt.alpha
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 7.0, 7.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 7.0, 7.0, canvas))
    assert pt.artists[0].get_alpha() == pytest.approx(pt.alpha)

    # Smoke-render WYSIWYG ghosts for all remaining reposition modes
    for elem, rmode in (
        (vl, "move"),
        (co, "move_label"),
        (tx, "move"),
    ):
        ctrl.start_reposition(elem, rmode)
        canvas.tool_overlay.update_cursor(_qt_pt(ax, 6.0, 5.0, canvas))
        assert not canvas.grab().isNull()
        ctrl.cancel()

    # AxLine (2-click reposition)
    ctrl.start_reposition(al, "move")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 7.0, 8.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.cancel()

    # Polyline move_vertex (before & after picking vertex)
    ctrl.start_reposition(pl, "move_vertex")
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 7.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 5.0, 7.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 9.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.cancel()
    assert pl.artists[0].get_alpha() == pytest.approx(pl.alpha)

    viewer.close()
    qapp.processEvents()


def test_editor_tab10_swatches_update_color_and_cancel_reverts(qapp):
    from plotcollector.elements import TAB10_COLORS

    viewer, canvas, ax = _make_viewer(qapp)
    pt = PointElement(ax, 5.0, 5.0, color="#123456")
    pt.apply()
    dlg = ElementEditorDialog(pt, parent=canvas)
    assert len(dlg._color_swatches) == 10
    assert tuple(hx for hx, _btn in dlg._color_swatches) == TAB10_COLORS

    target_hex, target_btn = dlg._color_swatches[2]
    target_btn.click()
    assert pt.color == target_hex

    dlg.reject()
    assert pt.color == "#123456"

    viewer.close()
    qapp.processEvents()


def test_multiline_text_box_outline_and_callout_no_leader_line(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)

    # TextElement: multi-line, no outline, no background box
    tx = TextElement(ax, (2.0, 5.0), text="Line 1\nLine 2")
    tx.apply()
    dlg_tx = ElementEditorDialog(tx, parent=canvas)
    assert isinstance(dlg_tx._text_edit, QtWidgets.QTextEdit)
    dlg_tx._text_edit.setPlainText("Alpha\nBeta\nGamma")
    assert tx.text == "Alpha\nBeta\nGamma"
    assert tx.artists[0].get_text() == "Alpha\nBeta\nGamma"

    dlg_tx._outline_chk.setChecked(False)
    assert tx.box_outline is False
    patch = tx.artists[0].get_bbox_patch()
    assert patch is not None
    assert patch.get_linewidth() == pytest.approx(0.0)
    assert patch.get_edgecolor()[3] == pytest.approx(0.0)

    dlg_tx._set("box_visible", False)
    assert tx.artists[0].get_bbox_patch() is None
    dlg_tx._ok()

    # CalloutElement: multi-line template preserves newline, arrowstyle="None" drops arrow & leader hit-test
    co = CalloutElement(ax, (2.0, 2.0), (7.0, 8.0), decimals=1)
    co.apply()
    assert co.artists[0].arrow_patch is not None
    dlg_co = ElementEditorDialog(co, parent=canvas)
    dlg_co._text_edit.setPlainText("Pt\n({x}, {y})")
    assert co.formatted_text() == "Pt\n(2.0, 2.0)"

    dlg_co._set("arrowstyle", "None")
    dlg_co._set("box_outline", False)
    canvas.draw()
    qapp.processEvents()
    assert co.artists[0].arrow_patch is None
    assert co.artists[0].get_bbox_patch().get_linewidth() == pytest.approx(0.0)

    # Midpoint of former leader line (4.5, 5.0) must NOT hit-test when arrowstyle == "None"
    mid_qt = _qt_pt(ax, 4.5, 5.0, canvas)
    assert co.hit_test(mid_qt.x(), mid_qt.y(), h, dpr) is None
    # Label position itself still hit-tests
    lbl_qt = _qt_pt(ax, 7.0, 8.0, canvas)
    assert co.hit_test(lbl_qt.x(), lbl_qt.y(), h, dpr) is not None

    viewer.close()
    qapp.processEvents()


def test_switch_reposition_restores_first_and_dimming_fades_bbox_patch(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    tx = TextElement(ax, (2.0, 6.0), text="Boxed", alpha=1.0, box_visible=True)
    co = CalloutElement(ax, (3.0, 3.0), (6.0, 7.0), text="A", arrowstyle="None", box_visible=True)
    for elem in (tx, co):
        elem.apply()
        ctrl.store.add(elem)
    canvas.draw()
    qapp.processEvents()

    # Dimming fades both artist text and its bbox patch
    ctrl.start_reposition(tx, "move")
    assert tx.artists[0].get_alpha() < tx.alpha
    assert tx.artists[0].get_bbox_patch().get_alpha() < tx.alpha

    # Starting reposition on a second element restores the first element's full alpha
    ctrl.start_reposition(co, "move_label")
    assert tx.artists[0].get_alpha() == pytest.approx(tx.alpha)
    assert tx.artists[0].get_bbox_patch().get_alpha() == pytest.approx(min(0.92, tx.alpha))
    assert co.artists[0].get_alpha() < co.alpha
    assert co.artists[0].get_bbox_patch().get_alpha() < co.alpha
    ctrl.cancel()

    # Short arrowless callout rejects clicks 40 px to the right of its label
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)
    lbl_qt = _qt_pt(ax, 6.0, 7.0, canvas)
    assert co.hit_test(lbl_qt.x() + 40.0, lbl_qt.y(), h, dpr) is None

    viewer.close()
    qapp.processEvents()
