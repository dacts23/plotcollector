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
from plotcollector.editor import ElementEditorDialog, PolylinePointsDialog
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
    actions = [a for a in menu.actions() if not a.isSeparator() and a.text()]
    texts = [a.text() for a in actions]
    assert "Edit\u2026" in texts
    assert "Move" in texts
    assert "Delete" in texts
    assert "Construction" in texts
    assert "Annotation" in texts
    assert "Snap" not in texts
    assert all(not a.icon().isNull() for a in actions)

    def _mean_icon_rgb(m):
        act = next(a for a in m.actions() if a.text() == "Construction")
        img = act.icon().pixmap(16, 16).toImage()
        vals = []
        for y in range(img.height()):
            for x in range(img.width()):
                c = img.pixelColor(x, y)
                if c.alpha() > 16:
                    vals.append((c.red() + c.green() + c.blue()) / 3.0)
        assert vals
        return sum(vals) / len(vals)

    assert _mean_icon_rgb(menu) < 150
    viewer._apply_theme("dark")
    dark_menu = ctrl.build_context_menu(q_hl, parent=canvas)
    assert _mean_icon_rgb(dark_menu) > 160
    viewer._apply_theme("light")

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

    # Escape exits Pan and Zoom so right-click context menu works again
    _send_key(canvas, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert viewer._btn_pan.isChecked() is False

    viewer._btn_zoom.click()
    qapp.processEvents()
    assert viewer._btn_zoom.isChecked() is True
    _send_key(canvas, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert viewer._btn_zoom.isChecked() is False

    # Enter Edit mode, hover hline, press Delete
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
    assert len(dlg._color_swatches) == 11
    assert TAB10_COLORS[0] == "#000000"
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

    # Defaults: background box enabled, outline disabled
    assert tx.box_visible is True
    assert tx.box_outline is False
    assert dlg_tx._box_chk.isChecked() is True
    assert dlg_tx._outline_chk.isChecked() is False
    patch = tx.artists[0].get_bbox_patch()
    assert patch is not None
    assert patch.get_linewidth() == pytest.approx(0.0)
    assert patch.get_edgecolor()[3] == pytest.approx(0.0)

    dlg_tx._outline_chk.setChecked(True)
    assert tx.box_outline is True
    assert tx.artists[0].get_bbox_patch().get_linewidth() == pytest.approx(0.5)

    dlg_tx._outline_chk.setChecked(False)
    assert tx.box_outline is False
    assert tx.artists[0].get_bbox_patch().get_linewidth() == pytest.approx(0.0)

    dlg_tx._set("box_visible", False)
    assert tx.artists[0].get_bbox_patch() is None
    dlg_tx._ok()

    # CalloutElement: multi-line template preserves newline, arrowstyle="None" drops arrow & leader hit-test
    co = CalloutElement(ax, (2.0, 2.0), (7.0, 8.0), decimals=1)
    co.apply()
    assert co.box_visible is True
    assert co.box_outline is False
    assert co.artists[0].arrow_patch is not None
    dlg_co = ElementEditorDialog(co, parent=canvas)
    dlg_co._text_edit.setPlainText("Pt\n({x}, {y})")
    assert co.formatted_text() == "Pt\n(2.0, 2.0)"

    dlg_co._set("arrowstyle", "None")
    canvas.draw()
    qapp.processEvents()
    assert co.artists[0].arrow_patch is None
    assert co.artists[0].get_bbox_patch() is not None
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



def test_callout_arrow_segment_matches_matplotlib_and_ghost_clips_to_box(qapp):
    from plotcollector.elements import clip_segment_to_rect_edge

    viewer, canvas, ax = _make_viewer(qapp)
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)

    co = CalloutElement(ax, (3.0, 7.0), (5.0, 5.0), text="(3.000, 7.000)")
    co.apply()
    canvas.draw()
    qapp.processEvents()

    seg = co._arrow_screen_segment(h, dpr)
    assert seg is not None
    p_a, p_end = seg

    # Matplotlib's arrow starts on the same relpos=(0.5, 0.5) ray from text center to anchor
    ann = co.artists[0]
    v0 = ann.arrow_patch.get_path().vertices[0]
    v0_qt = (float(v0[0]) / dpr, h - float(v0[1]) / dpr)
    dx, dy = p_end[0] - p_a[0], p_end[1] - p_a[1]
    length = (dx * dx + dy * dy) ** 0.5
    perp_dist = abs((v0_qt[0] - p_a[0]) * dy - (v0_qt[1] - p_a[1]) * dx) / length
    assert perp_dist < 2.0, f"Callout arrow tail off ray by {perp_dist:.2f} px"

    # Ghost layout clipping lands on box border and returns None when anchor is inside
    box = QtCore.QRectF(200.0, 100.0, 80.0, 24.0)
    assert clip_segment_to_rect_edge((240.0, 112.0), box) is None
    edge = clip_segment_to_rect_edge((100.0, 20.0), box)
    assert edge is not None
    on_border = (
        abs(edge[0] - box.left()) < 1e-6
        or abs(edge[0] - box.right()) < 1e-6
        or abs(edge[1] - box.top()) < 1e-6
        or abs(edge[1] - box.bottom()) < 1e-6
    )
    assert on_border

    viewer.close()
    qapp.processEvents()



def test_mpl_label_sprite_cache_matches_committed_bbox_and_handles_invalid_mathtext(qapp):
    from plotcollector.elements import _text_artist_qt_rect
    from plotcollector.tools import _MplLabelSpriteCache

    for dpi in (100, 150):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 10.0)
        canvas_h = float(fig.bbox.height)
        co = CalloutElement(ax, (3.0, 7.0), (5.0, 5.0), text="(7.069, 0.707)\nline 2", fontsize=9.5)
        co.apply()
        fig.canvas.draw()

        committed = _text_artist_qt_rect(co.artists[0], canvas_h, 1.0)
        tx, ty = data_to_qt(ax, 5.0, 5.0, canvas_h, 1.0)
        cache = _MplLabelSpriteCache()
        sp1 = cache.get(
            ax, fig, 1.0, co.formatted_text(), co.fontsize, co.color, co.alpha, False,
            box_visible=True, box_outline=True, ha="left", va="baseline",
        )
        assert sp1 is not None
        ghost_rect = sp1.box_rect_rel_qt.translated(tx, ty)
        assert abs(ghost_rect.width() - committed.width()) < 1.0
        assert abs(ghost_rect.height() - committed.height()) < 1.0
        assert abs(ghost_rect.left() - committed.left()) < 1.0
        assert abs(ghost_rect.top() - committed.top()) < 1.0
        assert abs(ghost_rect.right() - committed.right()) < 1.0
        assert abs(ghost_rect.bottom() - committed.bottom()) < 1.0

        # Cache hit returns exact same sprite object
        sp2 = cache.get(
            ax, fig, 1.0, co.formatted_text(), co.fontsize, co.color, co.alpha, False,
            box_visible=True, box_outline=True, ha="left", va="baseline",
        )
        assert sp2 is sp1

        # Half-typed invalid mathtext must not crash
        sp_bad = cache.get(
            ax, fig, 1.0, "broken $\\alpha", 9.5, "#000000", 1.0, False,
            box_visible=True, box_outline=True, ha="left", va="baseline",
        )
        assert sp_bad is not None

        # Thick box outline (5.0 pt) must not clip or stain the reused RendererAgg buffer
        sp_thick = cache.get(
            ax, fig, 1.0, "Hi", 10.0, "#000000", 1.0, False,
            box_visible=True, box_outline=True, box_shape="square", box_linewidth=5.0, ha="center", va="center",
        )
        assert sp_thick is not None
        img = sp_thick.image
        assert all(img.pixelColor(x, 0).alpha() == 0 and img.pixelColor(x, img.height() - 1).alpha() == 0 for x in range(img.width()))
        assert all(img.pixelColor(0, y).alpha() == 0 and img.pixelColor(img.width() - 1, y).alpha() == 0 for y in range(img.height()))
        # Subsequent smaller render should leave the outer area of the scratch buffer completely clear
        import numpy as np
        cache.get(ax, fig, 1.0, "A", 8.0, "#000000", 1.0, False, box_visible=False, ha="center", va="center")
        buf = np.asarray(cache._renderer.buffer_rgba())
        dr0, dr1, dc0, dc1 = cache._dirty_slice
        outer = buf[:, :, 3].copy()
        outer[dr0:dr1, dc0:dc1] = 0
        assert not outer.any()
        cache.clear()
        plt.close(fig)


def test_toolbar_copy_to_clipboard_and_clear_all_confirmation(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    def _is_reddish(act_or_icon):
        icon = act_or_icon.icon() if hasattr(act_or_icon, "icon") else act_or_icon
        img = icon.pixmap(16, 16).toImage()
        reds = []
        for y in range(img.height()):
            for x in range(img.width()):
                c = img.pixelColor(x, y)
                if c.alpha() > 16:
                    reds.append(c.red() - c.green())
        return bool(reds) and (sum(reds) / len(reds)) > 60

    # Initially no artists -> top-bar trashcan is disabled and gray
    assert viewer._btn_clear_markup.isEnabled() is False
    assert _is_reddish(viewer._btn_clear_markup) is False

    hl = HLineElement(ax, 5.0)
    tx = TextElement(ax, (2.0, 8.0), text="Keep me")
    hl.apply()
    tx.apply()
    ctrl.store.add(hl)
    ctrl.store.add(tx)
    canvas.draw()
    qapp.processEvents()
    assert viewer._btn_clear_markup.isEnabled() is True
    assert _is_reddish(viewer._btn_clear_markup) is True

    # Copy during reposition must cancel reposition so clipboard never gets dimmed markup
    ctrl.start_reposition(hl, "move")
    assert ctrl.mode == "reposition"
    viewer._btn_copy.click()
    qapp.processEvents()
    assert ctrl.mode is None
    assert hl.artists[0].get_alpha() == pytest.approx(1.0)
    clip_img = QtWidgets.QApplication.clipboard().image()
    assert not clip_img.isNull()
    assert clip_img.width() == int(round(canvas.figure.bbox.width))
    assert clip_img.height() == int(round(canvas.figure.bbox.height))

    # Trashcan with No keeps all elements
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **kw: QtWidgets.QMessageBox.StandardButton.No),
    )
    viewer._btn_clear_markup.click()
    qapp.processEvents()
    assert len(ctrl.store.elements) == 2
    assert hl.artists and tx.artists

    # Trashcan with Yes clears all elements, removes their artists, and grays out button
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **kw: QtWidgets.QMessageBox.StandardButton.Yes),
    )
    viewer._btn_clear_markup.click()
    qapp.processEvents()
    assert ctrl.store.elements == []
    assert hl.artists == [] and tx.artists == []
    assert viewer._btn_clear_markup.isEnabled() is False
    assert _is_reddish(viewer._btn_clear_markup) is False

    # Undo restores elements and reactivates red trashcan
    ctrl.store.undo()
    qapp.processEvents()
    assert viewer._btn_clear_markup.isEnabled() is True
    assert _is_reddish(viewer._btn_clear_markup) is True

    viewer.close()
    qapp.processEvents()



def test_polyline_coordinates_table_edit_copy_paste_and_cancel(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(1.0, 2.0), (3.0, 4.0)])
    pl.apply()
    ctrl.store.add(pl)

    # Editor exposes Coordinates button for polylines
    ed = ElementEditorDialog(pl, parent=canvas)
    assert hasattr(ed, "_coords_btn")
    assert ed._coords_btn.text() == "Coordinates\u2026"
    ed.reject()

    # Live cell edit updates polyline, Cancel reverts
    dlg = PolylinePointsDialog(pl, parent=canvas)
    assert dlg.table.rowCount() == 2
    dlg.table.item(0, 0).setText("1.5")
    assert pl.points[0] == (1.5, 2.0)
    dlg.reject()
    assert pl.points == [(1.0, 2.0), (3.0, 4.0)]

    # Paste Excel TSV with header row expands table and updates points
    dlg2 = PolylinePointsDialog(pl, parent=canvas)
    n = dlg2.paste_text("X\tY\r\n10\t20\r\n30\t40\r\n50\t60\r\n")
    assert n == 3
    assert dlg2.table.rowCount() == 3
    assert pl.points == [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0)]

    # Copy selected rectangle outputs exact TSV to clipboard
    dlg2.table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 1, 1), True)
    tsv = dlg2.copy_selection()
    assert tsv == "10\t20\n30\t40"
    assert QtWidgets.QApplication.clipboard().text() == "10\t20\n30\t40"

    # CSV paste from row 1 overwrites rows 1..2; OK commits
    dlg2.table.clearSelection()
    dlg2.table.setCurrentCell(1, 0)
    dlg2.paste_text("3.5, 4.5\n5.5, 6.5")
    dlg2._ok()
    assert pl.points == [(10.0, 20.0), (3.5, 4.5), (5.5, 6.5)]

    # Fewer than 2 valid rows blocks OK
    dlg3 = PolylinePointsDialog(pl, parent=canvas)
    dlg3.table.selectAll()
    dlg3._delete_rows()
    dlg3._insert_row(at_end=True)
    dlg3.table.item(0, 0).setText("1")
    dlg3.table.item(0, 1).setText("2")
    dlg3._ok()
    assert dlg3.result() != QtWidgets.QDialog.DialogCode.Accepted
    dlg3.reject()
    assert pl.points == [(10.0, 20.0), (3.5, 4.5), (5.5, 6.5)]

    # Typo on row 1 must NOT be silently dropped as a header
    dlg4 = PolylinePointsDialog(pl, parent=canvas)
    dlg4.paste_text("1.0\t2.o\n3.0\t4.0\n5.0\t6.0")
    assert dlg4.table.item(0, 0).text() == "1.0"
    assert dlg4.table.item(0, 1).text() == "2.o"
    assert "ignored 1" in dlg4._status_lbl.text()

    # Real keyboard events via eventFilter: Ctrl+C, Ctrl+V, Delete
    dlg4.table.clearSelection()
    dlg4.table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(1, 0, 2, 1), True)
    ev_copy = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_C, QtCore.Qt.KeyboardModifier.ControlModifier
    )
    QtWidgets.QApplication.sendEvent(dlg4.table, ev_copy)
    assert QtWidgets.QApplication.clipboard().text() == "3.0\t4.0\n5.0\t6.0"

    dlg4.table.clearSelection()
    dlg4.table.setCurrentCell(0, 0)
    ev_paste = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_V, QtCore.Qt.KeyboardModifier.ControlModifier
    )
    QtWidgets.QApplication.sendEvent(dlg4.table, ev_paste)
    assert dlg4.table.item(0, 0).text() == "3.0"
    assert dlg4.table.item(0, 1).text() == "4.0"

    dlg4.table.setRangeSelected(QtWidgets.QTableWidgetSelectionRange(0, 0, 0, 0), True)
    _send_key(dlg4.table, QtCore.Qt.Key.Key_Delete)
    assert dlg4.table.item(0, 0).text() == ""
    dlg4.reject()

    viewer.close()
    qapp.processEvents()



def test_ctrl_z_undoes_deletions_and_polyline_delete_vertex(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    hl = HLineElement(ax, 5.0)
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)])
    hl.apply()
    pl.apply()
    ctrl.store.add(hl)
    ctrl.store.add(pl)

    # 1. Single delete + Ctrl+Z restores original order and artists
    ctrl.store.remove(hl)
    assert ctrl.store.elements == [pl]
    assert hl.artists == []
    _send_undo(canvas, qapp)
    assert ctrl.store.elements == [hl, pl]
    assert len(hl.artists) >= 1

    # 2. Clear All + Ctrl+Z restores every cleared element
    ctrl.store.clear()
    assert ctrl.store.elements == []
    _send_undo(canvas, qapp)
    assert ctrl.store.elements == [hl, pl]
    assert hl.artists and pl.artists

    # 3. Interactive delete_vertex removes nearest vertex and Ctrl+Z restores it
    ctrl.start_reposition(pl, "delete_vertex")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 8.0, canvas))
    assert ctrl.mode is None
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]

    # Editor disables Delete Vertex button when <= 2 points remain
    ed = ElementEditorDialog(pl, parent=canvas)
    del_v_btn = next(b for b in ed.findChildren(QtWidgets.QPushButton) if b.text() == "Delete Vertex")
    assert del_v_btn.isEnabled() is False
    ed.reject()

    # Ctrl+Z restores the deleted middle vertex
    _send_undo(canvas, qapp)
    assert pl.points == [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)]

    # Context menu: Clear All is removed; Delete is red trashcan with confirm; Delete Vertex is neutral
    q_pl = _qt_pt(ax, 5.0, 8.0, canvas)
    menu = ctrl.build_context_menu(q_pl, parent=canvas)
    by_text = {a.text(): a for a in menu.actions() if a.text()}
    assert "Clear All" not in by_text
    assert "Delete Vertex" in by_text and "Delete" in by_text

    def _is_reddish(act):
        img = act.icon().pixmap(16, 16).toImage()
        reds = []
        for y in range(img.height()):
            for x in range(img.width()):
                c = img.pixelColor(x, y)
                if c.alpha() > 16:
                    reds.append(c.red() - c.green())
        return bool(reds) and (sum(reds) / len(reds)) > 60

    assert _is_reddish(by_text["Delete"]) is True
    assert _is_reddish(by_text["Delete Vertex"]) is False

    # Confirm No keeps element; Yes removes it
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **kw: QtWidgets.QMessageBox.StandardButton.No),
    )
    by_text["Delete"].trigger()
    assert pl in ctrl.store.elements
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        staticmethod(lambda *a, **kw: QtWidgets.QMessageBox.StandardButton.Yes),
    )
    by_text["Delete"].trigger()
    assert pl not in ctrl.store.elements

    viewer.close()
    qapp.processEvents()



def _send_undo(widget, qapp):
    ev = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier
    )
    QtWidgets.QApplication.sendEvent(widget, ev)
    qapp.processEvents()


def test_ctrl_z_is_ignored_during_a_reposition_tool(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)])
    pl.apply()
    ctrl.store.add(pl)

    ctrl.start_reposition(pl, "delete_vertex")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 8.0, canvas))
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]

    ctrl.start_reposition(pl, "move_vertex")
    _send_undo(canvas, qapp)
    assert ctrl.mode == "reposition"
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]

    ctrl.cancel()
    qapp.processEvents()
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]
    _send_undo(canvas, qapp)
    assert pl.points == [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)]

    viewer.close()
    qapp.processEvents()



def test_undo_keeps_later_edits_in_action_order(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)])
    pl.apply()
    ctrl.store.add(pl)
    old_color = pl.color

    ctrl.start_reposition(pl, "delete_vertex")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 8.0, canvas))
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]

    def fake_editor_exec(self):
        self._set("color", "#FF3355")
        self._ok()
        return self.result()

    monkeypatch.setattr(ElementEditorDialog, "exec", fake_editor_exec)
    ctrl.open_editor(pl)
    qapp.processEvents()
    assert pl.color == "#FF3355"

    _send_undo(canvas, qapp)
    assert pl.color == old_color
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]

    ctrl.start_reposition(pl, "move_vertex")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 1.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    assert pl.points[0] == pytest.approx((2.0, 2.0))

    _send_undo(canvas, qapp)
    assert pl.points == [(1.0, 1.0), (9.0, 2.0)]
    _send_undo(canvas, qapp)
    assert pl.points == [(1.0, 1.0), (5.0, 8.0), (9.0, 2.0)]

    viewer.close()
    qapp.processEvents()



def test_polyline_coordinates_keep_bad_first_pasted_row(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    original = [(50.0, 60.0), (70.0, 80.0), (90.0, 100.0)]
    pl = PolylineElement(ax, original)
    pl.apply()
    ctrl.store.add(pl)

    dlg = PolylinePointsDialog(pl, parent=canvas)
    dlg.paste_text("1.o\t2.o\n7.0\t8.0\n9.0\t10.0")
    assert dlg.table.rowCount() == 3
    assert dlg.table.item(0, 0).text() == "1.o"
    assert dlg.table.item(0, 1).text() == "2.o"
    assert dlg.table.item(2, 0).text() == "9.0"
    assert dlg.table.item(2, 1).text() == "10.0"
    assert "ignored 1" in dlg._status_lbl.text()
    assert pl.points == [(7.0, 8.0), (9.0, 10.0)]
    dlg.reject()
    assert pl.points == original

    viewer.close()
    qapp.processEvents()



def test_polyline_coordinates_preserve_unchanged_numbers(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    p0 = (1.2345678901234567, 2.345678901234567)
    p1 = (3.141592653589793, 2.718281828459045)
    pl = PolylineElement(ax, [p0, p1])
    pl.apply()
    ctrl.store.add(pl)

    dlg = PolylinePointsDialog(pl, parent=canvas)
    dlg._ok()
    assert pl.points == [p0, p1]

    dlg2 = PolylinePointsDialog(pl, parent=canvas)
    dlg2.table.item(0, 0).setText("9.5")
    assert pl.points == [(9.5, p0[1]), p1]
    dlg2.reject()
    assert pl.points == [p0, p1]

    viewer.close()
    qapp.processEvents()



def test_context_menu_hides_delete_vertex_at_two_points(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 5.0)])
    pl.apply()
    ctrl.store.add(pl)

    menu = ctrl.build_context_menu(_qt_pt(ax, 3.0, 3.0, canvas), parent=canvas)
    by_text = {a.text() for a in menu.actions() if a.text()}
    assert "Delete Vertex" not in by_text
    assert "Delete" in by_text

    viewer.close()
    qapp.processEvents()



def test_delete_vertex_button_tracks_coordinates_edits(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(1.0, 1.0), (5.0, 5.0)])
    pl.apply()
    ctrl.store.add(pl)

    ed = ElementEditorDialog(pl, parent=canvas)
    del_btn = next(b for b in ed.findChildren(QtWidgets.QPushButton) if b.text() == "Delete Vertex")
    assert del_btn.isEnabled() is False

    def fake_exec(self):
        self._insert_row(at_end=True)
        self._set_cell(2, 0, "9")
        self._set_cell(2, 1, "9")
        self._sync_to_element()
        self._ok()
        return self.result()

    monkeypatch.setattr(PolylinePointsDialog, "exec", fake_exec)
    ed._open_polyline_table()
    assert pl.points == [(1.0, 1.0), (5.0, 5.0), (9.0, 9.0)]
    assert del_btn.isEnabled() is True

    ed.reject()
    viewer.close()
    qapp.processEvents()



def test_cancel_new_text_note_does_not_push_undo(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    monkeypatch.setattr(ElementEditorDialog, "exec", lambda self: (self.reject(), 0)[1])
    ctrl.start_tool("text")
    ctrl.on_left_click(_qt_pt(ax, 5.0, 5.0, canvas))
    assert ctrl.store.elements == []
    assert ctrl.store.can_undo is False

    _send_undo(canvas, qapp)
    assert ctrl.store.elements == []

    viewer.close()
    qapp.processEvents()



def test_save_figure_cancels_reposition_so_markup_is_not_dimmed(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    hl = HLineElement(ax, 5.0, color="#FF0000", alpha=1.0)
    hl.apply()
    ctrl.store.add(hl)

    ctrl.start_reposition(hl, "move")
    assert ctrl.mode == "reposition"
    assert hl.artists[0].get_alpha() < 1.0

    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "saved.png")
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (out_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")
        assert os.path.exists(out_path)

    assert ctrl.mode is None
    assert hl.artists[0].get_alpha() == pytest.approx(1.0)

    viewer.close()
    qapp.processEvents()



def test_text_element_highlight_uses_actual_rendered_bounds(qapp):
    from plotcollector.elements import _text_artist_qt_rect

    viewer, canvas, ax = _make_viewer(qapp)
    h = float(canvas.height())
    dpr = float(canvas.device_pixel_ratio)
    tx = TextElement(ax, (1.0, 5.0), text="Long multi-line note\nSecond line\nThird line", fontsize=14)
    tx.apply()
    canvas.draw()
    actual = _text_artist_qt_rect(tx.artists[0], h, dpr)
    assert actual is not None and actual.width() > 100 and actual.height() > 50

    rects = []

    class _SpyPainter(QtGui.QPainter):
        def drawRect(self, rect):
            rects.append(QtCore.QRectF(rect))
            super().drawRect(rect)

        def drawRoundedRect(self, rect, *args):
            rects.append(QtCore.QRectF(rect))
            super().drawRoundedRect(rect, *args)

    img = QtGui.QImage(canvas.width(), canvas.height(), QtGui.QImage.Format.Format_RGBA8888)
    p = _SpyPainter(img)
    tx.paint_highlight(p, h, dpr, False)
    p.end()

    assert len(rects) == 1
    assert rects[0].width() == pytest.approx(actual.width() + 4.0, abs=1.0)
    assert rects[0].height() == pytest.approx(actual.height() + 4.0, abs=1.0)

    viewer.close()
    qapp.processEvents()


def test_invalid_latex_in_labels_and_mixed_escaped_dollar_preview(qapp):
    from plotcollector.elements import MeasurementElement
    from plotcollector.label_cache import _MplLabelSpriteCache

    viewer, canvas, ax = _make_viewer(qapp)
    bad = r"$\frac{1}{$"

    tx = TextElement(ax, (1.0, 5.0), text=bad)
    tx.apply()
    co = CalloutElement(ax, (2.0, 2.0), (5.0, 6.0), text=bad)
    co.apply()
    ms = MeasurementElement(ax, "vertical", (2.0, 2.0), (2.0, 6.0), 4.0, label_text=bad)
    ms.apply()
    canvas.draw()
    qapp.processEvents()

    assert tx.artists[0].get_parse_math() is False
    assert co.artists[0].get_parse_math() is False
    assert ms.artists[-1].get_parse_math() is False

    cache = _MplLabelSpriteCache()
    mixed = r"\$cost $\frac{1}{$"
    sp = cache.get(ax, canvas.figure, float(canvas.device_pixel_ratio), mixed, 10.0, "#111111", 1.0, False)
    assert sp is not None and not sp.image.isNull()

    # Oversized preview grows renderer, clear_throttle() shrinks it back to base size.
    wide = " ".join(["word"] * 80)
    sp_wide = cache.get(ax, canvas.figure, float(canvas.device_pixel_ratio), wide, 14.0, "#111111", 1.0, False)
    assert sp_wide is not None
    assert cache._r_w > cache._BASE_W
    cache.clear_throttle()
    assert cache._r_w == cache._BASE_W and cache._r_h == cache._BASE_H
    assert cache._renderer is None
    cache.clear()

    viewer.close()
    qapp.processEvents()


def test_markup_store_add_is_undoable(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    h1 = HLineElement(ax, 2.0)
    h1.apply()
    ctrl.store.add(h1)
    h2 = HLineElement(ax, 6.0)
    h2.apply()
    ctrl.store.add(h2)
    assert ctrl.store.elements == [h1, h2]

    assert ctrl.store.undo() is True
    assert ctrl.store.elements == [h1]
    assert h2.artists == []
    assert ctrl.store.undo() is True
    assert ctrl.store.elements == []
    assert h1.artists == []

    viewer.close()
    qapp.processEvents()


def test_polyline_points_dialog_filters_invalid_and_non_finite_rows(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    pl = PolylineElement(ax, [(1.0, 2.0), (3.0, 4.0)])
    pl.apply()

    dlg = PolylinePointsDialog(pl, parent=canvas)
    dlg.paste_text("nan\t1.0\n2.0\tinf\nbad\trow\n5.0\t6.0\n7.0\t8.0")
    pts, invalid = dlg._collect_points()
    assert pts == [(5.0, 6.0), (7.0, 8.0)]
    assert invalid == 3
    dlg.reject()
    assert pl.points == [(1.0, 2.0), (3.0, 4.0)]

    # Fewer than 2 valid rows prevents _ok() from accepting.
    dlg2 = PolylinePointsDialog(pl, parent=canvas)
    dlg2.paste_text("bad\trow\n1.0\tnan")
    dlg2._ok()
    assert dlg2.result() == 0
    dlg2.reject()

    viewer.close()
    qapp.processEvents()


def test_context_menu_schedules_delete_later(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    deleted = []
    orig_build = canvas.tool_controller.build_context_menu

    def _spy_build(pos, parent=None):
        menu = orig_build(pos, parent=parent)
        orig_del = menu.deleteLater
        menu.deleteLater = lambda: (deleted.append(menu), orig_del())[1]
        monkeypatch.setattr(menu, "exec", lambda _pos: (_ for _ in ()).throw(RuntimeError("boom")))
        return menu

    monkeypatch.setattr(canvas.tool_controller, "build_context_menu", _spy_build)
    ev = QtGui.QContextMenuEvent(
        QtGui.QContextMenuEvent.Reason.Mouse,
        QtCore.QPoint(100, 100),
        QtCore.QPoint(100, 100),
    )
    with pytest.raises(RuntimeError, match="boom"):
        canvas.contextMenuEvent(ev)
    assert len(deleted) == 1

    viewer.close()
    qapp.processEvents()


def test_edit_mode_does_not_swallow_tab_or_mutate_snap_mode(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl, overlay = canvas.tool_controller, canvas.tool_overlay
    ctrl.start_tool("edit")
    assert overlay.snap_mode == "ALL"

    ev = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.Key.Key_Tab,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    handled = viewer.eventFilter(canvas, ev)
    assert handled is False
    assert overlay.snap_mode == "ALL"

    viewer.close()
    qapp.processEvents()


def test_ctrl_z_ignored_while_drawing_polyline(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    hl = HLineElement(ax, y=2.0)
    hl.apply()
    ctrl.store.add(hl)

    ctrl.start_tool("polyline")
    ctrl.on_left_click(QtCore.QPointF(*data_to_qt(ax, 1.0, 1.0, float(canvas.height()), float(canvas.device_pixel_ratio))))
    ev = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.Key.Key_Z,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )
    handled = viewer.eventFilter(canvas, ev)
    assert handled is False
    assert hl in ctrl.store.elements

    ctrl.cancel()
    viewer.close()
    qapp.processEvents()


def test_editor_coordinate_inputs_preserve_extreme_precision(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    tiny = 1.23456789e-7
    hl = HLineElement(ax, y=tiny)
    hl.apply()
    dlg = ElementEditorDialog(hl, parent=canvas)
    edit = next(w for w in dlg.findChildren(QtWidgets.QLineEdit) if w.text() == repr(tiny))
    edit.setText("2e-9")
    edit.textEdited.emit("2e-9")
    assert hl.y == pytest.approx(2e-9)
    edit.setText("1e15")
    edit.textEdited.emit("1e15")
    assert hl.y == pytest.approx(1e15)
    dlg.reject()
    assert hl.y == tiny

    viewer.close()
    qapp.processEvents()


def test_delete_vertex_tooltip_matches_enabled_state(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    pl2 = PolylineElement(ax, [(0.0, 0.0), (1.0, 1.0)])
    pl2.apply()
    dlg2 = ElementEditorDialog(pl2, parent=canvas)
    btn2 = next(b for b in dlg2.findChildren(QtWidgets.QPushButton) if b.text() == "Delete Vertex")
    assert not btn2.isEnabled()
    assert btn2.toolTip() == "Polyline needs at least 2 vertices"
    dlg2.reject()

    pl3 = PolylineElement(ax, [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
    pl3.apply()
    dlg3 = ElementEditorDialog(pl3, parent=canvas)
    btn3 = next(b for b in dlg3.findChildren(QtWidgets.QPushButton) if b.text() == "Delete Vertex")
    assert btn3.isEnabled()
    assert btn3.toolTip() == ""
    dlg3.reject()

    viewer.close()
    qapp.processEvents()


def test_copy_figure_handles_savefig_error(qapp, monkeypatch):
    viewer, canvas, _ax = _make_viewer(qapp)
    monkeypatch.setattr(
        canvas.figure,
        "savefig",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("render boom")),
    )
    viewer._copy_figure_to_clipboard()
    assert viewer._coord_lbl.text() == "Copy failed"

    viewer.close()
    qapp.processEvents()


def test_move_vertex_invalid_resolve_stays_active_and_not_stuck_dimmed(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])
    pl.apply()
    ctrl.store.add(pl)
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    p1 = data_to_qt(ax, 1.0, 1.0, ch, dpr)

    ctrl.start_reposition(pl, "move_vertex")
    ctrl.on_left_click(QtCore.QPointF(*p1))
    monkeypatch.setattr(ctrl, "resolve_point", lambda *_a, **_kw: None)
    ctrl.on_left_click(QtCore.QPointF(*p1))
    assert ctrl.mode == "reposition"
    ctrl.cancel()
    assert pl.artists[0].get_alpha() == pytest.approx(1.0)

    viewer.close()
    qapp.processEvents()


def test_delete_after_live_edit_restores_original_on_undo(qapp, monkeypatch):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    hl = HLineElement(ax, 2.0, color="#ff0000")
    hl.apply()
    ctrl.store.add(hl)

    def _fake_exec(self):
        self._set("y", 9.0)
        self._set("color", "#00ff00")
        self.action = "delete"
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(ElementEditorDialog, "exec", _fake_exec)
    ctrl.open_editor(hl)
    assert hl not in ctrl.store.elements
    assert ctrl.store.undo() is True
    assert hl in ctrl.store.elements
    assert hl.y == pytest.approx(2.0)
    assert hl.color == "#ff0000"

    viewer.close()
    qapp.processEvents()


def test_polyline_paste_keeps_nan_and_inf_as_invalid_rows(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    pl = PolylineElement(ax, [(0.0, 0.0), (1.0, 1.0)])
    pl.apply()
    dlg = PolylinePointsDialog(pl, parent=canvas)
    dlg.paste_text("nan\tinf\n2.0\t3.0\n4.0\t5.0")
    assert dlg.table.rowCount() == 3
    assert dlg.table.item(0, 0).text() == "nan"
    assert "ignored 1" in dlg._status_lbl.text()
    assert pl.points == [(2.0, 3.0), (4.0, 5.0)]
    dlg.reject()

    viewer.close()
    qapp.processEvents()


def test_redraw_context_menu_and_undo_guard_mid_placement(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    pl = PolylineElement(ax, [(0.0, 0.0), (1.0, 1.0)])
    pl.apply()
    ctrl.store.add(pl)
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    p0 = data_to_qt(ax, 0.0, 0.0, ch, dpr)
    p1 = data_to_qt(ax, 1.0, 0.5, ch, dpr)

    # Context menu offers Finish/Cancel during polyline redraw
    ctrl.start_reposition(pl, "redraw")
    ctrl.on_left_click(QtCore.QPointF(*p0))
    ctrl.on_left_click(QtCore.QPointF(*p1))
    menu = ctrl.build_context_menu(QtCore.QPointF(*p1), parent=canvas)
    labels = [a.text() for a in menu.actions() if a.text()]
    assert "Finish" in labels and "Cancel" in labels
    menu.deleteLater()
    ctrl.cancel()

    # Ctrl+Z is ignored mid-placement for measure_v
    ctrl.start_tool("measure_v")
    ctrl.on_left_click(QtCore.QPointF(*p0))
    ev = QtGui.QKeyEvent(
        QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier
    )
    assert viewer.eventFilter(canvas, ev) is False
    assert pl in ctrl.store.elements
    ctrl.cancel()

    viewer.close()
    qapp.processEvents()


def test_edit_hover_cleared_on_undo_and_remove(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    hl = HLineElement(ax, 5.0)
    hl.apply()
    ctrl.store.add(hl)

    ctrl.start_tool("edit")
    ctrl._hovered_element = hl
    assert ctrl.store.undo() is True
    assert ctrl._hovered_element is None

    hl2 = VLineElement(ax, 4.0)
    hl2.apply()
    ctrl.store.add(hl2)
    ctrl._hovered_element = hl2
    ctrl.store.remove(hl2)
    assert ctrl._hovered_element is None

    viewer.close()
    qapp.processEvents()


def test_dotted_label_tokens_do_not_crash_and_safe_parse_math():
    from plotcollector.elements import format_measurement_text, safe_parse_math

    assert format_measurement_text("vertical", 1.0, 2.0, label_text="{delta.real}") == "{delta.real}"
    assert format_measurement_text("vertical", 1.0, 2.0, label_text="{delta} {pct.upper}") == "+1.000 {pct.upper}"

    fig, ax = plt.subplots()
    co = CalloutElement(ax, (1.0, 2.0), (3.0, 4.0), text="{x} {y.upper}", decimals=1)
    assert co.formatted_text() == "1.0 {y.upper}"

    assert safe_parse_math("plain label", fig) is True
    assert safe_parse_math(r"$x^2 + 1$", fig) is True
    assert safe_parse_math(r"$\frac{1}{$", fig) is False
    assert safe_parse_math(r"\$100", fig) is True
    plt.close(fig)


def test_text_element_rotation_and_editor_revert(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    t = TextElement(ax, (3.0, 4.0), text="Sloped note")
    t.apply()
    assert t.rotation == pytest.approx(0.0)
    assert t.artists[0].get_rotation() == pytest.approx(0.0)

    dlg = ElementEditorDialog(t, parent=canvas)
    assert dlg._rotation_spin.value() == pytest.approx(0.0)
    dlg._rotation_spin.setValue(45.0)
    assert t.rotation == pytest.approx(45.0)
    assert t.artists[0].get_rotation() == pytest.approx(45.0)

    ctrl.start_reposition(t, "move")
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 5.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.cancel()

    dlg.reject()
    assert t.rotation == pytest.approx(0.0)
    assert t.artists[0].get_rotation() == pytest.approx(0.0)

    viewer.close()
    qapp.processEvents()


def test_axline_slope_defaults_off_and_handles_vertical_and_revert(qapp):
    viewer, canvas, ax = _make_viewer(qapp)
    line = AxLineElement(ax, (1.0, 2.0), (5.0, 10.0))
    line.apply()
    assert line.show_slope is False
    assert len(line.artists) == 1
    assert line.slope() == pytest.approx(2.0)

    dlg = ElementEditorDialog(line, parent=canvas)
    assert dlg._show_slope_chk.isChecked() is False
    dlg._show_slope_chk.setChecked(True)
    assert len(line.artists) == 2
    assert line.artists[1].get_text() == "m = 2.000"
    dlg._decimals_spin.setValue(1)
    assert line.artists[1].get_text() == "m = 2.0"

    dlg.reject()
    assert line.show_slope is False
    assert line.decimals == 3
    assert len(line.artists) == 1

    vline = AxLineElement(ax, (3.0, 1.0), (3.0, 9.0), show_slope=True)
    vline.apply()
    assert vline.slope() is None
    assert vline.artists[1].get_text() == "m = \u221e"

    # Move Slope moves only the slope label while leaving p1/p2 untouched.
    ctrl = canvas.tool_controller
    assert ("move_slope", "Move Slope") in vline.reposition_modes()
    ctrl.store.add(vline)
    ctrl.start_reposition(vline, "move_slope")
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 7.0, 6.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 7.0, 6.0, canvas))
    assert vline.p1 == (3.0, 1.0)
    assert vline.p2 == (3.0, 9.0)
    assert vline.slope_pos[0] == pytest.approx(7.0, abs=1e-2)
    assert vline.slope_pos[1] == pytest.approx(6.0, abs=1e-2)

    viewer.close()
    qapp.processEvents()


def test_span_element_and_undo_button_with_markup_count(qapp):
    from plotcollector.elements import SpanElement

    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller
    assert viewer._btn_undo.isEnabled() is False
    assert viewer._markup_count_lbl.isVisible() is False

    # Two-click horizontal band preserves axes limits and updates count/undo button
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    ctrl.start_tool("hspan")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 3.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 7.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 5.0, 7.0, canvas))
    assert ctrl.mode is None
    band = ctrl.store.elements[-1]
    assert isinstance(band, SpanElement)
    assert band.orientation == "horizontal"
    assert band.v0 == pytest.approx(3.0, abs=1e-2)
    assert band.v1 == pytest.approx(7.0, abs=1e-2)
    assert not hasattr(band, "show_label")
    assert not hasattr(band, "fontsize")
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    assert getattr(band.artists[0], "_pc_non_snappable", False) is True
    assert viewer._btn_undo.isEnabled() is True
    assert viewer._markup_count_lbl.isVisible() is True
    assert viewer._markup_count_lbl.text() == "1"

    # Undo toolbar button removes band and clears count
    viewer._btn_undo.click()
    qapp.processEvents()
    assert len(ctrl.store.elements) == 0
    assert viewer._btn_undo.isEnabled() is False
    assert viewer._markup_count_lbl.isVisible() is False

    # Reposition Edge 2 on a vertical band + border line style control
    vs = SpanElement(ax, "vertical", 2.0, 4.0, hatch="/", hatch_density=3)
    vs.apply()
    ctrl.store.add(vs)
    assert vs.artists[0].get_hatch() == "///"
    bdlg = ElementEditorDialog(vs, parent=canvas)
    assert bdlg._span_ls_combo.isEnabled() is False
    bdlg._span_bw_spin.setValue(1.5)
    assert bdlg._span_ls_combo.isEnabled() is True
    bdlg._span_ls_combo.setCurrentText("--")
    assert vs.linestyle == "--"
    # Border renders on the edge lines at full border opacity, independent of fill_alpha.
    assert vs.artists[0].get_linewidth() == 0.0
    assert vs.artists[1].get_linestyle() == "--"
    assert vs.artists[1].get_alpha() == pytest.approx(1.0)
    assert getattr(vs.artists[1], "_pc_invisible_snap", False) is False
    bdlg._ok()
    ctrl.start_reposition(vs, "move_end")
    ctrl.on_left_click(_qt_pt(ax, 6.0, 5.0, canvas))
    assert vs.v1 == pytest.approx(6.0, abs=1e-2)

    viewer.close()
    qapp.processEvents()


def test_polygon_band_fill_patterns_and_primitive_shapes(qapp):
    from plotcollector.elements import ShapeElement, SpanElement

    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # Polyline fill is grayed out until "Closed polygon" is checked
    pl = PolylineElement(ax, [(1, 1), (4, 1), (2.5, 4)], closed=False)
    pl.apply()
    dlg = ElementEditorDialog(pl, parent=canvas)
    assert dlg._fill_chk.isEnabled() is False
    assert dlg._fill_hatch_combo.isEnabled() is False
    dlg._closed_chk.setChecked(True)
    assert dlg._fill_chk.isEnabled() is True
    dlg._fill_chk.setChecked(True)
    assert dlg._fill_hatch_combo.isEnabled() is True
    dlg._fill_alpha_spin.setValue(0.35)
    assert dlg._fill_density_spin.isEnabled() is False
    dlg._fill_hatch_combo.setCurrentIndex(1)  # "/"
    assert dlg._fill_density_spin.isEnabled() is True
    dlg._fill_density_spin.setValue(4)
    assert pl.fill_enabled is True
    assert pl.fill_alpha == pytest.approx(0.35)
    assert pl.hatch == "/"
    assert pl.hatch_density == 4
    assert len(pl.artists) == 2
    assert pl.artists[1].get_hatch() == "////"
    assert getattr(pl.artists[1], "_pc_non_snappable", False) is True
    dlg.reject()
    assert pl.closed is False and pl.fill_enabled is False and len(pl.artists) == 1

    # SpanElement supports fill toggle, alpha, and hatch pattern
    sp = SpanElement(ax, "horizontal", 2.0, 5.0, fill_alpha=0.25, hatch="x")
    sp.apply()
    assert sp.artists[0].get_hatch() == "x"
    assert sp.artists[0].get_alpha() == pytest.approx(0.25)

    # All 5 primitive shapes place via real geometry, preserve axes limits, and expose Fill controls
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    for s in ("rect", "square", "oval", "circle"):
        ctrl.start_tool(f"shape_{s}")
        ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
        canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 6.0, canvas))
        assert not canvas.grab().isNull()
        ctrl.on_left_click(_qt_pt(ax, 5.0, 6.0, canvas))
        el = ctrl.store.elements[-1]
        assert isinstance(el, ShapeElement) and el.shape == s
        assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
        assert getattr(el.artists[-1], "_pc_markup", False) is True
        if s == "circle":
            assert el.center == pytest.approx((2.0, 2.0), abs=1e-2)
            assert el.radius == pytest.approx(5.0, abs=1e-2)
            ctrl.start_reposition(el, "move_radius")
            ctrl.on_left_click(_qt_pt(ax, 2.0, 4.0, canvas))
            assert el.radius == pytest.approx(2.0, abs=1e-2)
        elif s == "oval":
            assert el.center == pytest.approx((2.0, 2.0), abs=1e-2)
            assert el.rx == pytest.approx(3.0, abs=1e-2)
            assert el.ry == pytest.approx(4.0, abs=1e-2)
        elif s == "square":
            assert el.center == pytest.approx((2.0, 2.0), abs=1e-2)
            assert el.side == pytest.approx(8.0, abs=1e-2)
        else:
            assert el.rect_width == pytest.approx(3.0, abs=1e-2)
            assert el.rect_height == pytest.approx(4.0, abs=1e-2)

    # Triangle places via 3 vertices and supports moving individual vertices + fill/hatch
    ctrl.start_tool("shape_triangle")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 1.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 5.0, 2.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 3.0, 7.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 3.0, 7.0, canvas))
    sh = ctrl.store.elements[-1]
    assert isinstance(sh, ShapeElement) and sh.shape == "triangle"
    assert sh.vertices[2] == pytest.approx((3.0, 7.0), abs=1e-2)
    sdlg = ElementEditorDialog(sh, parent=canvas)
    sdlg._fill_chk.setChecked(True)
    sdlg._fill_hatch_combo.setCurrentIndex(3)  # "x"
    sdlg._ok()
    assert len(sh.artists) == 4 and sh.artists[0].get_hatch() == "x"
    ctrl.start_reposition(sh, "move_v2")
    ctrl.on_left_click(_qt_pt(ax, 8.0, 7.0, canvas))
    assert sh.p2 == pytest.approx((8.0, 7.0), abs=1e-2)

    # Foci ellipse: classic 3-4-5 check (foci (-3, 0), (3, 0), point (0, 4) -> a=5, b=4, angle=0)
    ctrl.start_tool("shape_foci_ellipse")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 5.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 8.0, 5.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 8.0, 5.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 5.0, 9.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 5.0, 9.0, canvas))
    fe = ctrl.store.elements[-1]
    assert isinstance(fe, ShapeElement) and fe.shape == "foci_ellipse"
    cx, cy, a, b, angle_deg = fe.foci_params()
    assert (cx, cy) == pytest.approx((5.0, 5.0), abs=1e-2)
    assert a == pytest.approx(5.0, abs=1e-2)
    assert b == pytest.approx(4.0, abs=1e-2)
    assert angle_deg == pytest.approx(0.0, abs=1e-1)
    assert len(fe.artists[-1].get_xdata()) == 3  # center + both foci snappable

    # Corner-to-corner square keeps Corner 1 anchored and produces equal side lengths
    ctrl.start_tool("shape_square_corners")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 2.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 4.0, 7.0, canvas))
    sc = ctrl.store.elements[-1]
    assert isinstance(sc, ShapeElement) and sc.shape == "square_corners"
    assert sc._bounds() == pytest.approx((1.0, 2.0, 5.0, 5.0), abs=1e-2)

    viewer.close()
    qapp.processEvents()


def test_find_snap_hits_band_edges_primitives_and_arrow_ends(qapp):
    from plotcollector.elements import MeasurementElement, ShapeElement, SpanElement
    from plotcollector.snap import find_snap

    viewer, canvas, ax = _make_viewer(qapp)
    ax.lines[0].set_visible(False)
    ch, dpr = float(canvas.height()), float(canvas.device_pixel_ratio)
    cache = canvas.magnifier._spatial

    # Band snaps to edge line, not interior
    band = SpanElement(ax, "horizontal", 2.0, 8.0, fill_alpha=0.2)
    band.apply()
    canvas.draw()
    p_edge = _qt_pt(ax, 5.0, 2.0, canvas)
    p_mid = _qt_pt(ax, 5.0, 5.0, canvas)
    hit_edge = find_snap(canvas.figure, p_edge.x(), p_edge.y(), canvas.size(), dpr, cache, mode="ALL")
    assert hit_edge is not None and hit_edge.is_markup is True and hit_edge.y_data == pytest.approx(2.0, abs=1e-2)
    assert find_snap(canvas.figure, p_mid.x(), p_mid.y(), canvas.size(), dpr, cache, mode="ALL") is None

    # Circle snaps to center and perimeter, and ignores empty bounding-box corner in hit_test
    circle = ShapeElement(ax, "circle", (5.0, 5.0), (7.0, 7.0))
    circle.apply()
    canvas.draw()
    p_center = _qt_pt(ax, 5.0, 5.0, canvas)
    p_rim = _qt_pt(ax, 7.0, 5.0, canvas)
    p_corner = _qt_pt(ax, 7.0, 7.0, canvas)
    hit_c = find_snap(canvas.figure, p_center.x(), p_center.y(), canvas.size(), dpr, cache, mode="ALL")
    hit_r = find_snap(canvas.figure, p_rim.x(), p_rim.y(), canvas.size(), dpr, cache, mode="ALL")
    assert hit_c is not None and (hit_c.x_data, hit_c.y_data) == pytest.approx((5.0, 5.0), abs=1e-2)
    assert hit_r is not None and (hit_r.x_data, hit_r.y_data) == pytest.approx((7.0, 5.0), abs=1e-2)
    assert circle.hit_test(p_corner.x(), p_corner.y(), ch, dpr) is None

    # Measurement snaps only to arrow endpoints (not witness line) and handles empty label hit_test
    m = MeasurementElement(ax, "vertical", (1.0, 1.0), (1.0, 9.0), 9.0, show_delta=False, show_pct=False)
    m.apply()
    canvas.draw()
    p_end = _qt_pt(ax, 9.0, 9.0, canvas)
    p_wit = _qt_pt(ax, 4.0, 9.0, canvas)
    hit_end = find_snap(canvas.figure, p_end.x(), p_end.y(), canvas.size(), dpr, cache, mode="ALL")
    assert hit_end is not None and (hit_end.x_data, hit_end.y_data) == pytest.approx((9.0, 9.0), abs=1e-2)
    assert find_snap(canvas.figure, p_wit.x(), p_wit.y(), canvas.size(), dpr, cache, mode="ALL") is None
    assert m.hit_test(p_end.x(), p_end.y(), ch, dpr) is not None

    # Fill color button updates live when stroke color changes and fill_color is unset
    dlg = ElementEditorDialog(circle, parent=canvas)
    assert dlg._fill_color_btn.text().lower() == circle.color.lower()
    dlg._select_color("#000000")
    assert dlg._fill_color_btn.text() == "#000000"
    dlg.reject()

    viewer.close()
    qapp.processEvents()


def test_engineer_tools_diagonal_duplicate_nudge_style_copy_extrema(qapp):
    from plotcollector.elements import DiagonalMeasurementElement, PointElement

    viewer, canvas, ax = _make_viewer(qapp)
    ctrl = canvas.tool_controller

    # 1. Diagonal 2-point measurement (3-4-5 triangle -> dx=3, dy=4, d=5, m=1.333, theta=53.1)
    ctrl.start_tool("measure_d")
    ctrl.on_left_click(_qt_pt(ax, 1.0, 2.0, canvas))
    canvas.tool_overlay.update_cursor(_qt_pt(ax, 4.0, 6.0, canvas))
    assert not canvas.grab().isNull()
    ctrl.on_left_click(_qt_pt(ax, 4.0, 6.0, canvas))
    dm = ctrl.store.elements[-1]
    assert isinstance(dm, DiagonalMeasurementElement)
    mt = dm.metrics()
    assert mt["dx"] == pytest.approx(3.0, abs=1e-2)
    assert mt["dy"] == pytest.approx(4.0, abs=1e-2)
    assert mt["dist"] == pytest.approx(5.0, abs=1e-2)
    assert mt["angle"] == pytest.approx(53.13, abs=0.2)
    assert dm.fontsize == pytest.approx(8.0)

    # Toggle slope/angle/inv_dx in editor
    dlg = ElementEditorDialog(dm, parent=canvas)
    dlg._show_slope_chk.setChecked(True)
    dlg._show_angle_chk.setChecked(True)
    dlg._show_inv_dx_chk.setChecked(True)
    assert "m  =" in dm.formatted_text()
    assert "\u03b8  =" in dm.formatted_text()
    assert "1/\u0394x =" in dm.formatted_text()
    dlg._ok()

    # 2. Copy readout to clipboard
    copied = ctrl.copy_element_readout(dm)
    assert "5.000" in copied
    assert QtWidgets.QApplication.clipboard().text() == copied

    # 3. Duplicate element
    clone = ctrl.duplicate_element(dm)
    assert clone is not None and clone is not dm
    assert clone in ctrl.store.elements
    assert clone.ref[0] != dm.ref[0]

    # 4. Style memory carries color & fontsize onto next measurement
    dm.color = "#000000"
    dm.fontsize = 11.0
    ctrl._remember_style(dm)
    ctrl.start_tool("measure_d")
    ctrl.on_left_click(_qt_pt(ax, 2.0, 2.0, canvas))
    ctrl.on_left_click(_qt_pt(ax, 5.0, 5.0, canvas))
    dm2 = ctrl.store.elements[-1]
    assert dm2.color == "#000000"
    assert dm2.fontsize == pytest.approx(11.0)

    # 5. Arrow-key nudge in edit mode shifts element and records Undo
    before_x = dm2.ref[0]
    ctrl.start_tool("edit")
    ctrl._hovered_element = dm2
    assert ctrl.on_nudge_key(10.0, 0.0) is True
    assert dm2.ref[0] > before_x
    assert ctrl.store.undo() is True
    assert dm2.ref[0] == pytest.approx(before_x)

    # 6. Mark extrema (min, max, p2p) on plotted diagonal line
    n_before = len(ctrl.store.elements)
    ctrl.mark_curve_extrema(ax.lines[0], "minmax")
    assert len(ctrl.store.elements) == n_before + 2
    assert isinstance(ctrl.store.elements[-1], PointElement)
    ctrl.mark_curve_extrema(ax.lines[0], "p2p")
    assert len(ctrl.store.elements) == n_before + 3

    # 7. Pivots default off and toggle on; Curves menu removed; Mark Extrema only appears when clicking a curve
    assert dm.show_pivots is False
    assert dm.artists[0].get_alpha() == 0.0
    dm_dlg = ElementEditorDialog(dm, parent=canvas)
    assert dm_dlg._show_pivots_chk.isChecked() is False
    dm_dlg._show_pivots_chk.setChecked(True)
    assert dm.artists[0].get_alpha() == pytest.approx(1.0)
    dm_dlg.reject()
    assert dm.show_pivots is False

    # Mark Extrema is always listed in menu when plot has data curves; picking it enters curve-selection mode
    menu = ctrl.build_context_menu(_qt_pt(ax, 1.0, 9.0, canvas), parent=canvas)
    texts = [a.text() for a in menu.actions() if a.text()]
    assert "Curves" not in texts
    assert "Mark Extrema" in texts
    assert "Axes" in texts
    assert not any("JSON" in t or "Save Markup" in t or "Load Markup" in t for t in texts)

    # Interactive curve-pick flow: hover visibly highlights curve, click marks max on that exact curve
    n_pre = len(ctrl.store.elements)
    ctrl.start_tool("extrema_max")
    before_img = canvas.grab().toImage()
    ctrl.on_mouse_move(_qt_pt(ax, 5.0, 5.0, canvas))
    assert ctrl._hovered_line is ax.lines[0]
    after_img = canvas.grab().toImage()
    assert after_img != before_img
    ctrl.on_left_click(_qt_pt(ax, 5.0, 5.0, canvas))
    assert ctrl.mode is None
    assert len(ctrl.store.elements) == n_pre + 1

    # All-NaN curve must not crash curve picking
    nan = float("nan")
    ax.plot([nan, nan], [nan, nan])
    assert ctrl._pick_data_line(_qt_pt(ax, 5.0, 5.0, canvas)) is ax.lines[0]

    # Undo clears _last_element when the referenced element is removed
    ctrl.store.undo()
    assert ctrl._last_element is None

    # Minor Grid menu check tracks actual minor gridlines (not just ticks)
    ax.minorticks_on()
    ax.grid(False, which="minor")
    ax.grid(True, which="major")
    gmenu = ctrl.build_context_menu(_qt_pt(ax, 1.0, 9.0, canvas), parent=canvas)
    axes_sub = next(a.menu() for a in gmenu.actions() if a.text() == "Axes")
    minor_act = next(a for a in axes_sub.actions() if a.text() == "Minor Grid")
    assert minor_act.isChecked() is False

    viewer.close()
    qapp.processEvents()
