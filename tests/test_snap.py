import gc
import os
import tempfile
import time
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QT_API"] = "pyside6"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from plotcollector import plotcollector as pc
from plotcollector.snap import cycle_snap_mode, find_snap
from plotcollector.spatial import AxesSpatialCache


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def clean_pyplot():
    plt.close("all")
    yield
    plt.close("all")


def _data_to_qt(ax, x, y, canvas_h, dpr=1.0):
    disp = ax.transData.transform((x, y))
    return float(disp[0]) / dpr, float(canvas_h) - float(disp[1]) / dpr


def _image_to_rgba(image: QtGui.QImage) -> np.ndarray:
    img = image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=img.sizeInBytes()).reshape((h, img.bytesPerLine()))
    return arr[:, : w * 4].reshape((h, w, 4)).copy()


def _send_key(widget, key, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
    ev = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers)
    QtWidgets.QApplication.sendEvent(widget, ev)


# ---------------------------------------------------------------------------
# snap.py unit tests
# ---------------------------------------------------------------------------


def test_cycle_snap_mode():
    assert cycle_snap_mode("ALL") == "LINE"
    assert cycle_snap_mode("LINE") == "SCATTER"
    assert cycle_snap_mode("SCATTER") == "OFF"
    assert cycle_snap_mode("OFF") == "ALL"
    assert cycle_snap_mode("ALL", -1) == "OFF"
    assert cycle_snap_mode("UNKNOWN") == "ALL"


def test_snap_scatter_exact_coords_and_line_vs_vertex():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.scatter([25.123456], [75.654321], s=20)
    ax.plot([50.0, 90.0], [10.0, 10.0])
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    # Scatter snap returns exact float64 coords
    sx, sy = _data_to_qt(ax, 25.123456, 75.654321, 400)
    res = find_snap(fig, sx + 3.0, sy - 2.0, size, 1.0, cache, mode="ALL")
    assert res is not None and res.kind == "scatter"
    assert res.x_data == pytest.approx(25.123456, abs=1e-9)
    assert res.y_data == pytest.approx(75.654321, abs=1e-9)

    # Continuous line projection near middle
    lx, ly = _data_to_qt(ax, 70.0, 10.0, 400)
    res_line = find_snap(fig, lx, ly - 4.0, size, 1.0, cache, mode="ALL")
    assert res_line is not None and res_line.kind == "line"
    assert res_line.x_data == pytest.approx(70.0, abs=1e-6)
    assert res_line.y_data == pytest.approx(10.0, abs=1e-6)

    # Magnetic vertex pull near endpoint (50, 10)
    vx, vy = _data_to_qt(ax, 50.0, 10.0, 400)
    res_vert = find_snap(fig, vx + 3.0, vy - 1.0, size, 1.0, cache, mode="ALL")
    assert res_vert is not None and res_vert.kind == "line_vertex"
    assert res_vert.x_data == pytest.approx(50.0, abs=1e-9)
    assert res_vert.y_data == pytest.approx(10.0, abs=1e-9)
    cache.release()


def test_snap_intersection_always_beats_closer_scatter_and_self_intersection():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10])
    ax.plot([0, 10], [10, 0])
    # Place a scatter point very close to cursor, closer than intersection (5, 5)
    fig.canvas.draw()
    size = QtCore.QSize(600, 400)
    ix, iy = _data_to_qt(ax, 5.0, 5.0, 400)
    near_data = ax.transData.inverted().transform((ix + 5.0, 400.0 - iy))
    ax.scatter([near_data[0]], [near_data[1]], s=20)
    fig.canvas.draw()

    cache = AxesSpatialCache()
    res = find_snap(fig, ix + 5.0, iy, size, 1.0, cache, mode="ALL")
    assert res is not None and res.kind == "intersection"
    assert res.x_data == pytest.approx(5.0, abs=1e-6)
    assert res.y_data == pytest.approx(5.0, abs=1e-6)

    # Self-intersection on a single crossing polyline (bowtie / X)
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=100)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.plot([1, 9, 9, 1], [1, 9, 1, 9])
    fig2.canvas.draw()
    ix2, iy2 = _data_to_qt(ax2, 5.0, 5.0, 400)
    res2 = find_snap(fig2, ix2 + 2.0, iy2 - 2.0, size, 1.0, cache, mode="ALL")
    assert res2 is not None and res2.kind == "intersection"
    assert res2.x_data == pytest.approx(5.0, abs=1e-6)
    assert res2.y_data == pytest.approx(5.0, abs=1e-6)
    cache.release()


def test_snap_dynamic_axlines_and_mode_filtering():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10])
    ax.axhline(4.0)
    ax.axvline(6.0)
    ax.axline((0.0, 2.0), slope=0.5)
    ax.scatter([2.0], [8.0], s=20)
    ax.plot([8.0], [2.0], linestyle="None", marker="o")
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    # Intersection of y=x and axhline y=4 -> (4, 4)
    qx, qy = _data_to_qt(ax, 4.0, 4.0, 400)
    r1 = find_snap(fig, qx + 2.0, qy - 1.0, size, 1.0, cache, mode="ALL")
    assert r1 is not None and r1.kind == "intersection"
    assert r1.x_data == pytest.approx(4.0, abs=1e-5)
    assert r1.y_data == pytest.approx(4.0, abs=1e-5)

    # Intersection of y=x and axline y=0.5x+2 -> (4, 4) and axvline x=6 -> (6, 6)
    qx2, qy2 = _data_to_qt(ax, 6.0, 6.0, 400)
    r2 = find_snap(fig, qx2 + 1.0, qy2 + 1.0, size, 1.0, cache, mode="LINE")
    assert r2 is not None and r2.kind == "intersection"
    assert r2.x_data == pytest.approx(6.0, abs=1e-5)
    assert r2.y_data == pytest.approx(6.0, abs=1e-5)

    # Mode filtering: LINE ignores scatter
    scx, scy = _data_to_qt(ax, 2.0, 8.0, 400)
    assert find_snap(fig, scx, scy, size, 1.0, cache, mode="LINE") is None
    assert find_snap(fig, scx, scy, size, 1.0, cache, mode="SCATTER").kind == "scatter"
    assert find_snap(fig, scx, scy, size, 1.0, cache, mode="OFF") is None

    # Mode filtering: SCATTER ignores lines, still snaps to marker-only Line2D
    assert find_snap(fig, qx, qy, size, 1.0, cache, mode="SCATTER") is None
    mx, my = _data_to_qt(ax, 8.0, 2.0, 400)
    rm = find_snap(fig, mx + 2.0, my, size, 1.0, cache, mode="SCATTER")
    assert rm is not None and rm.kind == "scatter"
    assert rm.x_data == pytest.approx(8.0, abs=1e-6)
    assert rm.y_data == pytest.approx(2.0, abs=1e-6)
    cache.release()


def test_snap_log_scale_and_inverted_axes():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1000, 1)  # inverted X
    ax.set_ylim(10000, 10)  # inverted Y
    ax.scatter([10.0, 100.0], [100.0, 1000.0], s=20)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    qx, qy = _data_to_qt(ax, 100.0, 1000.0, 400)
    res = find_snap(fig, qx + 2.0, qy - 2.0, size, 1.0, cache, mode="SCATTER")
    assert res is not None and res.kind == "scatter"
    assert res.x_data == pytest.approx(100.0, rel=1e-6)
    assert res.y_data == pytest.approx(1000.0, rel=1e-6)
    cache.release()


def test_snap_magnifier_zoom_synergy_isolates_subpixel_points():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    fig.canvas.draw()
    p0 = ax.transData.inverted().transform((300.0, 200.0))
    p1 = ax.transData.inverted().transform((300.5, 200.0))
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=10)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    q0x, q0y = _data_to_qt(ax, p0[0], p0[1], 400)
    q1x, _q1y = _data_to_qt(ax, p1[0], p1[1], 400)

    r_left = find_snap(fig, q0x - 0.1, q0y, size, 1.0, cache, mode="SCATTER", zoom=16.0)
    r_right = find_snap(fig, q1x + 0.1, q0y, size, 1.0, cache, mode="SCATTER", zoom=16.0)
    assert r_left is not None and r_right is not None
    assert r_left.x_data == pytest.approx(p0[0], abs=1e-9)
    assert r_right.x_data == pytest.approx(p1[0], abs=1e-9)

    # Farther than scaled capture radius (12 / 16 = 0.75 px) snaps to nothing
    r_miss = find_snap(fig, q0x - 1.5, q0y, size, 1.0, cache, mode="SCATTER", zoom=16.0)
    assert r_miss is None
    cache.release()


def test_snap_million_point_latency():
    rng = np.random.default_rng(99)
    n = 1_000_000
    lx = np.linspace(0.0, 100.0, n)
    ly = np.sin(lx)
    sx = rng.uniform(0.0, 100.0, n)
    sy = rng.uniform(0.0, 100.0, n)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot(lx, ly)
    sc = ax.scatter(sx, sy, s=1)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-2.0, 2.0)
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)

    cache = AxesSpatialCache()
    cache.get_line_index(ax, ax.get_lines()[0])
    cache.get_scatter_index(ax, sc)
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        l_idx, lp = cache.get_line_index(ax, ax.get_lines()[0])
        s_idx, sp = cache.get_scatter_index(ax, sc)
        if l_idx is not None and s_idx is not None and not lp and not sp:
            break
        time.sleep(0.01)

    size = QtCore.QSize(600, 400)
    # Warm-up
    find_snap(fig, 300.0, 200.0, size, 1.0, cache, mode="ALL")
    t0 = time.perf_counter()
    for _ in range(10):
        find_snap(fig, 300.0, 200.0, size, 1.0, cache, mode="ALL")
    avg_ms = (time.perf_counter() - t0) * 100.0
    cache.release()
    assert avg_ms < 5.0, f"1M find_snap averaged {avg_ms:.2f}ms"


# ---------------------------------------------------------------------------
# Overlay, HUD contrast, keyboard, export & GC tests
# ---------------------------------------------------------------------------


def test_snap_tool_mutual_exclusivity_tab_cycle_esc_and_coord_label(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10])
    ax.plot([0, 10], [10, 0])
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    # Enable Pan first, then Snap Inspect -> Pan must turn off
    viewer._btn_pan.click()
    qapp.processEvents()
    assert viewer._btn_pan.isChecked() is True
    viewer._btn_snap.click()
    qapp.processEvents()
    assert viewer._btn_snap.isChecked() is True
    assert viewer._btn_pan.isChecked() is False
    assert canvas.tool_overlay.active is True

    # Move onto intersection (5, 5) -> coord label shows [INT]
    ix, iy = _data_to_qt(ax, 5.0, 5.0, canvas.height(), canvas.device_pixel_ratio)
    canvas.tool_overlay.update_cursor(QtCore.QPointF(ix + 1.0, iy))
    viewer._update_coord_label_from_snap(canvas.tool_overlay.snap_result)
    assert "[INT]" in viewer._coord_lbl.text()

    # Tab cycles forward without stealing canvas focus
    canvas.setFocus()
    qapp.processEvents()
    for expected in ("LINE", "SCATTER", "OFF", "ALL"):
        _send_key(canvas, QtCore.Qt.Key.Key_Tab)
        assert canvas.tool_overlay.snap_mode == expected
        assert viewer._snap_mode == expected
        assert canvas.hasFocus() is True

    # Shift+Tab reverses
    _send_key(
        canvas,
        QtCore.Qt.Key.Key_Tab,
        QtCore.Qt.KeyboardModifier.ShiftModifier,
    )
    assert canvas.tool_overlay.snap_mode == "OFF"

    # Clicking Zoom turns off Snap Inspect
    viewer._btn_zoom.click()
    qapp.processEvents()
    assert canvas.tool_overlay.active is False
    assert viewer._btn_snap.isChecked() is False

    # Re-enable and Esc cancels mid-way
    viewer._btn_snap.click()
    qapp.processEvents()
    assert canvas.tool_overlay.active is True
    _send_key(canvas, QtCore.Qt.Key.Key_Escape)
    qapp.processEvents()
    assert canvas.tool_overlay.active is False
    assert viewer._btn_snap.isChecked() is False

    viewer.close()
    qapp.processEvents()


def test_hud_contrast_adapts_to_plot_background_not_viewer_theme(qapp):
    # Light plot while viewer theme is DARK -> inky black HUD card
    fig_light, ax_light = plt.subplots(figsize=(6, 4), dpi=100, facecolor="#FFFFFF")
    ax_light.set_facecolor("#FFFFFF")
    ax_light.plot([0, 1], [0, 1])

    # Dark plot while viewer theme is LIGHT -> crisp white HUD card
    fig_dark, ax_dark = plt.subplots(figsize=(6, 4), dpi=100, facecolor="#0B1120")
    ax_dark.set_facecolor("#0B1120")
    ax_dark.plot([0, 1], [0, 1], color="#38BDF8")

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()

    # Figure 0 (light plot) with DARK viewer theme
    viewer._apply_theme("dark")
    canvas0 = viewer._current_page.canvas
    canvas0.flush_resize()
    canvas0.tool_overlay.activate()
    qapp.processEvents()
    img0 = _image_to_rgba(canvas0.grab().toImage())
    r0 = canvas0.tool_overlay.hud_rect
    # Sample top-left corner inside HUD card (background fill, away from text)
    mean_light_hud = img0[int(r0.top()) + 4, int(r0.left()) + 4, :3].mean()
    assert mean_light_hud < 45, f"Expected dark HUD on light plot, got luminance {mean_light_hud:.1f}"

    # Figure 1 (dark plot) with LIGHT viewer theme
    viewer._apply_theme("light")
    viewer._tree.setCurrentItem(viewer._plot_items[1])
    qapp.processEvents()
    canvas1 = viewer._current_page.canvas
    canvas1.flush_resize()
    canvas1.tool_overlay.activate()
    qapp.processEvents()
    img1 = _image_to_rgba(canvas1.grab().toImage())
    r1 = canvas1.tool_overlay.hud_rect
    mean_dark_hud = img1[int(r1.top()) + 4, int(r1.left()) + 4, :3].mean()
    assert mean_dark_hud > 210, f"Expected light HUD on dark plot, got luminance {mean_dark_hud:.1f}"

    viewer.close()
    qapp.processEvents()


def test_magnifier_renders_snap_glyph_and_save_excludes_overlay(qapp, monkeypatch):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10], color="black")
    ax.plot([0, 10], [10, 0], color="black")

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    # Export plain image first
    with tempfile.TemporaryDirectory() as tmp:
        plain_path = os.path.join(tmp, "plain.png")
        snap_path = os.path.join(tmp, "snap.png")
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (plain_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        # Activate Snap Inspect + Magnifier at intersection (5, 5)
        ix, iy = _data_to_qt(ax, 5.0, 5.0, canvas.height(), canvas.device_pixel_ratio)
        canvas.tool_overlay.activate()
        canvas.tool_overlay.update_cursor(QtCore.QPointF(ix + 1.0, iy))
        canvas.magnifier.activate(QtCore.QPointF(ix + 1.0, iy))
        qapp.processEvents()

        # Verify amber intersection glyph is painted inside the circular lens
        rgba = _image_to_rgba(canvas.grab().toImage())
        # Amber #D97706 -> high R, medium G, very low B
        amber = (rgba[:, :, 0] > 180) & (rgba[:, :, 1] > 90) & (rgba[:, :, 1] < 175) & (rgba[:, :, 2] < 60)
        assert np.any(amber), "Expected amber intersection glyph rendered inside lens"

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (snap_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        with open(plain_path, "rb") as f1, open(snap_path, "rb") as f2:
            assert f1.read() == f2.read()

    viewer.close()
    qapp.processEvents()


def test_viewer_close_after_snap_and_magnifier_leaves_no_figure_leaks(qapp):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    ax.scatter([0.5], [0.5])
    fig_ref = weakref.ref(fig)
    viewer = pc._Viewer(pc._take_figures())
    del ax, fig
    viewer.show()
    qapp.processEvents()

    canvas = viewer._current_page.canvas
    canvas.tool_overlay.activate()
    canvas.tool_overlay.update_cursor(QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0))
    canvas.magnifier.activate(QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0))
    canvas.grab()
    viewer.close()
    del canvas, viewer
    qapp.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    assert fig_ref() is None


def test_snap_dense_curves_do_not_starve_later_axhline_intersection():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    xs = np.linspace(4.8, 5.2, 100)
    # 5 dense horizontal curves right near y=5 (each has ~99 segments inside capture box)
    for k in range(5):
        y_off = 5.0 + (k - 2) * 0.02
        ax.plot(xs, np.full_like(xs, y_off))
    # Vertical axvline added LAST must not be starved out of intersection checks
    vl = ax.axvline(5.0)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)
    ix, iy = _data_to_qt(ax, 5.0, 5.0, 400)
    res = find_snap(fig, ix, iy, size, 1.0, cache, mode="ALL")
    assert res is not None and res.kind == "intersection"
    assert vl in (res.artist, res.second_artist)
    cache.release()


def test_snap_single_point_line_with_marker():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([3.0], [4.0], "-o")
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)
    px, py = _data_to_qt(ax, 3.0, 4.0, 400)

    for mode, expected_kind in (("ALL", "scatter"), ("SCATTER", "scatter"), ("LINE", "line_vertex")):
        res = find_snap(fig, px + 1.0, py - 1.0, size, 1.0, cache, mode=mode)
        assert res is not None and res.kind == expected_kind
        assert res.x_data == pytest.approx(3.0, abs=1e-9)
        assert res.y_data == pytest.approx(4.0, abs=1e-9)
    cache.release()


def test_snap_wakes_up_after_async_index_without_magnifier(qapp):
    from plotcollector.spatial import ASYNC_INDEX_THRESHOLD

    n = ASYNC_INDEX_THRESHOLD + 5_000
    xs = np.linspace(0.0, 10.0, n)
    ys = np.full(n, 5.0)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.scatter(xs, ys, s=1)

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    assert canvas.magnifier.active is False
    px, py = _data_to_qt(ax, 5.0, 5.0, canvas.height(), canvas.device_pixel_ratio)
    canvas.tool_overlay.activate()
    canvas.tool_overlay.update_cursor(QtCore.QPointF(px, py))

    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if canvas.tool_overlay.snap_result is not None:
            break
        time.sleep(0.01)

    assert canvas.magnifier.active is False
    assert canvas.tool_overlay.snap_result is not None
    assert canvas.tool_overlay.snap_result.kind == "scatter"
    assert "[SCATTER]" in viewer._coord_lbl.text()

    viewer.close()
    qapp.processEvents()


def test_magnifier_zoom_refreshes_snap_and_coord_label_without_mouse_move(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    fig.canvas.draw()
    p0 = ax.transData.inverted().transform((300.0, 200.0))
    p1 = ax.transData.inverted().transform((302.0, 200.0))
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=10)

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    q0x, q0y = _data_to_qt(ax, p0[0], p0[1], canvas.height(), canvas.device_pixel_ratio)
    # Cursor is 0.4 px to the left of p0: closer to p0, well inside 12px at 1x,
    # and still inside 12/32 = 0.375? Use 0.25 px so it's inside at 32x, and put a closer
    # test with p0 at q0x + 1.5 -> snapped at 1x, dropped at 32x!
    canvas.tool_overlay.activate()
    canvas.tool_overlay.update_cursor(QtCore.QPointF(q0x - 2.0, q0y))
    assert canvas.tool_overlay.snap_result is not None
    assert "[SCATTER]" in viewer._coord_lbl.text()

    # Hold Left Ctrl and zoom to 32x without moving mouse -> snap radius shrinks to 0.375 px
    canvas.magnifier.activate(QtCore.QPointF(q0x - 2.0, q0y))
    canvas.magnifier.step_zoom(20)
    qapp.processEvents()
    assert canvas.tool_overlay.snap_result is None

    # Release Left Ctrl -> snap radius returns to 12 px and immediately re-locks + updates coord label
    viewer._coord_lbl.setText("(x, y) = — , —")
    canvas.magnifier.deactivate()
    qapp.processEvents()
    assert canvas.tool_overlay.snap_result is not None
    assert "[SCATTER]" in viewer._coord_lbl.text()

    viewer.close()
    qapp.processEvents()


def test_snap_intersection_at_high_zoom_and_construction_lines():
    from plotcollector.elements import AxLineElement, HLineElement, VLineElement

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.plot([0.0, 10.0], [0.0, 10.0])
    hl = HLineElement(ax, 5.0)
    vl = VLineElement(ax, 5.0)
    al = AxLineElement(ax, (0.0, 2.0), (10.0, 8.0))
    hl.apply()
    vl.apply()
    al.apply()
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    # HLine x VLine intersection at (5, 5) must stay locked at 6x, 16x, and 32x with 1.0 px offset
    ix, iy = _data_to_qt(ax, 5.0, 5.0, 400)
    for zoom in (6.0, 16.0, 32.0):
        res = find_snap(fig, ix + 1.0, iy, size, 1.0, cache, mode="ALL", zoom=zoom)
        assert res is not None and res.kind == "intersection", f"Missed intersection at zoom={zoom}"
        assert res.x_data == pytest.approx(5.0, abs=1e-5)
        assert res.y_data == pytest.approx(5.0, abs=1e-5)

    # AxLine x diagonal curve y=x -> 0.6x + 2 = x -> (5, 5)
    res_ax = find_snap(fig, ix - 1.0, iy + 0.5, size, 1.0, cache, mode="LINE", zoom=16.0)
    assert res_ax is not None and res_ax.kind == "intersection"
    assert res_ax.x_data == pytest.approx(5.0, abs=1e-5)
    assert res_ax.y_data == pytest.approx(5.0, abs=1e-5)
    cache.release()


def test_snap_dense_20k_crossing_curves():
    n = 20_000
    xs = np.linspace(0.0, 10.0, n)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.plot(xs, xs)
    ax.plot(xs, 10.0 - xs)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    ix, iy = _data_to_qt(ax, 5.0, 5.0, 400)
    res = find_snap(fig, ix + 4.0, iy, size, 1.0, cache, mode="ALL", zoom=1.0)
    assert res is not None and res.kind == "intersection"
    assert res.x_data == pytest.approx(5.0, abs=1e-3)
    assert res.y_data == pytest.approx(5.0, abs=1e-3)
    cache.release()


def test_magnifier_16x_renders_orange_intersection_glyph_at_offset(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([0, 10], [0, 10], color="black")
    ax.plot([0, 10], [10, 0], color="black")

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    ix, iy = _data_to_qt(ax, 5.0, 5.0, canvas.height(), canvas.device_pixel_ratio)
    pos = QtCore.QPointF(ix + 1.5, iy)
    canvas.tool_overlay.activate()
    canvas.magnifier.activate(pos)
    canvas.magnifier.step_zoom(3)
    assert canvas.magnifier.zoom == 16.0
    canvas.tool_overlay.update_cursor(pos)
    qapp.processEvents()

    assert canvas.tool_overlay.snap_result is not None
    assert canvas.tool_overlay.snap_result.kind == "intersection"
    rgba = _image_to_rgba(canvas.grab().toImage())
    # Vivid orange #FF6B00 inside lens
    orange = (rgba[:, :, 0] > 210) & (rgba[:, :, 1] > 70) & (rgba[:, :, 1] < 150) & (rgba[:, :, 2] < 45)
    assert np.any(orange), "Expected high-contrast orange intersection glyph inside 16x lens"

    viewer.close()
    qapp.processEvents()


def test_snap_50k_lissajous_self_intersection_is_fast():
    t = np.linspace(0.0, 100.0 * np.pi, 50_000)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot(np.sin(3.0 * t), np.sin(4.0 * t))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    cache.get_line_index(ax, ax.get_lines()[0])
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        idx, pending = cache.get_line_index(ax, ax.get_lines()[0])
        if idx is not None and not pending:
            break
        time.sleep(0.01)

    size = QtCore.QSize(600, 400)
    # Warm-up
    res = find_snap(fig, 300.0, 200.0, size, 1.0, cache, mode="ALL")
    t0 = time.perf_counter()
    for _ in range(10):
        res = find_snap(fig, 300.0, 200.0, size, 1.0, cache, mode="ALL")
    avg_ms = (time.perf_counter() - t0) * 100.0
    cache.release()
    assert res is not None and res.kind == "intersection"
    assert avg_ms < 5.0, f"50k Lissajous find_snap averaged {avg_ms:.2f}ms"


def test_snap_five_tier_hierarchy_sparse_vertex_and_hysteresis():
    from plotcollector.elements import PointElement, PolylineElement

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.plot([0.0, 10.0], [0.0, 10.0])
    ax.plot([0.0, 10.0], [10.0, 0.0])
    fig.canvas.draw()
    size = QtCore.QSize(600, 400)
    ix, iy = _data_to_qt(ax, 5.0, 5.0, 400)

    # Scatter dot sitting directly at cursor (20 px from intersection (5, 5))
    dot_d = ax.transData.inverted().transform((ix + 20.0, 400.0 - iy))
    ax.scatter([dot_d[0]], [dot_d[1]], s=20)
    fig.canvas.draw()
    cache = AxesSpatialCache()

    # T1 intersection pulls from 20 px at 1x even over a 0 px scatter dot
    r_int = find_snap(fig, ix + 20.0, iy, size, 1.0, cache, mode="ALL", zoom=1.0)
    assert r_int is not None and r_int.kind == "intersection"

    # T1 hysteresis holds lock at 26 px (<= 24 * 1.2 = 28.8 px), drops past 30 px
    r_hold = find_snap(fig, ix + 26.0, iy, size, 1.0, cache, mode="ALL", zoom=1.0, prev_snap=r_int)
    assert r_hold is not None and r_hold.kind == "intersection"
    r_drop = find_snap(fig, ix + 30.0, iy, size, 1.0, cache, mode="ALL", zoom=1.0, prev_snap=r_int)
    assert r_drop is None or r_drop.kind != "intersection"

    # T1 pulls from 2.5 px at 16x zoom (40 lens-px <= 42 lens-px)
    r_int_z = find_snap(fig, ix + 2.5, iy, size, 1.0, cache, mode="ALL", zoom=16.0)
    assert r_int_z is not None and r_int_z.kind == "intersection"

    # T2 construction PointElement beats a closer background scatter dot
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=100)
    ax2.set_xlim(0.0, 10.0)
    ax2.set_ylim(0.0, 10.0)
    mp = PointElement(ax2, 5.0, 5.0)
    mp.apply()
    pl = PolylineElement(ax2, [(1.0, 8.0), (5.0, 8.0), (8.0, 6.0)], marker="None")
    pl.apply()
    fig2.canvas.draw()
    mpx, mpy = _data_to_qt(ax2, 5.0, 5.0, 400)
    near_sc = ax2.transData.inverted().transform((mpx + 8.0, 400.0 - mpy))
    ax2.scatter([near_sc[0]], [near_sc[1]], s=20)
    fig2.canvas.draw()
    r_t2 = find_snap(fig2, mpx + 8.0, mpy, size, 1.0, cache, mode="ALL")
    assert r_t2 is not None and r_t2.is_markup is True and r_t2.kind == "scatter"
    r_t2_sc = find_snap(fig2, mpx + 8.0, mpy, size, 1.0, cache, mode="SCATTER")
    assert r_t2_sc is not None and r_t2_sc.is_markup is True and r_t2_sc.kind == "scatter"

    # T2 PolylineElement vertex wins in LINE and ALL modes
    pvx, pvy = _data_to_qt(ax2, 5.0, 8.0, 400)
    r_pv = find_snap(fig2, pvx + 6.0, pvy, size, 1.0, cache, mode="LINE")
    assert r_pv is not None and r_pv.is_markup is True and r_pv.kind == "line_vertex"

    # T3 sparse gating: dense 4,000-pt sin(x) snaps as "line" (not fake "line_vertex") at 1x
    fig3, ax3 = plt.subplots(figsize=(6, 4), dpi=100)
    ax3.set_xlim(0.0, 10.0)
    ax3.set_ylim(-2.0, 2.0)
    xs = np.linspace(0.0, 10.0, 4000)
    ax3.plot(xs, np.sin(xs))
    fig3.canvas.draw()
    mid_x, mid_y = _data_to_qt(ax3, 5.0, float(np.sin(5.0)), 400)
    r_dense = find_snap(fig3, mid_x, mid_y + 1.0, size, 1.0, cache, mode="ALL", zoom=1.0)
    assert r_dense is not None and r_dense.kind == "line"

    # T4 vs T5 core + bias: scatter at 3 px beats line at 0.5 px; scatter at 8 px loses to line at 1 px
    fig4, ax4 = plt.subplots(figsize=(6, 4), dpi=100)
    ax4.set_xlim(0.0, 10.0)
    ax4.set_ylim(0.0, 10.0)
    ax4.plot([0.0, 10.0], [5.0, 5.0])
    fig4.canvas.draw()
    lx, ly = _data_to_qt(ax4, 5.0, 5.0, 400)
    d3 = ax4.transData.inverted().transform((lx, 400.0 - (ly + 3.0)))
    d8 = ax4.transData.inverted().transform((lx + 60.0, 400.0 - (ly - 8.0)))
    ax4.scatter([d3[0], d8[0]], [d3[1], d8[1]], s=20)
    fig4.canvas.draw()
    r_core = find_snap(fig4, lx, ly + 0.5, size, 1.0, cache, mode="ALL")
    assert r_core is not None and r_core.kind == "scatter"
    r_outer = find_snap(fig4, lx + 60.0, ly - 1.0, size, 1.0, cache, mode="ALL")
    assert r_outer is not None and r_outer.kind == "line"
    cache.release()


def test_snap_retraced_lissajous_ignores_grazing_self_crossings():
    t = np.linspace(0.0, 20.0 * np.pi, 20_000)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.plot(np.sin(3.0 * t), np.sin(4.0 * t))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)

    # Wait for sync/async index
    idx, pending = cache.get_line_index(ax, ax.get_lines()[0])
    deadline = time.perf_counter() + 5.0
    while (idx is None or pending) and time.perf_counter() < deadline:
        time.sleep(0.01)
        idx, pending = cache.get_line_index(ax, ax.get_lines()[0])

    # Clean outer strand far from any real crossing: t=0.05 -> (sin(0.15), sin(0.20))
    px, py = _data_to_qt(ax, float(np.sin(0.15)), float(np.sin(0.20)), 400)
    r_strand = find_snap(fig, px, py, size, 1.0, cache, mode="ALL", zoom=1.0)
    assert r_strand is not None and r_strand.kind == "line"

    # Real crossing near origin (0, 0) still snaps as intersection
    ix, iy = _data_to_qt(ax, 0.0, 0.0, 400)
    r_cross = find_snap(fig, ix + 2.0, iy, size, 1.0, cache, mode="ALL", zoom=1.0)
    assert r_cross is not None and r_cross.kind == "intersection"
    cache.release()


def test_line_mode_vertex_snap_uses_vertex_radius():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.plot([50.0], [50.0], "o-")
    fig.canvas.draw()
    cache = AxesSpatialCache()
    size = QtCore.QSize(600, 400)
    px, py = _data_to_qt(ax, 50.0, 50.0, 400)
    res = find_snap(fig, px + 10.5, py, size, 1.0, cache, mode="LINE", zoom=1.0)
    assert res is not None and res.kind == "line_vertex"
    cache.release()
