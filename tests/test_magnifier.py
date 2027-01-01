import gc
import os
import sys
import tempfile
import threading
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
from plotcollector.magnifier import (
    ZOOM_LEVELS,
    MagnifierOverlay,
    is_left_ctrl_event,
)
from plotcollector.spatial import (
    ASYNC_INDEX_THRESHOLD,
    LINE_BLOCK_SIZE,
    SCATTER_GRID_THRESHOLD,
    AxesSpatialCache,
    LineIndex,
    ScaleTransform,
    ScatterIndex,
)


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture(autouse=True)
def clean_pyplot():
    plt.close("all")
    yield
    plt.close("all")


def _send_key(widget, key, event_type=QtCore.QEvent.Type.KeyPress, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
    ev = QtGui.QKeyEvent(event_type, key, modifiers)
    QtWidgets.QApplication.sendEvent(widget, ev)


def _image_to_rgba(image: QtGui.QImage) -> np.ndarray:
    img = image.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=img.sizeInBytes()).reshape((h, img.bytesPerLine()))
    return arr[:, : w * 4].reshape((h, w, 4)).copy()


# ---------------------------------------------------------------------------
# spatial.py unit tests
# ---------------------------------------------------------------------------


def test_scale_transform_linear_inverted_log_and_polar():
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(10, 20)
    ax.set_ylim(100, 200)
    fig.canvas.draw()
    st = ScaleTransform.from_axes(ax, 400.0, 1.0)
    assert st is not None
    qx, qy = st.scale_to_qt(np.array([10.0, 20.0]), np.array([100.0, 200.0]))
    assert np.isclose(qx[0], st.ax_x0)
    assert np.isclose(qx[1], st.ax_x1)
    assert np.isclose(qy[0], st.ax_y1)
    assert np.isclose(qy[1], st.ax_y0)

    # Inverted X and Y
    ax.set_xlim(20, 10)
    ax.set_ylim(200, 100)
    fig.canvas.draw()
    st_inv = ScaleTransform.from_axes(ax, 400.0, 1.0)
    assert st_inv is not None
    sxmin, symin, sxmax, symax = st_inv.qt_box_to_scale(
        st_inv.ax_x0, st_inv.ax_y0, st_inv.ax_x1, st_inv.ax_y1
    )
    assert sxmin < sxmax and symin < symax
    assert np.isclose(sxmin, 10.0) and np.isclose(sxmax, 20.0)
    assert np.isclose(symin, 100.0) and np.isclose(symax, 200.0)

    # Log-log
    fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=100)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1, 1000)
    ax2.set_ylim(10, 10000)
    fig2.canvas.draw()
    st_log = ScaleTransform.from_axes(ax2, 400.0, 1.0)
    assert st_log is not None
    data_pts = np.array([[10.0, 100.0], [100.0, 1000.0]])
    scale_pts = ax2.transScale.transform(data_pts)
    disp_pts = ax2.transData.transform(data_pts)
    lqx, lqy = st_log.scale_to_qt(scale_pts[:, 0], scale_pts[:, 1])
    assert np.allclose(lqx, disp_pts[:, 0])
    assert np.allclose(lqy, 400.0 - disp_pts[:, 1])

    # Polar returns None
    fig3, ax3 = plt.subplots(subplot_kw={"projection": "polar"})
    fig3.canvas.draw()
    assert ScaleTransform.from_axes(ax3, 400.0, 1.0) is None


def test_line_index_monotonic_asc_and_desc_boundary_segments():
    x = np.array([0.0, 10.0, 20.0, 30.0])
    y = np.array([0.0, 10.0, 0.0, 10.0])
    idx = LineIndex.build(x, y)
    assert idx.mode == "monotonic_asc"
    # Query strictly inside segment [10, 20] -> must include crossing segment (10,10)->(20,0)
    x0, y0, x1, y1 = idx.query_segments(14.0, 2.0, 16.0, 8.0)
    assert len(x0) == 1
    assert (x0[0], y0[0], x1[0], y1[0]) == (10.0, 10.0, 20.0, 0.0)

    idx_desc = LineIndex.build(x[::-1], y[::-1])
    assert idx_desc.mode == "monotonic_desc"
    x0, y0, x1, y1 = idx_desc.query_segments(14.0, 2.0, 16.0, 8.0)
    assert len(x0) == 1
    assert (x0[0], y0[0], x1[0], y1[0]) == (20.0, 0.0, 10.0, 10.0)


def test_line_index_unsorted_bridge_segment_and_nan_gaps():
    # Put a long bridge segment exactly across vertex LINE_BLOCK_SIZE-1 -> LINE_BLOCK_SIZE
    n = LINE_BLOCK_SIZE + 50
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    # Break monotonicity
    x[1] = 1.0
    x[2] = 0.5
    # Bridge segment from (0, 0) to (100, 100) across block boundary
    b = LINE_BLOCK_SIZE - 1
    x[b] = 0.0
    y[b] = 0.0
    x[b + 1 :] = 100.0
    y[b + 1 :] = 100.0

    idx = LineIndex.build(x, y)
    assert idx.mode == "blocks"
    x0, y0, x1, y1 = idx.query_segments(45.0, 45.0, 55.0, 55.0)
    assert len(x0) == 1
    assert (x0[0], y0[0], x1[0], y1[0]) == (0.0, 0.0, 100.0, 100.0)

    # NaN gap must never produce a connecting segment
    xn = np.array([0.0, 10.0, np.nan, 20.0, 30.0])
    yn = np.array([0.0, 10.0, np.nan, 10.0, 0.0])
    idx_nan = LineIndex.build(xn, yn)
    sx0, _sy0, sx1, _sy1 = idx_nan.query_segments(12.0, 0.0, 18.0, 20.0)
    assert len(sx0) == 0 and len(sx1) == 0


def test_line_index_query_vertices_includes_last_block_boundary_vertex():
    n = LINE_BLOCK_SIZE + 1  # 1025 -> single block covering vertex 1024
    x = np.linspace(0.0, 10.0, n)
    y = np.zeros(n)
    x[1] = 2.0
    x[2] = 1.0  # force unsorted blocks mode
    x[-1] = 50.0
    y[-1] = 50.0
    idx = LineIndex.build(x, y)
    assert idx.mode == "blocks"
    assert len(idx.bxmin) == 1
    vx, vy = idx.query_vertices(49.0, 49.0, 51.0, 51.0)
    assert len(vx) == 1 and vx[0] == 50.0 and vy[0] == 50.0


def test_scatter_index_exact_match_and_edge_cases():
    rng = np.random.default_rng(42)
    x = rng.uniform(-50.0, 50.0, 10_000)
    y = rng.uniform(-50.0, 50.0, 10_000)
    idx = ScatterIndex.build(x, y)
    assert idx.grid_n > 0

    box = (-7.3, 12.1, 4.8, 19.6)
    qx, qy, qi = idx.query_points(*box)
    expected = np.flatnonzero(
        (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])
    )
    assert np.array_equal(np.sort(qi), expected)
    assert np.allclose(qx, x[qi])
    assert np.allclose(qy, y[qi])

    # Out-of-bounds box returns empty
    ex, ey, ei = idx.query_points(100.0, 100.0, 200.0, 200.0)
    assert len(ex) == 0 and len(ey) == 0 and len(ei) == 0

    # Direct (non-grid) path below threshold
    sm_n = min(100, SCATTER_GRID_THRESHOLD)
    idx_small = ScatterIndex.build(x[:sm_n], y[:sm_n])
    assert idx_small.grid_n == 0
    _sx, _sy, si = idx_small.query_points(-20.0, -20.0, 20.0, 20.0)
    exp_sm = np.flatnonzero(
        (x[:sm_n] >= -20.0) & (x[:sm_n] <= 20.0) & (y[:sm_n] >= -20.0) & (y[:sm_n] <= 20.0)
    )
    assert np.array_equal(si, exp_sm)

    # Empty & single point
    empty_idx = ScatterIndex.build(np.array([]), np.array([]))
    assert len(empty_idx.query_points(0, 0, 1, 1)[0]) == 0

    single_idx = ScatterIndex.build(np.array([5.0]), np.array([7.0]))
    assert np.array_equal(single_idx.query_points(4.0, 6.0, 6.0, 8.0)[2], [0])

    # Degenerate vertical line (dx == 0) above grid threshold
    n_vert = SCATTER_GRID_THRESHOLD + 500
    xv = np.full(n_vert, 3.0)
    yv = np.linspace(0.0, 100.0, n_vert)
    idx_vert = ScatterIndex.build(xv, yv)
    assert idx_vert.inv_dx == 0.0
    _vx, _vy, vi = idx_vert.query_points(2.5, 40.0, 3.5, 60.0)
    exp_v = np.flatnonzero((yv >= 40.0) & (yv <= 60.0))
    assert np.array_equal(np.sort(vi), exp_v)

    # Masked arrays
    xm = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False])
    ym = np.ma.array([1.0, 2.0, 3.0], mask=[False, False, False])
    idx_m = ScatterIndex.build(xm, ym)
    _mx, _my, mi = idx_m.query_points(0.0, 0.0, 4.0, 4.0)
    assert np.array_equal(mi, [0, 2])


def test_spatial_cache_reuses_on_pan_zoom_and_builds_async():
    fig, ax = plt.subplots()
    (line,) = ax.plot(np.linspace(0, 10, 500), np.sin(np.linspace(0, 10, 500)))
    fig.canvas.draw()
    cache = AxesSpatialCache()
    idx1, pending1 = cache.get_line_index(ax, line)
    assert idx1 is not None and not pending1

    ax.set_xlim(2, 8)
    ax.set_ylim(-0.5, 0.5)
    fig.canvas.draw()
    cache.on_figure_draw()
    idx2, pending2 = cache.get_line_index(ax, line)
    assert idx2 is idx1 and not pending2
    cache.release()

    # Async build for > ASYNC_INDEX_THRESHOLD
    ready = threading.Event()
    fig2, ax2 = plt.subplots()
    n_big = ASYNC_INDEX_THRESHOLD + 5_000
    sc = ax2.scatter(np.linspace(0, 1, n_big), np.linspace(0, 1, n_big), s=1)
    fig2.canvas.draw()
    cache2 = AxesSpatialCache(on_ready=ready.set)
    idx_init, pending_init = cache2.get_scatter_index(ax2, sc)
    assert idx_init is None and pending_init is True
    assert ready.wait(timeout=5.0)
    idx_done, pending_done = cache2.get_scatter_index(ax2, sc)
    assert idx_done is not None and not pending_done
    assert len(idx_done.xs) == n_big
    cache2.release()


def test_spatial_cache_overwrites_on_data_or_scale_change():
    fig, ax = plt.subplots()
    (line,) = ax.plot([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    fig.canvas.draw()
    cache = AxesSpatialCache()
    idx1, _ = cache.get_line_index(ax, line)
    assert len(cache._cache) == 1

    # Mutating data replaces the entry instead of accumulating old indexes
    line.set_data([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0])
    idx2, _ = cache.get_line_index(ax, line)
    assert idx2 is not idx1 and len(idx2.x) == 4
    assert len(cache._cache) == 1

    # Changing axis scale replaces the entry instead of accumulating old indexes
    ax.set_xscale("log")
    idx3, _ = cache.get_line_index(ax, line)
    assert idx3 is not idx2
    assert len(cache._cache) == 1
    cache.release()


# ---------------------------------------------------------------------------
# Magnifier interaction, rendering, export, and GC tests
# ---------------------------------------------------------------------------


def test_is_left_ctrl_event_rejects_right_ctrl_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    class _FakeKeyEvent:
        def __init__(self, key, scan):
            self._key = key
            self._scan = scan

        def key(self):
            return self._key

        def nativeScanCode(self):
            return self._scan

    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 29)) is True
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 285)) is False
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0)) is True
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_A, 29)) is False


def test_is_left_ctrl_event_rejects_right_ctrl_on_linux_and_macos(monkeypatch):
    class _FakeKeyEvent:
        def __init__(self, key, vk):
            self._key = key
            self._vk = vk

        def key(self):
            return self._key

        def nativeVirtualKey(self):
            return self._vk

    monkeypatch.setattr(sys, "platform", "linux")
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0xFFE3)) is True
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0xFFE4)) is False
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0)) is True

    monkeypatch.setattr(sys, "platform", "darwin")
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0x3B)) is True
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0x3E)) is False
    assert is_left_ctrl_event(_FakeKeyEvent(QtCore.Qt.Key.Key_Control, 0)) is True


def test_magnifier_activation_dismissal_and_wheel_zoom(qapp, monkeypatch):
    fig1 = plt.figure()
    fig1.add_subplot().plot([0, 1], [0, 1])
    fig2 = plt.figure()
    fig2.add_subplot().plot([0, 2], [0, 2])
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()

    canvas = viewer._current_page.canvas
    center_global = canvas.mapToGlobal(canvas.rect().center())
    monkeypatch.setattr(QtGui.QCursor, "pos", staticmethod(lambda: center_global))

    # Even while sidebar tree has focus, Left Ctrl activates over the canvas
    viewer._tree.setFocus()
    qapp.processEvents()
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyPress)
    qapp.processEvents()
    assert canvas.magnifier.active is True
    assert canvas.cursor().shape() == QtCore.Qt.CursorShape.BlankCursor

    # Wheel steps zoom and clamps at ZOOM_LEVELS bounds
    default_zoom = canvas.magnifier.zoom
    wheel_up = QtGui.QWheelEvent(
        QtCore.QPointF(canvas.rect().center()),
        QtCore.QPointF(center_global),
        QtCore.QPoint(0, 0),
        QtCore.QPoint(0, 120),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.ControlModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QtWidgets.QApplication.sendEvent(canvas, wheel_up)
    assert canvas.magnifier.zoom > default_zoom

    for _ in range(20):
        canvas.magnifier.step_zoom(1)
    assert canvas.magnifier.zoom == ZOOM_LEVELS[-1] == 32.0
    for _ in range(20):
        canvas.magnifier.step_zoom(-1)
    assert canvas.magnifier.zoom == ZOOM_LEVELS[0] == 2.0

    # Release deactivates & restores cursor
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyRelease)
    assert canvas.magnifier.active is False
    assert canvas.cursor().shape() != QtCore.Qt.CursorShape.BlankCursor

    # Shortcut key (Ctrl+B) deactivates cleanly
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyPress)
    assert canvas.magnifier.active is True
    _send_key(
        viewer._tree,
        QtCore.Qt.Key.Key_B,
        QtCore.QEvent.Type.KeyPress,
        QtCore.Qt.KeyboardModifier.ControlModifier,
    )
    assert canvas.magnifier.active is False

    # Leave event deactivates
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyPress)
    assert canvas.magnifier.active is True
    QtWidgets.QApplication.sendEvent(canvas, QtCore.QEvent(QtCore.QEvent.Type.Leave))
    assert canvas.magnifier.active is False

    # WindowDeactivate deactivates
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyPress)
    assert canvas.magnifier.active is True
    QtWidgets.QApplication.sendEvent(viewer, QtCore.QEvent(QtCore.QEvent.Type.WindowDeactivate))
    assert canvas.magnifier.active is False

    # Switching plots deactivates
    _send_key(viewer._tree, QtCore.Qt.Key.Key_Control, QtCore.QEvent.Type.KeyPress)
    assert canvas.magnifier.active is True
    viewer._tree.setCurrentItem(viewer._plot_items[1])
    qapp.processEvents()
    assert canvas.magnifier.active is False

    viewer.close()
    qapp.processEvents()


def test_magnifier_separates_subpixel_haystack_points(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    fig.canvas.draw()
    # Compute data delta corresponding to 0.3 logical px apart horizontally.
    p0 = ax.transData.inverted().transform((300.0, 200.0))
    p1 = ax.transData.inverted().transform((300.3, 200.0))
    ax.scatter(
        [p0[0], p1[0]],
        [p0[1], p1[1]],
        c=["#ff0000", "#0000ff"],
        s=12,
    )
    fig.canvas.draw()

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    # Locate midpoint in Qt logical coordinates.
    dpr = canvas.device_pixel_ratio
    mid_disp = ax.transData.transform(((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0))
    cx = float(mid_disp[0]) / dpr
    cy = float(canvas.height()) - float(mid_disp[1]) / dpr

    # Zoom to 32x -> 0.3 px * 32 = 9.6 px separation between red and blue centers!
    canvas.magnifier.activate(QtCore.QPointF(cx, cy))
    canvas.magnifier.step_zoom(20)
    assert canvas.magnifier.zoom == 32.0
    qapp.processEvents()

    rgba = _image_to_rgba(canvas.grab().toImage())
    red_mask = (rgba[:, :, 0] > 200) & (rgba[:, :, 1] < 80) & (rgba[:, :, 2] < 80)
    blue_mask = (rgba[:, :, 2] > 200) & (rgba[:, :, 0] < 80) & (rgba[:, :, 1] < 80)
    assert np.any(red_mask), "Expected distinct red dot inside magnified lens"
    assert np.any(blue_mask), "Expected distinct blue dot inside magnified lens"
    ry, rx = np.nonzero(red_mask)
    by, bx = np.nonzero(blue_mask)
    sep = abs(float(bx.mean()) - float(rx.mean()))
    assert sep >= 5.0, f"Expected separated dots inside lens, got {sep:.2f}px"

    viewer.close()
    qapp.processEvents()


def test_magnifier_hybrid_fallback_axlines_twinx_and_outside_axes(qapp):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    img_data = np.linspace(0, 1, 100).reshape(10, 10)
    ax.imshow(img_data, extent=(0, 10, 0, 10), origin="lower")
    ax.plot([0, 10], [0, 10], color="red")
    ax.axhline(5.0, color="green")
    ax.axvline(5.0, color="blue")
    ax.axline((0, 2), slope=0.5, color="purple")
    ax2 = ax.twinx()
    ax2.plot([0, 10], [100, 0], color="orange")
    fig.canvas.draw()

    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    # Inside axes (hybrid raster + vector + dynamic lines + twinx)
    canvas.magnifier.activate(QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0))
    grabbed_in = canvas.grab().toImage()
    assert not grabbed_in.isNull()

    # Outside axes frame (margin area)
    canvas.magnifier.update_position(QtCore.QPointF(4.0, 4.0))
    grabbed_out = canvas.grab().toImage()
    assert not grabbed_out.isNull()

    viewer.close()
    qapp.processEvents()


def test_save_figure_excludes_magnifier_overlay(qapp, monkeypatch):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.plot([0, 1], [0, 1], color="black")
    viewer = pc._Viewer(pc._take_figures())
    viewer.show()
    qapp.processEvents()
    canvas = viewer._current_page.canvas
    canvas.flush_resize()
    qapp.processEvents()

    with tempfile.TemporaryDirectory() as tmp:
        plain_path = os.path.join(tmp, "plain.png")
        lens_path = os.path.join(tmp, "lens.png")

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (plain_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        canvas.magnifier.activate(QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0))
        qapp.processEvents()
        assert canvas.magnifier.active is True

        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **kw: (lens_path, "PNG (*.png)")),
        )
        viewer._call_mpl("save_figure")

        with open(plain_path, "rb") as f1, open(lens_path, "rb") as f2:
            assert f1.read() == f2.read()

    viewer.close()
    qapp.processEvents()


def test_viewer_close_releases_large_async_figure_and_app_filter(qapp):
    n = ASYNC_INDEX_THRESHOLD + 10_000
    fig, ax = plt.subplots()
    ax.scatter(np.linspace(0, 1, n), np.linspace(0, 1, n), s=1)
    fig_ref = weakref.ref(fig)
    viewer = pc._Viewer(pc._take_figures())
    del fig
    viewer.show()
    qapp.processEvents()
    assert viewer._app_filter_installed is True

    canvas = viewer._current_page.canvas
    canvas.magnifier.activate(QtCore.QPointF(canvas.width() / 2.0, canvas.height() / 2.0))
    canvas.grab()
    viewer.close()
    assert viewer._app_filter_installed is False
    del ax
    del canvas
    del viewer
    qapp.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    time.sleep(0.15)
    gc.collect()
    assert fig_ref() is None


# ---------------------------------------------------------------------------
# 1,000,000-point performance tests
# ---------------------------------------------------------------------------


def test_million_point_query_and_dense_splat_performance(qapp):
    rng = np.random.default_rng(123)
    n = 1_000_000

    # Monotonic line
    lx = np.linspace(0.0, 100.0, n)
    ly = np.sin(lx)
    mono_idx = LineIndex.build(lx, ly)
    t0 = time.perf_counter()
    sx0, _sy0, _sx1, _sy1 = mono_idx.query_segments(50.0, -2.0, 50.5, 2.0)
    t_mono_ms = (time.perf_counter() - t0) * 1000.0
    assert len(sx0) > 0
    assert t_mono_ms < 5.0, f"monotonic query took {t_mono_ms:.2f}ms"

    # Unsorted localized trajectory (spiral)
    t = np.linspace(0.0, 500.0 * np.pi, n)
    tx = t * np.cos(t)
    ty = t * np.sin(t)
    blk_idx = LineIndex.build(tx, ty)
    assert blk_idx.mode == "blocks"
    t0 = time.perf_counter()
    bx0, _by0, _bx1, _by1 = blk_idx.query_segments(100.0, 100.0, 105.0, 105.0)
    t_blk_ms = (time.perf_counter() - t0) * 1000.0
    assert len(bx0) > 0
    assert t_blk_ms < 5.0, f"unsorted block query took {t_blk_ms:.2f}ms"

    # Scatter grid
    ux = rng.uniform(0.0, 100.0, n)
    uy = rng.uniform(0.0, 100.0, n)
    sc_idx = ScatterIndex.build(ux, uy)
    t0 = time.perf_counter()
    _px, _py, _pi = sc_idx.query_points(50.0, 50.0, 50.5, 50.5)
    t_sc_ms = (time.perf_counter() - t0) * 1000.0
    assert t_sc_ms < 5.0, f"scatter grid query took {t_sc_ms:.2f}ms"

    # Dense lens paint with 100,000 points inside the lens (RGBA splat path)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    n_dense = 100_000
    dx = rng.uniform(0.0, 1.0, n_dense)
    dy = rng.uniform(0.0, 1.0, n_dense)
    sc = ax.scatter(dx, dy, s=1, c="navy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    fig.canvas.draw()

    overlay = MagnifierOverlay(None)
    overlay._spatial.get_scatter_index(ax, sc)
    # Wait for async build (> 50k)
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        idx_ready, pending = overlay._spatial.get_scatter_index(ax, sc)
        if idx_ready is not None and not pending:
            break
        time.sleep(0.01)
    assert idx_ready is not None

    overlay.activate(QtCore.QPointF(300.0, 200.0))
    overlay.step_zoom(-20)  # 2x -> huge number of points inside lens
    surface = QtGui.QImage(600, 400, QtGui.QImage.Format.Format_RGBA8888)
    surface.fill(QtCore.Qt.GlobalColor.white)

    # Warm-up paint
    painter = QtGui.QPainter(surface)
    overlay.paint(painter, surface, fig, QtCore.QSize(600, 400), 1.0)
    painter.end()

    # Timed paint
    painter = QtGui.QPainter(surface)
    t0 = time.perf_counter()
    overlay.paint(painter, surface, fig, QtCore.QSize(600, 400), 1.0)
    t_paint_ms = (time.perf_counter() - t0) * 1000.0
    painter.end()
    overlay.release()

    assert t_paint_ms < 30.0, f"dense splat paint took {t_paint_ms:.2f}ms"


def test_million_point_colormapped_scatter_paint_is_fast(qapp):
    rng = np.random.default_rng(7)
    n = 1_000_000
    x = rng.uniform(0.0, 100.0, n)
    y = rng.uniform(0.0, 100.0, n)
    c = rng.uniform(0.0, 1.0, n)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    sc = ax.scatter(x, y, c=c, s=1)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    # Populate axes bbox and (1_000_000, 4) facecolors without slow Agg marker rasterization
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.1)
    sc.update_scalarmappable()
    assert sc.get_facecolors().shape == (n, 4)

    overlay = MagnifierOverlay(None)
    overlay._spatial.get_scatter_index(ax, sc)
    deadline = time.perf_counter() + 10.0
    idx_ready = None
    while time.perf_counter() < deadline:
        idx_ready, pending = overlay._spatial.get_scatter_index(ax, sc)
        if idx_ready is not None and not pending:
            break
        time.sleep(0.01)
    assert idx_ready is not None

    overlay.activate(QtCore.QPointF(300.0, 200.0))
    overlay.step_zoom(20)  # 32x -> small number of points inside lens
    surface = QtGui.QImage(600, 400, QtGui.QImage.Format.Format_RGBA8888)
    surface.fill(QtCore.Qt.GlobalColor.white)

    # Warm-up paint
    painter = QtGui.QPainter(surface)
    overlay.paint(painter, surface, fig, QtCore.QSize(600, 400), 1.0)
    painter.end()

    # Timed paint (average over 10 frames to smooth timer jitter)
    t0 = time.perf_counter()
    for _ in range(10):
        painter = QtGui.QPainter(surface)
        overlay.paint(painter, surface, fig, QtCore.QSize(600, 400), 1.0)
        painter.end()
    avg_ms = (time.perf_counter() - t0) * 100.0
    overlay.release()

    assert avg_ms < 5.0, f"1M colormapped scatter paint averaged {avg_ms:.2f}ms"


def test_markup_annotations_keep_magnifier_in_crisp_vector_mode():
    from plotcollector.elements import CalloutElement, MeasurementElement, TextElement
    from plotcollector.spatial import has_non_vector_artists

    fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.plot([0.0, 10.0], [0.0, 10.0], color="#1f77b4")
    ax.scatter([5.0], [5.0], s=20)
    CalloutElement(ax, (5.0, 5.0), (7.0, 7.0), text="Peak").apply()
    TextElement(ax, (1.0, 8.0), text="Note").apply()
    MeasurementElement(ax, "vertical", (2.0, 2.0), (4.0, 6.0), bar_pos=6.0).apply()
    fig.canvas.draw()

    assert has_non_vector_artists(ax) is False

    # Confirm vector mode renders crisp background (not stretched raster text pixels)
    overlay = MagnifierOverlay(None)
    overlay.activate(QtCore.QPointF(300.0, 200.0))
    overlay.step_zoom(6)
    surface = QtGui.QImage(600, 400, QtGui.QImage.Format.Format_RGBA8888)
    surface.fill(QtGui.QColor("#00FF00"))  # sentinel green in raster backdrop
    painter = QtGui.QPainter(surface)
    overlay.paint(painter, surface, fig, QtCore.QSize(600, 400), 1.0)
    painter.end()
    overlay.release()

    # Center-left inside the lens away from line/dot must be white axes bg, NOT sentinel raster green
    px = surface.pixelColor(280, 200)
    assert (px.red(), px.green(), px.blue()) == (255, 255, 255)


def test_spatial_cache_invalidates_on_symlog_linthresh_change():
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xscale("symlog", linthresh=1.0)
    (line,) = ax.plot([0.0, 10.0, 20.0], [0.0, 1.0, 2.0])
    cache = AxesSpatialCache()
    try:
        idx1, pending1 = cache.get_line_index(ax, line)
        assert not pending1 and idx1 is not None
        ax.set_xscale("symlog", linthresh=10.0)
        idx2, pending2 = cache.get_line_index(ax, line)
        assert not pending2 and idx2 is not None
        assert idx2 is not idx1
        assert idx2.x[1] == pytest.approx(ax.transScale.transform([[10.0, 0.0]])[0, 0])
    finally:
        cache.release()


def test_spatial_cache_async_nonlinear_transforms_on_main_thread(monkeypatch):
    import threading

    main_tid = threading.get_ident()
    transform_tids = []
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.set_xscale("symlog", linthresh=1.0)
    x = np.linspace(1.0, 100.0, ASYNC_INDEX_THRESHOLD + 10)
    y = np.sin(x)
    (line,) = ax.plot(x, y)

    orig_transform = ax.transScale.transform

    def _spy_transform(pts):
        transform_tids.append(threading.get_ident())
        return orig_transform(pts)

    monkeypatch.setattr(ax.transScale, "transform", _spy_transform)
    done = threading.Event()
    cache = AxesSpatialCache(on_ready=done.set)
    try:
        idx, pending = cache.get_line_index(ax, line)
        assert idx is None and pending is True
        assert done.wait(timeout=5.0)
        assert transform_tids
        assert all(tid == main_tid for tid in transform_tids)
    finally:
        cache.release()


def test_magnifier_grid_draws_with_logit_other_axis(qapp):
    from plotcollector.spatial import ScaleTransform

    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    ax.plot([1, 10, 100], [0.2, 0.5, 0.8])
    ax.set_xscale("log")
    ax.set_yscale("logit")
    ax.grid(True)
    fig.canvas.draw()
    plt.close(fig)

    img = QtGui.QImage(500, 400, QtGui.QImage.Format.Format_RGBA8888)
    drawn = []

    class _SpyPainter(QtGui.QPainter):
        def drawLines(self, lines):
            drawn.extend(lines)

    st = ScaleTransform.from_axes(ax, 400.0, 1.0)
    assert st is not None
    overlay = MagnifierOverlay(None)
    painter = _SpyPainter(img)
    overlay._draw_grid(painter, ax, st, 250.0, 200.0, 2.0, 0.0, 0.0, 500.0, 400.0, is_dark=False)
    painter.end()
    assert any(abs(line.x1() - line.x2()) < 1e-6 for line in drawn)
    overlay.release()


def test_magnifier_transparent_axes_fills_figure_background(qapp):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100, facecolor="#112233")
    ax.set_facecolor("none")
    ax.plot([0, 1], [0, 1])
    fig.canvas.draw()
    plt.close(fig)

    img = QtGui.QImage(500, 400, QtGui.QImage.Format.Format_RGBA8888)
    img.fill(QtGui.QColor("#FF00FF"))
    overlay = MagnifierOverlay(None)
    overlay.radius = 40
    overlay.activate(QtCore.QPointF(250.0, 200.0))
    painter = QtGui.QPainter(img)
    overlay.paint(painter, img, fig, QtCore.QSize(500, 400), 1.0)
    painter.end()
    # Inside lens away from line and zoom pill: should be figure background #112233, not magenta #FF00FF
    sample = img.pixelColor(230, 190)
    assert (sample.red(), sample.green(), sample.blue()) == (0x11, 0x22, 0x33)
    overlay.release()
