from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import threading
import weakref

import numpy as np
from matplotlib.backends.qt_compat import QtCore
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba

ASYNC_INDEX_THRESHOLD = 50_000
SCATTER_GRID_THRESHOLD = 2_048
LINE_BLOCK_SIZE = 1_024
NO_LINE_STYLES = ("None", "none", "", " ")
NO_MARKERS = (None, "", "None", "none", " ")

_PEN_STYLE_MAP = {
    "--": QtCore.Qt.PenStyle.DashLine,
    ":": QtCore.Qt.PenStyle.DotLine,
    "-.": QtCore.Qt.PenStyle.DashDotLine,
    "dashed": QtCore.Qt.PenStyle.DashLine,
    "dotted": QtCore.Qt.PenStyle.DotLine,
    "dashdot": QtCore.Qt.PenStyle.DashDotLine,
}


def qt_pen_style(linestyle) -> QtCore.Qt.PenStyle:
    if isinstance(linestyle, str):
        return _PEN_STYLE_MAP.get(linestyle, QtCore.Qt.PenStyle.SolidLine)
    return QtCore.Qt.PenStyle.SolidLine


def axis_scale_transform(ax, is_x: bool, values, inverse: bool = False):
    scale_name = ax.get_xscale() if is_x else ax.get_yscale()
    arr = np.asarray(values, dtype=np.float64)
    if scale_name == "linear":
        return arr
    axis = ax.xaxis if is_x else ax.yaxis
    tr = axis._scale.get_transform()
    if inverse:
        tr = tr.inverted()
    return np.asarray(tr.transform(arr), dtype=np.float64)


def scale_to_data(ax, sx: float, sy: float) -> tuple[float, float]:
    if ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
        return float(sx), float(sy)
    pt = ax.transScale.inverted().transform([[sx, sy]])[0]
    return float(pt[0]), float(pt[1])


def dynamic_line_qt_points(
    line, canvas_height: float, dpr: float
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        if line.get_drawstyle() not in ("default", None):
            disp = line.get_transform().transform(
                np.asarray(line.get_path().vertices, dtype=np.float64)
            )
        else:
            xy = np.asarray(line.get_xydata(), dtype=np.float64)
            if xy.ndim != 2 or xy.shape[0] < 2:
                return None
            disp = line.get_transform().transform(xy)
    except Exception:
        return None
    if disp.ndim != 2 or disp.shape[0] < 2:
        return None
    return disp[:, 0] / dpr, canvas_height - disp[:, 1] / dpr


_SCALE_PROBE = np.array([[0.25, 0.25], [2.0, 2.0], [10.0, 10.0]], dtype=np.float64)


def _scale_key(ax, xscale: str, yscale: str):
    if xscale == "linear" and yscale == "linear":
        return (xscale, yscale)
    try:
        mapped = np.asarray(ax.transScale.transform(_SCALE_PROBE), dtype=np.float64)
        probe = tuple(float(v) if math.isfinite(v) else None for v in mapped.ravel())
    except Exception:
        probe = ()
    return (xscale, yscale, probe)

_EMPTY_F64 = np.empty(0, dtype=np.float64)
_EMPTY_I64 = np.empty(0, dtype=np.int64)


def color_luminance(rgba) -> float:
    def _lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(rgba[0]) + 0.7152 * _lin(rgba[1]) + 0.0722 * _lin(rgba[2])


def plot_is_dark(figure, axes_list=()) -> bool:
    for ax in reversed(axes_list):
        fc = ax.get_facecolor()
        if fc[3] > 0.1:
            return color_luminance(fc) < 0.45
    if figure is not None:
        for ax in figure.axes:
            if ax.get_visible():
                fc = ax.get_facecolor()
                if fc[3] > 0.1:
                    return color_luminance(fc) < 0.45
        return color_luminance(figure.get_facecolor()) < 0.45
    return False


def _to_f64_1d(arr):
    if np.ma.isMaskedArray(arr):
        arr = np.ma.filled(arr, np.nan)
    return np.asarray(arr, dtype=np.float64).ravel()


def _sample_1d(arr, idx: int) -> float:
    if np.ma.isMaskedArray(arr):
        mask = arr.mask
        if mask is True or (mask is not np.ma.nomask and np.ndim(mask) > 0 and mask[idx]):
            return 0.0
        val = float(arr.data[idx])
    else:
        val = float(arr[idx])
    return 0.0 if not math.isfinite(val) else val


def _sample_2d(arr, row: int, col: int) -> float:
    if np.ma.isMaskedArray(arr):
        mask = arr.mask
        if mask is True or (mask is not np.ma.nomask and np.ndim(mask) > 0 and mask[row, col]):
            return 0.0
        val = float(arr.data[row, col])
    else:
        val = float(arr[row, col])
    return 0.0 if not math.isfinite(val) else val


# shortcut: samples 3 indices (0, mid, last) for O(1) checks; replace artist if interior points change.
def _xy_fingerprint(x, y, n: int):
    if n == 0:
        return (0,)
    mid = n // 2
    last = n - 1
    return (
        n,
        _sample_1d(x, 0),
        _sample_1d(y, 0),
        _sample_1d(x, mid),
        _sample_1d(y, mid),
        _sample_1d(x, last),
        _sample_1d(y, last),
    )


def _offsets_fingerprint(offsets, n: int):
    if n == 0:
        return (0,)
    mid = n // 2
    last = n - 1
    return (
        n,
        _sample_2d(offsets, 0, 0),
        _sample_2d(offsets, 0, 1),
        _sample_2d(offsets, mid, 0),
        _sample_2d(offsets, mid, 1),
        _sample_2d(offsets, last, 0),
        _sample_2d(offsets, last, 1),
    )


@dataclass(frozen=True)
class ScaleTransform:
    ax_x0: float
    ax_y0: float
    ax_x1: float
    ax_y1: float
    sx: float
    bx: float
    sy: float
    by: float

    @classmethod
    def from_axes(cls, ax, canvas_height: float, dpr: float):
        if getattr(ax, "name", "rectilinear") != "rectilinear" or dpr <= 0:
            return None
        try:
            matrix = (ax.transLimits + ax.transAxes).get_matrix()
        except Exception:
            return None
        if not np.all(np.isfinite(matrix)):
            return None
        if abs(matrix[0, 1]) >= 1e-12 or abs(matrix[1, 0]) >= 1e-12:
            return None
        if abs(matrix[0, 0]) <= 1e-15 or abs(matrix[1, 1]) <= 1e-15:
            return None
        sx = float(matrix[0, 0]) / dpr
        bx = float(matrix[0, 2]) / dpr
        sy = -float(matrix[1, 1]) / dpr
        by = float(canvas_height) - float(matrix[1, 2]) / dpr
        bbox = ax.bbox
        ax_x0 = float(bbox.x0) / dpr
        ax_x1 = float(bbox.x1) / dpr
        ax_y0 = float(canvas_height) - float(bbox.y1) / dpr
        ax_y1 = float(canvas_height) - float(bbox.y0) / dpr
        if ax_x0 > ax_x1:
            ax_x0, ax_x1 = ax_x1, ax_x0
        if ax_y0 > ax_y1:
            ax_y0, ax_y1 = ax_y1, ax_y0
        return cls(
            ax_x0=ax_x0,
            ax_y0=ax_y0,
            ax_x1=ax_x1,
            ax_y1=ax_y1,
            sx=sx,
            bx=bx,
            sy=sy,
            by=by,
        )

    def scale_to_qt(self, x: np.ndarray, y: np.ndarray):
        return self.sx * x + self.bx, self.sy * y + self.by

    def qt_box_to_scale(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> tuple[float, float, float, float]:
        sx0 = (x0 - self.bx) / self.sx
        sx1 = (x1 - self.bx) / self.sx
        sy0 = (y0 - self.by) / self.sy
        sy1 = (y1 - self.by) / self.sy
        if sx0 > sx1:
            sx0, sx1 = sx1, sx0
        if sy0 > sy1:
            sy0, sy1 = sy1, sy0
        return sx0, sy0, sx1, sy1


class LineIndex:
    def __init__(
        self,
        mode: str,
        x: np.ndarray,
        y: np.ndarray,
        valid_seg: np.ndarray,
        bxmin=None,
        bxmax=None,
        bymin=None,
        bymax=None,
    ):
        self.mode = mode
        self.x = x
        self.y = y
        self.valid_seg = valid_seg
        self.all_valid = bool(np.all(valid_seg))
        self.bxmin = bxmin
        self.bxmax = bxmax
        self.bymin = bymin
        self.bymax = bymax

    @classmethod
    def build(cls, x: np.ndarray, y: np.ndarray) -> "LineIndex":
        x = _to_f64_1d(x)
        y = _to_f64_1d(y)
        n = min(len(x), len(y))
        if n == 0:
            return cls("empty", _EMPTY_F64, _EMPTY_F64, np.empty(0, dtype=bool))
        x = x[:n]
        y = y[:n]
        finite = np.isfinite(x) & np.isfinite(y)
        if n == 1:
            return cls("monotonic_asc", x, y, np.empty(0, dtype=bool))

        valid_seg = finite[:-1] & finite[1:]
        if np.all(np.isfinite(x)):
            dx = np.diff(x)
            if np.all(dx >= 0):
                return cls("monotonic_asc", x, y, valid_seg)
            if np.all(dx <= 0):
                return cls("monotonic_desc", x, y, valid_seg)

        # Build AABBs over vertex chunks [b*B .. min(n, (b+1)*B + 1)) so every
        # bridge segment (b*B + B - 1 -> b*B + B) and isolated finite vertex is covered.
        block_size = LINE_BLOCK_SIZE
        n_segs = n - 1
        n_blocks = (n_segs + block_size - 1) // block_size
        bxmin = np.empty(n_blocks, dtype=np.float64)
        bxmax = np.empty(n_blocks, dtype=np.float64)
        bymin = np.empty(n_blocks, dtype=np.float64)
        bymax = np.empty(n_blocks, dtype=np.float64)

        x_lo = np.where(finite, x, np.inf)
        x_hi = np.where(finite, x, -np.inf)
        y_lo = np.where(finite, y, np.inf)
        y_hi = np.where(finite, y, -np.inf)

        # Fast vectorized reduction for the full vertex blocks, then include the
        # single bridge endpoint vertex if it is finite.
        full_count = n_segs // block_size
        if full_count > 0:
            end_v = full_count * block_size
            bxmin[:full_count] = x_lo[:end_v].reshape(full_count, block_size).min(axis=1)
            bxmax[:full_count] = x_hi[:end_v].reshape(full_count, block_size).max(axis=1)
            bymin[:full_count] = y_lo[:end_v].reshape(full_count, block_size).min(axis=1)
            bymax[:full_count] = y_hi[:end_v].reshape(full_count, block_size).max(axis=1)
            bridge_idx = np.arange(1, full_count + 1, dtype=np.int64) * block_size
            np.minimum(bxmin[:full_count], x_lo[bridge_idx], out=bxmin[:full_count])
            np.maximum(bxmax[:full_count], x_hi[bridge_idx], out=bxmax[:full_count])
            np.minimum(bymin[:full_count], y_lo[bridge_idx], out=bymin[:full_count])
            np.maximum(bymax[:full_count], y_hi[bridge_idx], out=bymax[:full_count])

        for b in range(full_count, n_blocks):
            v0 = b * block_size
            v1 = min(n, v0 + block_size + 1)
            bxmin[b] = x_lo[v0:v1].min()
            bxmax[b] = x_hi[v0:v1].max()
            bymin[b] = y_lo[v0:v1].min()
            bymax[b] = y_hi[v0:v1].max()

        return cls("blocks", x, y, valid_seg, bxmin, bxmax, bymin, bymax)

    def _slice_segments(self, i0: int, i1: int, sxmin: float, symin: float, sxmax: float, symax: float):
        if i1 - i0 < 2:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64
        xs = self.x[i0:i1]
        ys = self.y[i0:i1]
        x0 = xs[:-1]
        x1 = xs[1:]
        y0 = ys[:-1]
        y1 = ys[1:]
        mask = self.valid_seg[i0 : i1 - 1]
        mask = (
            mask
            & (np.maximum(x0, x1) >= sxmin)
            & (np.minimum(x0, x1) <= sxmax)
            & (np.maximum(y0, y1) >= symin)
            & (np.minimum(y0, y1) <= symax)
        )
        if not np.any(mask):
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64
        return x0[mask], y0[mask], x1[mask], y1[mask]

    def query_segments(
        self, sxmin: float, symin: float, sxmax: float, symax: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.x)
        if self.mode == "empty" or n < 2:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64

        if self.mode == "monotonic_asc":
            i0 = max(0, int(np.searchsorted(self.x, sxmin, side="left")) - 1)
            i1 = min(n, int(np.searchsorted(self.x, sxmax, side="right")) + 1)
            return self._slice_segments(i0, i1, sxmin, symin, sxmax, symax)

        if self.mode == "monotonic_desc":
            xr = self.x[::-1]
            r0 = int(np.searchsorted(xr, sxmin, side="left"))
            r1 = int(np.searchsorted(xr, sxmax, side="right"))
            i0 = max(0, n - r1 - 1)
            i1 = min(n, n - r0 + 1)
            return self._slice_segments(i0, i1, sxmin, symin, sxmax, symax)

        hit_blocks = np.flatnonzero(
            (self.bxmax >= sxmin)
            & (self.bxmin <= sxmax)
            & (self.bymax >= symin)
            & (self.bymin <= symax)
        )
        if len(hit_blocks) == 0:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64

        # Merge contiguous hit blocks into single slices to minimize overhead.
        block_size = LINE_BLOCK_SIZE
        out_x0 = []
        out_y0 = []
        out_x1 = []
        out_y1 = []
        start_b = int(hit_blocks[0])
        prev_b = start_b
        for b in hit_blocks[1:]:
            bi = int(b)
            if bi == prev_b + 1:
                prev_b = bi
                continue
            v0 = start_b * block_size
            v1 = min(n, (prev_b + 1) * block_size + 1)
            sx0, sy0, sx1, sy1 = self._slice_segments(v0, v1, sxmin, symin, sxmax, symax)
            if len(sx0):
                out_x0.append(sx0)
                out_y0.append(sy0)
                out_x1.append(sx1)
                out_y1.append(sy1)
            start_b = prev_b = bi
        v0 = start_b * block_size
        v1 = min(n, (prev_b + 1) * block_size + 1)
        sx0, sy0, sx1, sy1 = self._slice_segments(v0, v1, sxmin, symin, sxmax, symax)
        if len(sx0):
            out_x0.append(sx0)
            out_y0.append(sy0)
            out_x1.append(sx1)
            out_y1.append(sy1)

        if not out_x0:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64
        if len(out_x0) == 1:
            return out_x0[0], out_y0[0], out_x1[0], out_y1[0]
        return (
            np.concatenate(out_x0),
            np.concatenate(out_y0),
            np.concatenate(out_x1),
            np.concatenate(out_y1),
        )

    def query_vertices(
        self, sxmin: float, symin: float, sxmax: float, symax: float
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.x)
        if self.mode == "empty" or n == 0:
            return _EMPTY_F64, _EMPTY_F64

        if self.mode == "monotonic_asc":
            i0 = max(0, int(np.searchsorted(self.x, sxmin, side="left")))
            i1 = min(n, int(np.searchsorted(self.x, sxmax, side="right")))
            if i1 <= i0:
                return _EMPTY_F64, _EMPTY_F64
            xs = self.x[i0:i1]
            ys = self.y[i0:i1]
            mask = np.isfinite(ys) & (ys >= symin) & (ys <= symax)
            return xs[mask], ys[mask]

        if self.mode == "monotonic_desc":
            xr = self.x[::-1]
            r0 = int(np.searchsorted(xr, sxmin, side="left"))
            r1 = int(np.searchsorted(xr, sxmax, side="right"))
            i0 = max(0, n - r1)
            i1 = min(n, n - r0)
            if i1 <= i0:
                return _EMPTY_F64, _EMPTY_F64
            xs = self.x[i0:i1]
            ys = self.y[i0:i1]
            mask = np.isfinite(ys) & (ys >= symin) & (ys <= symax)
            return xs[mask], ys[mask]

        if n == 1:
            x0, y0 = self.x[0], self.y[0]
            if (
                math.isfinite(x0)
                and math.isfinite(y0)
                and sxmin <= x0 <= sxmax
                and symin <= y0 <= symax
            ):
                return self.x, self.y
            return _EMPTY_F64, _EMPTY_F64

        hit_blocks = np.flatnonzero(
            (self.bxmax >= sxmin)
            & (self.bxmin <= sxmax)
            & (self.bymax >= symin)
            & (self.bymin <= symax)
        )
        if len(hit_blocks) == 0:
            return _EMPTY_F64, _EMPTY_F64

        block_size = LINE_BLOCK_SIZE
        last_block = len(self.bxmin) - 1
        out_x = []
        out_y = []
        for b in hit_blocks:
            bi = int(b)
            v0 = bi * block_size
            v1 = n if bi == last_block else (bi + 1) * block_size
            if v1 <= v0:
                continue
            xs = self.x[v0:v1]
            ys = self.y[v0:v1]
            mask = (
                np.isfinite(xs)
                & np.isfinite(ys)
                & (xs >= sxmin)
                & (xs <= sxmax)
                & (ys >= symin)
                & (ys <= symax)
            )
            if np.any(mask):
                out_x.append(xs[mask])
                out_y.append(ys[mask])
        if not out_x:
            return _EMPTY_F64, _EMPTY_F64
        if len(out_x) == 1:
            return out_x[0], out_y[0]
        return np.concatenate(out_x), np.concatenate(out_y)


class ScatterIndex:
    def __init__(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        order: np.ndarray,
        grid_n: int = 0,
        xmin: float = 0.0,
        xmax: float = 0.0,
        ymin: float = 0.0,
        ymax: float = 0.0,
        inv_dx: float = 0.0,
        inv_dy: float = 0.0,
        offsets=None,
    ):
        self.xs = xs
        self.ys = ys
        self.order = order
        self.grid_n = grid_n
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.inv_dx = inv_dx
        self.inv_dy = inv_dy
        self.offsets = offsets

    @classmethod
    def build(cls, x: np.ndarray, y: np.ndarray) -> "ScatterIndex":
        x = _to_f64_1d(x)
        y = _to_f64_1d(y)
        n = min(len(x), len(y))
        if n == 0:
            return cls(_EMPTY_F64, _EMPTY_F64, _EMPTY_I64)
        x = x[:n]
        y = y[:n]
        finite = np.isfinite(x) & np.isfinite(y)
        orig_idx = np.flatnonzero(finite).astype(np.int64, copy=False)
        m = len(orig_idx)
        if m == 0:
            return cls(_EMPTY_F64, _EMPTY_F64, _EMPTY_I64)

        xf = x[orig_idx]
        yf = y[orig_idx]
        if m <= SCATTER_GRID_THRESHOLD:
            return cls(xf, yf, orig_idx, grid_n=0)

        grid_n = min(512, max(64, int(math.sqrt(m / 24.0))))
        xmin = float(xf.min())
        xmax = float(xf.max())
        ymin = float(yf.min())
        ymax = float(yf.max())
        dx = xmax - xmin
        dy = ymax - ymin
        inv_dx = 0.0 if dx <= 0.0 else grid_n / dx
        inv_dy = 0.0 if dy <= 0.0 else grid_n / dy

        if inv_dx > 0.0:
            gx = np.clip(((xf - xmin) * inv_dx).astype(np.int32), 0, grid_n - 1)
        else:
            gx = np.zeros(m, dtype=np.int32)
        if inv_dy > 0.0:
            gy = np.clip(((yf - ymin) * inv_dy).astype(np.int32), 0, grid_n - 1)
        else:
            gy = np.zeros(m, dtype=np.int32)

        cell = gy * grid_n + gx
        perm = np.argsort(cell, kind="quicksort")
        counts = np.bincount(cell, minlength=grid_n * grid_n)
        offsets = np.empty(grid_n * grid_n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        return cls(
            xs=xf[perm],
            ys=yf[perm],
            order=orig_idx[perm],
            grid_n=grid_n,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            inv_dx=inv_dx,
            inv_dy=inv_dy,
            offsets=offsets,
        )

    def query_points(
        self, sxmin: float, symin: float, sxmax: float, symax: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(self.xs) == 0:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_I64

        if self.grid_n == 0:
            mask = (
                (self.xs >= sxmin)
                & (self.xs <= sxmax)
                & (self.ys >= symin)
                & (self.ys <= symax)
            )
            if not np.any(mask):
                return _EMPTY_F64, _EMPTY_F64, _EMPTY_I64
            return self.xs[mask], self.ys[mask], self.order[mask]

        if (
            sxmax < self.xmin
            or sxmin > self.xmax
            or symax < self.ymin
            or symin > self.ymax
        ):
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_I64

        g = self.grid_n
        if self.inv_dx > 0.0:
            gx0 = max(0, min(g - 1, int((sxmin - self.xmin) * self.inv_dx)))
            gx1 = max(0, min(g - 1, int((sxmax - self.xmin) * self.inv_dx)))
        else:
            gx0 = gx1 = 0
        if self.inv_dy > 0.0:
            gy0 = max(0, min(g - 1, int((symin - self.ymin) * self.inv_dy)))
            gy1 = max(0, min(g - 1, int((symax - self.ymin) * self.inv_dy)))
        else:
            gy0 = gy1 = 0

        offsets = self.offsets
        out_x = []
        out_y = []
        out_i = []
        for cy in range(gy0, gy1 + 1):
            base = cy * g
            s = int(offsets[base + gx0])
            e = int(offsets[base + gx1 + 1])
            if e <= s:
                continue
            sx = self.xs[s:e]
            sy = self.ys[s:e]
            mask = (sx >= sxmin) & (sx <= sxmax) & (sy >= symin) & (sy <= symax)
            if np.any(mask):
                out_x.append(sx[mask])
                out_y.append(sy[mask])
                out_i.append(self.order[s:e][mask])

        if not out_x:
            return _EMPTY_F64, _EMPTY_F64, _EMPTY_I64
        if len(out_x) == 1:
            return out_x[0], out_y[0], out_i[0]
        return (
            np.concatenate(out_x),
            np.concatenate(out_y),
            np.concatenate(out_i),
        )


def extract_artist_rgba(color, alpha=None) -> tuple[int, int, int, int]:
    try:
        r, g, b, a = to_rgba(color, alpha=alpha)
    except Exception:
        r, g, b, a = 0.0, 0.0, 0.0, 1.0
    return (
        max(0, min(255, int(round(r * 255)))),
        max(0, min(255, int(round(g * 255)))),
        max(0, min(255, int(round(b * 255)))),
        max(0, min(255, int(round(a * 255)))),
    )


def axes_at_point(figure, x_qt: float, y_qt: float, canvas_height: float, dpr: float) -> list:
    if figure is None or dpr <= 0:
        return []
    hits = []
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        bbox = ax.bbox
        x0 = float(bbox.x0) / dpr
        x1 = float(bbox.x1) / dpr
        y0 = float(canvas_height) - float(bbox.y1) / dpr
        y1 = float(canvas_height) - float(bbox.y0) / dpr
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        if x0 <= x_qt <= x1 and y0 <= y_qt <= y1:
            hits.append(ax)
    hits.sort(key=lambda a: a.get_zorder())
    return hits


def has_non_vector_artists(ax) -> bool:
    if getattr(ax, "name", "rectilinear") != "rectilinear":
        return True
    if any(img.get_visible() for img in getattr(ax, "images", ())):
        return True
    if any(patch.get_visible() for patch in getattr(ax, "patches", ())):
        return True
    for col in getattr(ax, "collections", ()):
        if not col.get_visible():
            continue
        if not isinstance(col, PathCollection) or col.get_offset_transform() != ax.transData:
            return True
    return False


class AxesSpatialCache:
    def __init__(self, on_ready=None):
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._released = False
        self._cache = {}
        self._pending = set()
        self._executor = None

    def _get_executor(self):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="pc-spatial"
            )
        return self._executor

    def _submit(self, slot, pending_key, scale_key, fingerprint, artist_ref, builder):
        with self._lock:
            if self._released:
                return
            if pending_key in self._pending:
                return
            self._pending.add(pending_key)
            executor = self._get_executor()

        def _run():
            try:
                index = builder()
            except Exception:
                index = None
            notify = False
            with self._lock:
                self._pending.discard(pending_key)
                if not self._released and index is not None:
                    self._cache[slot] = (artist_ref, scale_key, fingerprint, index)
                    notify = True
            if notify and self._on_ready is not None:
                self._on_ready()

        try:
            executor.submit(_run)
        except RuntimeError:
            with self._lock:
                self._pending.discard(pending_key)

    @staticmethod
    def _transform_to_scale(ax, x, y, xscale, yscale):
        if xscale == "linear" and yscale == "linear":
            return x, y
        xy = np.column_stack((x, y))
        txy = np.asarray(ax.transScale.transform(xy), dtype=np.float64)
        return np.ascontiguousarray(txy[:, 0]), np.ascontiguousarray(txy[:, 1])

    def _get_or_build(self, kind: str, artist, ax, n: int, fingerprint, extract_xy_fn, build_fn):
        xscale = ax.get_xscale()
        yscale = ax.get_yscale()
        scale_key = _scale_key(ax, xscale, yscale)
        slot = (kind, id(artist))
        pending_key = (kind, id(artist), scale_key, fingerprint)
        with self._lock:
            entry = self._cache.get(slot)
            if (
                entry is not None
                and entry[0]() is artist
                and entry[1] == scale_key
                and entry[2] == fingerprint
            ):
                return entry[3], False
            if pending_key in self._pending:
                return None, True

        x, y = extract_xy_fn()
        artist_ref = weakref.ref(artist)
        if n <= ASYNC_INDEX_THRESHOLD:
            sx, sy = self._transform_to_scale(ax, x, y, xscale, yscale)
            index = build_fn(sx, sy)
            with self._lock:
                if not self._released:
                    self._cache[slot] = (artist_ref, scale_key, fingerprint, index)
            return index, False

        # Transform non-linear coordinates on the main thread so workers never touch ax.transScale.
        if xscale == "linear" and yscale == "linear":
            tx = np.array(x, dtype=np.float64, copy=True)
            ty = np.array(y, dtype=np.float64, copy=True)
        else:
            tx, ty = self._transform_to_scale(ax, x, y, xscale, yscale)

        def _build():
            return build_fn(tx, ty)

        self._submit(slot, pending_key, scale_key, fingerprint, artist_ref, _build)
        return None, True

    def get_line_index(self, ax, line) -> tuple[LineIndex | None, bool]:
        if line.get_transform() != ax.transData:
            return None, False
        if line.get_drawstyle() not in ("default", None):
            return None, False
        raw_x = line.get_xdata(orig=False)
        raw_y = line.get_ydata(orig=False)
        n = min(len(raw_x), len(raw_y))
        if n == 0:
            return LineIndex("empty", _EMPTY_F64, _EMPTY_F64, np.empty(0, dtype=bool)), False

        def _extract():
            return _to_f64_1d(raw_x)[:n], _to_f64_1d(raw_y)[:n]

        fp = _xy_fingerprint(raw_x, raw_y, n)
        return self._get_or_build("line", line, ax, n, fp, _extract, LineIndex.build)

    def get_scatter_index(self, ax, col) -> tuple[ScatterIndex | None, bool]:
        if not isinstance(col, PathCollection) or col.get_offset_transform() != ax.transData:
            return None, False
        offsets = col.get_offsets()
        shape = getattr(offsets, "shape", None)
        if shape is None:
            offsets = np.asarray(offsets, dtype=np.float64)
            shape = offsets.shape
        if len(shape) != 2 or shape[1] < 2 or shape[0] == 0:
            return ScatterIndex(_EMPTY_F64, _EMPTY_F64, _EMPTY_I64), False
        n = shape[0]

        def _extract():
            arr = np.ma.filled(offsets, np.nan) if np.ma.isMaskedArray(offsets) else offsets
            arr = np.asarray(arr, dtype=np.float64)
            return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])

        fp = _offsets_fingerprint(offsets, n)
        return self._get_or_build("scatter", col, ax, n, fp, _extract, ScatterIndex.build)

    def on_figure_draw(self):
        with self._lock:
            dead = [k for k, entry in self._cache.items() if entry[0]() is None]
            for k in dead:
                del self._cache[k]

    def release(self):
        with self._lock:
            self._released = True
            self._pending.clear()
            self._cache.clear()
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
