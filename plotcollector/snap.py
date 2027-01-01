from dataclasses import dataclass
import math

import numpy as np
from matplotlib.collections import PathCollection

from .spatial import NO_LINE_STYLES, NO_MARKERS, ScaleTransform, axes_at_point

SNAP_MODES = ("ALL", "LINE", "SCATTER", "OFF")
SNAP_RADIUS_PX = 12.0
INTERSECTION_RADIUS_FACTOR = 1.25
VERTEX_PULL_PX = 5.0
SCATTER_TIE_BIAS_PX = 2.0
MAX_INTERSECTION_SEGS_PER_LINE = 32
MAX_TOTAL_INTERSECTION_SEGS = 256
MAX_CHUNK_PAIR_TESTS = 32

_EMPTY_F64 = np.empty(0, dtype=np.float64)


@dataclass(frozen=True)
class SnapResult:
    kind: str  # "intersection", "scatter", "line_vertex", "line"
    x_qt: float
    y_qt: float
    x_data: float
    y_data: float
    axes: object
    distance_px: float
    artist: object
    second_artist: object = None

    def format_coord(self) -> str:
        try:
            text = self.axes.format_coord(self.x_data, self.y_data).strip()
        except Exception:
            text = ""
        return text or f"x={self.x_data:.4g}, y={self.y_data:.4g}"


@dataclass
class _LineGroup:
    ax: object
    artist: object
    qx0: np.ndarray
    qy0: np.ndarray
    qx1: np.ndarray
    qy1: np.ndarray
    sx0: np.ndarray
    sy0: np.ndarray
    sx1: np.ndarray
    sy1: np.ndarray
    is_monotonic: bool = False
    max_chunks: int = MAX_INTERSECTION_SEGS_PER_LINE
    chunk_bounds: list[tuple[int, int]] | None = None
    cb_x0: np.ndarray | None = None
    cb_y0: np.ndarray | None = None
    cb_x1: np.ndarray | None = None
    cb_y1: np.ndarray | None = None


def cycle_snap_mode(current: str, step: int = 1) -> str:
    try:
        idx = SNAP_MODES.index(current)
    except ValueError:
        return "ALL"
    return SNAP_MODES[(idx + step) % len(SNAP_MODES)]


def _scale_to_data(ax, sx: float, sy: float) -> tuple[float, float]:
    if ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
        return float(sx), float(sy)
    pt = ax.transScale.inverted().transform([[sx, sy]])[0]
    return float(pt[0]), float(pt[1])


def _extract_dynamic_line_segments_qt(line, ax, canvas_h: float, dpr: float, cx: float, cy: float, r: float):
    has_real_vertices = line.get_transform() == ax.transData
    try:
        if line.get_drawstyle() not in ("default", None):
            verts = np.asarray(line.get_path().vertices, dtype=np.float64)
            disp = line.get_transform().transform(verts)
        else:
            xy = np.asarray(line.get_xydata(), dtype=np.float64)
            if xy.ndim != 2 or xy.shape[0] < 2:
                return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, has_real_vertices
            disp = line.get_transform().transform(xy)
    except Exception:
        return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, has_real_vertices

    if disp.ndim != 2 or disp.shape[0] < 2:
        return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, has_real_vertices

    qx = disp[:, 0] / dpr
    qy = canvas_h - disp[:, 1] / dpr
    finite = np.isfinite(qx) & np.isfinite(qy)
    valid = finite[:-1] & finite[1:]
    if not np.any(valid):
        return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, has_real_vertices

    qx0 = qx[:-1][valid]
    qy0 = qy[:-1][valid]
    qx1 = qx[1:][valid]
    qy1 = qy[1:][valid]
    mask = (
        (np.maximum(qx0, qx1) >= cx - r)
        & (np.minimum(qx0, qx1) <= cx + r)
        & (np.maximum(qy0, qy1) >= cy - r)
        & (np.minimum(qy0, qy1) <= cy + r)
    )
    if not np.any(mask):
        return _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, _EMPTY_F64, has_real_vertices
    return qx0[mask], qy0[mask], qx1[mask], qy1[mask], has_real_vertices


def _segment_intersections(
    a_qx0,
    a_qy0,
    a_qx1,
    a_qy1,
    b_qx0,
    b_qy0,
    b_qx1,
    b_qy1,
    cx: float,
    cy: float,
    max_r: float,
    same_line: bool = False,
):
    na = len(a_qx0)
    nb = len(b_qx0)
    if na == 0 or nb == 0:
        return None

    d1x = (a_qx1 - a_qx0)[:, None]
    d1y = (a_qy1 - a_qy0)[:, None]
    d2x = (b_qx1 - b_qx0)[None, :]
    d2y = (b_qy1 - b_qy0)[None, :]
    denom = d1x * d2y - d1y * d2x

    valid = np.abs(denom) >= 1e-10
    if same_line:
        # Skip duplicate/self pairs and consecutive segments that share an endpoint vertex.
        shares_ep = (
            ((np.abs(a_qx0[:, None] - b_qx0[None, :]) < 1e-12) & (np.abs(a_qy0[:, None] - b_qy0[None, :]) < 1e-12))
            | ((np.abs(a_qx0[:, None] - b_qx1[None, :]) < 1e-12) & (np.abs(a_qy0[:, None] - b_qy1[None, :]) < 1e-12))
            | ((np.abs(a_qx1[:, None] - b_qx0[None, :]) < 1e-12) & (np.abs(a_qy1[:, None] - b_qy0[None, :]) < 1e-12))
            | ((np.abs(a_qx1[:, None] - b_qx1[None, :]) < 1e-12) & (np.abs(a_qy1[:, None] - b_qy1[None, :]) < 1e-12))
        )
        valid &= ~shares_ep
        if a_qx0 is b_qx0:
            idx_i = np.arange(na)[:, None]
            idx_j = np.arange(nb)[None, :]
            valid &= idx_j > idx_i
    if not np.any(valid):
        return None

    safe_denom = np.where(valid, denom, 1.0)
    rx = b_qx0[None, :] - a_qx0[:, None]
    ry = b_qy0[None, :] - a_qy0[:, None]
    t = (rx * d2y - ry * d2x) / safe_denom
    u = (rx * d1y - ry * d1x) / safe_denom
    eps = 1e-9
    hit = valid & (t >= -eps) & (t <= 1.0 + eps) & (u >= -eps) & (u <= 1.0 + eps)
    if not np.any(hit):
        return None

    ix = a_qx0[:, None] + t * d1x
    iy = a_qy0[:, None] + t * d1y
    dist = np.hypot(ix - cx, iy - cy)
    hit &= dist <= max_r
    if not np.any(hit):
        return None

    masked_dist = np.where(hit, dist, np.inf)
    flat_idx = int(np.argmin(masked_dist))
    i_idx, _j_idx = divmod(flat_idx, nb)
    best_dist = float(masked_dist.ravel()[flat_idx])
    best_t = float(t[i_idx, _j_idx])
    best_ix = float(ix[i_idx, _j_idx])
    best_iy = float(iy[i_idx, _j_idx])
    return best_dist, best_ix, best_iy, i_idx, best_t


def _eval_scatter_candidates(best_scatter, ax, artist, px, py, qx, qy, cx, cy, eff_r):
    if len(px) == 0:
        return best_scatter
    d2 = (qx - cx) ** 2 + (qy - cy) ** 2
    k = int(np.argmin(d2))
    dist = math.sqrt(float(d2[k]))
    if dist <= eff_r and (best_scatter is None or dist < best_scatter.distance_px):
        xd, yd = _scale_to_data(ax, float(px[k]), float(py[k]))
        return SnapResult(
            kind="scatter",
            x_qt=float(qx[k]),
            y_qt=float(qy[k]),
            x_data=xd,
            y_data=yd,
            axes=ax,
            distance_px=dist,
            artist=artist,
        )
    return best_scatter


def _group_chunks(g: _LineGroup):
    if g.chunk_bounds is not None:
        return g.chunk_bounds, g.cb_x0, g.cb_y0, g.cb_x1, g.cb_y1
    n = len(g.qx0)
    if n <= g.max_chunks:
        g.chunk_bounds = [(0, n)]
        g.cb_x0 = np.array([min(float(np.min(g.qx0)), float(np.min(g.qx1)))], dtype=np.float64)
        g.cb_y0 = np.array([min(float(np.min(g.qy0)), float(np.min(g.qy1)))], dtype=np.float64)
        g.cb_x1 = np.array([max(float(np.max(g.qx0)), float(np.max(g.qx1)))], dtype=np.float64)
        g.cb_y1 = np.array([max(float(np.max(g.qy0)), float(np.max(g.qy1)))], dtype=np.float64)
        return g.chunk_bounds, g.cb_x0, g.cb_y0, g.cb_x1, g.cb_y1
    n_chunks = max(1, min(g.max_chunks, n))
    edges = np.linspace(0, n, n_chunks + 1, dtype=int)
    chunk_bounds = []
    cb_x0 = np.empty(n_chunks, dtype=np.float64)
    cb_y0 = np.empty(n_chunks, dtype=np.float64)
    cb_x1 = np.empty(n_chunks, dtype=np.float64)
    cb_y1 = np.empty(n_chunks, dtype=np.float64)
    for ci in range(n_chunks):
        s, e = int(edges[ci]), int(edges[ci + 1])
        chunk_bounds.append((s, e))
        cb_x0[ci] = min(float(np.min(g.qx0[s:e])), float(np.min(g.qx1[s:e])))
        cb_y0[ci] = min(float(np.min(g.qy0[s:e])), float(np.min(g.qy1[s:e])))
        cb_x1[ci] = max(float(np.max(g.qx0[s:e])), float(np.max(g.qx1[s:e])))
        cb_y1[ci] = max(float(np.max(g.qy0[s:e])), float(np.max(g.qy1[s:e])))
    g.chunk_bounds = chunk_bounds
    g.cb_x0 = cb_x0
    g.cb_y0 = cb_y0
    g.cb_x1 = cb_x1
    g.cb_y1 = cb_y1
    return chunk_bounds, cb_x0, cb_y0, cb_x1, cb_y1


def _filter_chunk_to_box(g: _LineGroup, s: int, e: int, ox0: float, oy0: float, ox1: float, oy1: float, cx: float, cy: float, cap: int = 64):
    ax0 = g.qx0[s:e]
    ay0 = g.qy0[s:e]
    ax1 = g.qx1[s:e]
    ay1 = g.qy1[s:e]
    mask = (
        (np.maximum(ax0, ax1) >= ox0 - 1e-9)
        & (np.minimum(ax0, ax1) <= ox1 + 1e-9)
        & (np.maximum(ay0, ay1) >= oy0 - 1e-9)
        & (np.minimum(ay0, ay1) <= oy1 + 1e-9)
    )
    rel = np.flatnonzero(mask)
    if len(rel) == 0:
        return None
    if len(rel) > cap:
        mx = 0.5 * (ax0[rel] + ax1[rel]) - cx
        my = 0.5 * (ay0[rel] + ay1[rel]) - cy
        d2 = mx * mx + my * my
        rel = rel[np.argpartition(d2, cap)[:cap]]
    return rel + s


def _group_intersections(ga: _LineGroup, gb: _LineGroup, cx: float, cy: float, int_r: float, same_line: bool = False):
    if len(ga.qx0) <= ga.max_chunks and len(gb.qx0) <= gb.max_chunks:
        return _segment_intersections(
            ga.qx0, ga.qy0, ga.qx1, ga.qy1,
            gb.qx0, gb.qy0, gb.qx1, gb.qy1,
            cx, cy, int_r, same_line=same_line,
        )
    ab, ax0, ay0, ax1, ay1 = _group_chunks(ga)
    bb, bx0, by0, bx1, by1 = _group_chunks(gb)
    overlap = (
        (ax1[:, None] >= bx0[None, :] - 1e-9)
        & (ax0[:, None] <= bx1[None, :] + 1e-9)
        & (ay1[:, None] >= by0[None, :] - 1e-9)
        & (ay0[:, None] <= by1[None, :] + 1e-9)
    )
    if same_line:
        ci_arr = np.arange(len(ab))[:, None]
        cj_arr = np.arange(len(bb))[None, :]
        overlap &= cj_arr >= ci_arr
    pairs = np.argwhere(overlap)
    if len(pairs) == 0:
        return None

    qmin_x, qmax_x = cx - int_r, cx + int_r
    qmin_y, qmax_y = cy - int_r, cy + int_r
    ci_idx = pairs[:, 0]
    cj_idx = pairs[:, 1]
    ox0_arr = np.maximum(np.maximum(ax0[ci_idx], bx0[cj_idx]), qmin_x)
    oy0_arr = np.maximum(np.maximum(ay0[ci_idx], by0[cj_idx]), qmin_y)
    ox1_arr = np.minimum(np.minimum(ax1[ci_idx], bx1[cj_idx]), qmax_x)
    oy1_arr = np.minimum(np.minimum(ay1[ci_idx], by1[cj_idx]), qmax_y)
    keep = (ox0_arr <= ox1_arr + 1e-9) & (oy0_arr <= oy1_arr + 1e-9)
    if not np.any(keep):
        return None
    pairs = pairs[keep]
    ox0_arr = ox0_arr[keep]
    oy0_arr = oy0_arr[keep]
    ox1_arr = ox1_arr[keep]
    oy1_arr = oy1_arr[keep]

    # Test closest overlap boxes first so a hit shrinks cur_r and prunes distant pairs.
    dx_arr = np.maximum(ox0_arr - cx, np.maximum(0.0, cx - ox1_arr))
    dy_arr = np.maximum(oy0_arr - cy, np.maximum(0.0, cy - oy1_arr))
    pair_dists = np.hypot(dx_arr, dy_arr)
    order = np.argsort(pair_dists)

    cur_r = int_r
    best = None
    tested = 0
    for idx_o in order:
        if float(pair_dists[idx_o]) > cur_r:
            break
        if tested >= MAX_CHUNK_PAIR_TESTS:
            break
        tested += 1
        ci, cj = int(pairs[idx_o, 0]), int(pairs[idx_o, 1])
        ox0 = max(float(ox0_arr[idx_o]), cx - cur_r)
        oy0 = max(float(oy0_arr[idx_o]), cy - cur_r)
        ox1 = min(float(ox1_arr[idx_o]), cx + cur_r)
        oy1 = min(float(oy1_arr[idx_o]), cy + cur_r)
        if ox0 > ox1 + 1e-9 or oy0 > oy1 + 1e-9:
            continue
        sa, ea = ab[ci]
        sb, eb = bb[cj]
        ia = _filter_chunk_to_box(ga, sa, ea, ox0, oy0, ox1, oy1, cx, cy)
        if ia is None:
            continue
        if same_line and ci == cj:
            if len(ia) < 2:
                continue
            aqx0, aqy0, aqx1, aqy1 = ga.qx0[ia], ga.qy0[ia], ga.qx1[ia], ga.qy1[ia]
            hit = _segment_intersections(
                aqx0, aqy0, aqx1, aqy1, aqx0, aqy0, aqx1, aqy1, cx, cy, cur_r, same_line=True
            )
        else:
            ib = _filter_chunk_to_box(gb, sb, eb, ox0, oy0, ox1, oy1, cx, cy)
            if ib is None:
                continue
            hit = _segment_intersections(
                ga.qx0[ia], ga.qy0[ia], ga.qx1[ia], ga.qy1[ia],
                gb.qx0[ib], gb.qy0[ib], gb.qx1[ib], gb.qy1[ib],
                cx, cy, cur_r, same_line=same_line,
            )
        if hit is not None and (best is None or hit[0] < best[0]):
            best = (hit[0], hit[1], hit[2], int(ia[hit[3]]), hit[4])
            cur_r = best[0]
            if cur_r <= 0.5:
                break
    return best


def find_snap(
    figure,
    cx: float,
    cy: float,
    canvas_size,
    dpr: float,
    spatial_cache,
    mode: str = "ALL",
    zoom: float = 1.0,
    radius_px: float = SNAP_RADIUS_PX,
) -> SnapResult | None:
    if mode == "OFF" or figure is None or dpr <= 0 or spatial_cache is None:
        return None
    canvas_h = float(canvas_size.height())
    axes_list = axes_at_point(figure, cx, cy, canvas_h, dpr)
    if not axes_list:
        return None

    z = max(1.0, float(zoom))
    if z <= 1.0:
        eff_r = float(radius_px)
        int_r = eff_r * INTERSECTION_RADIUS_FACTOR
        vertex_pull = min(eff_r, VERTEX_PULL_PX)
    else:
        # Keep lens-space capture radii comfortable across 6x-32x zoom while isolating subpixel targets.
        eff_r = max(1.0, min(float(radius_px), 20.0 / z))
        int_r = max(2.0, min(float(radius_px) * 1.5, 36.0 / z))
        vertex_pull = min(eff_r, max(0.8, 10.0 / z))
    q_r = int_r

    want_scatter = mode in ("ALL", "SCATTER")
    want_line = mode in ("ALL", "LINE")

    best_scatter: SnapResult | None = None
    best_line: SnapResult | None = None
    line_groups: list[_LineGroup] = []

    # Budget intersection segments per visible line so dense early curves cannot starve later lines.
    n_stroked_lines = sum(
        1
        for ax in axes_list
        for line in ax.get_lines()
        if line.get_visible()
        and not getattr(line, "_pc_non_snappable", False)
        and line.get_linestyle() not in NO_LINE_STYLES
    )
    per_line_cap = min(
        MAX_INTERSECTION_SEGS_PER_LINE,
        max(4, MAX_TOTAL_INTERSECTION_SEGS // max(1, n_stroked_lines)),
    )

    for ax in axes_list:
        st = ScaleTransform.from_axes(ax, canvas_h, dpr)
        if st is None:
            continue
        sxmin, symin, sxmax, symax = st.qt_box_to_scale(
            cx - q_r, cy - q_r, cx + q_r, cy + q_r
        )

        if want_scatter:
            for col in ax.collections:
                if not col.get_visible():
                    continue
                if not isinstance(col, PathCollection) or col.get_offset_transform() != ax.transData:
                    continue
                idx, pending = spatial_cache.get_scatter_index(ax, col)
                if pending or idx is None:
                    continue
                px, py, _orig = idx.query_points(sxmin, symin, sxmax, symax)
                if len(px):
                    qx, qy = st.scale_to_qt(px, py)
                    best_scatter = _eval_scatter_candidates(
                        best_scatter, ax, col, px, py, qx, qy, cx, cy, eff_r
                    )

        for line in ax.get_lines():
            if not line.get_visible() or getattr(line, "_pc_non_snappable", False):
                continue
            ls = line.get_linestyle()
            marker = line.get_marker()

            if want_scatter and ls in NO_LINE_STYLES and marker not in NO_MARKERS:
                idx, pending = spatial_cache.get_line_index(ax, line)
                if not pending and idx is not None:
                    vx, vy = idx.query_vertices(sxmin, symin, sxmax, symax)
                    if len(vx):
                        qx, qy = st.scale_to_qt(vx, vy)
                        best_scatter = _eval_scatter_candidates(
                            best_scatter, ax, line, vx, vy, qx, qy, cx, cy, eff_r
                        )
                continue

            if ls in NO_LINE_STYLES:
                continue

            if not want_line:
                # In SCATTER mode, still allow single-point/isolated marker lines to snap.
                if want_scatter and marker not in NO_MARKERS:
                    idx, pending = spatial_cache.get_line_index(ax, line)
                    if not pending and idx is not None and len(idx.x) == 1:
                        vx, vy = idx.query_vertices(sxmin, symin, sxmax, symax)
                        if len(vx):
                            qx, qy = st.scale_to_qt(vx, vy)
                            best_scatter = _eval_scatter_candidates(
                                best_scatter, ax, line, vx, vy, qx, qy, cx, cy, eff_r
                            )
                continue

            idx, pending = spatial_cache.get_line_index(ax, line)
            if pending:
                continue
            if idx is not None:
                sx0, sy0, sx1, sy1 = idx.query_segments(sxmin, symin, sxmax, symax)
                if len(sx0) == 0:
                    if marker not in NO_MARKERS:
                        vx, vy = idx.query_vertices(sxmin, symin, sxmax, symax)
                        if len(vx):
                            qx, qy = st.scale_to_qt(vx, vy)
                            if want_scatter:
                                best_scatter = _eval_scatter_candidates(
                                    best_scatter, ax, line, vx, vy, qx, qy, cx, cy, eff_r
                                )
                            else:
                                d2 = (qx - cx) ** 2 + (qy - cy) ** 2
                                vk = int(np.argmin(d2))
                                vd = math.sqrt(float(d2[vk]))
                                if vd <= eff_r and (best_line is None or vd < best_line.distance_px):
                                    xd, yd = _scale_to_data(ax, float(vx[vk]), float(vy[vk]))
                                    best_line = SnapResult(
                                        kind="line_vertex",
                                        x_qt=float(qx[vk]),
                                        y_qt=float(qy[vk]),
                                        x_data=xd,
                                        y_data=yd,
                                        axes=ax,
                                        distance_px=vd,
                                        artist=line,
                                    )
                    continue
                qx0, qy0 = st.scale_to_qt(sx0, sy0)
                qx1, qy1 = st.scale_to_qt(sx1, sy1)
                has_real_vertices = True
            else:
                qx0, qy0, qx1, qy1, has_real_vertices = _extract_dynamic_line_segments_qt(
                    line, ax, canvas_h, dpr, cx, cy, q_r
                )
                if len(qx0) == 0:
                    continue
                sx0 = (qx0 - st.bx) / st.sx
                sy0 = (qy0 - st.by) / st.sy
                sx1 = (qx1 - st.bx) / st.sx
                sy1 = (qy1 - st.by) / st.sy

            dx = qx1 - qx0
            dy = qy1 - qy0
            len2 = dx * dx + dy * dy
            denom = np.where(len2 > 1e-18, len2, 1.0)
            t = np.clip(((cx - qx0) * dx + (cy - qy0) * dy) / denom, 0.0, 1.0)
            proj_x = qx0 + t * dx
            proj_y = qy0 + t * dy
            dist = np.hypot(proj_x - cx, proj_y - cy)

            k = int(np.argmin(dist))
            d_best = float(dist[k])
            if d_best <= eff_r:
                snap_kind = "line"
                snap_qx = float(proj_x[k])
                snap_qy = float(proj_y[k])
                tk = float(t[k])
                snap_sx = float(sx0[k] + tk * (sx1[k] - sx0[k]))
                snap_sy = float(sy0[k] + tk * (sy1[k] - sy0[k]))
                snap_d = d_best

                if has_real_vertices:
                    d0 = math.hypot(float(qx0[k]) - cx, float(qy0[k]) - cy)
                    d1 = math.hypot(float(qx1[k]) - cx, float(qy1[k]) - cy)
                    if d0 <= vertex_pull or d1 <= vertex_pull:
                        snap_kind = "line_vertex"
                        if d0 <= d1:
                            snap_qx, snap_qy = float(qx0[k]), float(qy0[k])
                            snap_sx, snap_sy = float(sx0[k]), float(sy0[k])
                            snap_d = d0
                        else:
                            snap_qx, snap_qy = float(qx1[k]), float(qy1[k])
                            snap_sx, snap_sy = float(sx1[k]), float(sy1[k])
                            snap_d = d1

                if best_line is None or snap_d < best_line.distance_px:
                    xd, yd = _scale_to_data(ax, snap_sx, snap_sy)
                    best_line = SnapResult(
                        kind=snap_kind,
                        x_qt=snap_qx,
                        y_qt=snap_qy,
                        x_data=xd,
                        y_data=yd,
                        axes=ax,
                        distance_px=snap_d,
                        artist=line,
                    )

            near = np.flatnonzero(dist <= int_r)
            if len(near):
                is_monotonic = idx is not None and idx.mode in ("monotonic_asc", "monotonic_desc")
                line_groups.append(
                    _LineGroup(
                        ax=ax,
                        artist=line,
                        qx0=qx0[near],
                        qy0=qy0[near],
                        qx1=qx1[near],
                        qy1=qy1[near],
                        sx0=sx0[near],
                        sy0=sy0[near],
                        sx1=sx1[near],
                        sy1=sy1[near],
                        is_monotonic=is_monotonic,
                        max_chunks=max(1, int(per_line_cap)),
                    )
                )

    if want_line and line_groups:
        best_int = None
        num_groups = len(line_groups)
        for i in range(num_groups):
            ga = line_groups[i]
            # Self-intersections for a crossing polyline (skip monotonic-X curves which cannot self-cross)
            if not ga.is_monotonic and len(ga.qx0) >= 2:
                hit = _group_intersections(ga, ga, cx, cy, int_r, same_line=True)
                if hit is not None and (best_int is None or hit[0] < best_int[0]):
                    best_int = (*hit, ga, ga.artist)
            for j in range(i + 1, num_groups):
                gb = line_groups[j]
                hit = _group_intersections(ga, gb, cx, cy, int_r, same_line=False)
                if hit is not None and (best_int is None or hit[0] < best_int[0]):
                    best_int = (*hit, ga, gb.artist)

        if best_int is not None:
            b_dist, b_ix, b_iy, seg_i, t_a, ga, second_artist = best_int
            t_clamped = max(0.0, min(1.0, t_a))
            sx = float(ga.sx0[seg_i] + t_clamped * (ga.sx1[seg_i] - ga.sx0[seg_i]))
            sy = float(ga.sy0[seg_i] + t_clamped * (ga.sy1[seg_i] - ga.sy0[seg_i]))
            xd, yd = _scale_to_data(ga.ax, sx, sy)
            return SnapResult(
                kind="intersection",
                x_qt=b_ix,
                y_qt=b_iy,
                x_data=xd,
                y_data=yd,
                axes=ga.ax,
                distance_px=b_dist,
                artist=ga.artist,
                second_artist=second_artist,
            )

    if best_scatter is not None and best_line is not None:
        if best_scatter.distance_px <= best_line.distance_px + SCATTER_TIE_BIAS_PX / z:
            return best_scatter
        return best_line
    return best_scatter or best_line
