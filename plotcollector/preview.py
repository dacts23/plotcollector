from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.qt_compat import QtCore, QtGui

from .elements import (
    AxLineElement,
    CalloutElement,
    DiagonalMeasurementElement,
    HLineElement,
    MarkupElement,
    MeasurementElement,
    PointElement,
    PolylineElement,
    ShapeElement,
    SpanElement,
    TextElement,
    VLineElement,
    clip_segment_to_rect_edge,
    data_to_qt,
    default_markup_color,
    format_measurement_text,
    measurement_label_placement,
    qt_to_data,
    scale_midpoint,
    shape_bounds,
)
from .label_cache import _LabelSprite
from .spatial import ScaleTransform, axes_at_point, plot_is_dark, qt_pen_style


def ghost_color(color_str: str, base_alpha: float = 1.0) -> QtGui.QColor:
    c = QtGui.QColor(color_str)
    c.setAlphaF(max(0.15, min(1.0, float(base_alpha) * 0.85)))
    return c


def blit_sprite(
    painter: QtGui.QPainter, sprite: _LabelSprite, x: float, y: float, dpr: float
):
    draw_x = round((x + sprite.anchor_dx_qt) * dpr) / dpr
    draw_y = round((y + sprite.anchor_dy_qt) * dpr) / dpr
    painter.save()
    painter.setOpacity(0.85)
    painter.drawImage(QtCore.QPointF(draw_x, draw_y), sprite.image)
    painter.restore()


def draw_ghost_text_sprite(
    sprite_cache,
    painter: QtGui.QPainter,
    ax,
    figure,
    dpr: float,
    x: float,
    y: float,
    text: str,
    fontsize: float,
    color: str,
    alpha: float,
    is_dark: bool,
    box_visible: bool = True,
    box_outline: bool = False,
    box_shape: str = "rounded",
    box_linewidth: float = 0.5,
    ha: str = "left",
    va: str = "baseline",
    multialignment: str = "left",
    fontfamily: str | None = None,
    rotation: float = 0.0,
    throttle_key: str | None = None,
    bypass_throttle: bool = False,
) -> QtCore.QRectF | None:
    sp = sprite_cache.get(
        ax,
        figure,
        dpr,
        text,
        fontsize,
        color,
        alpha,
        is_dark,
        box_visible=box_visible,
        box_outline=box_outline,
        box_shape=box_shape,
        box_linewidth=box_linewidth,
        ha=ha,
        va=va,
        multialignment=multialignment,
        fontfamily=fontfamily,
        rotation=rotation,
        throttle_key=throttle_key,
        bypass_throttle=bypass_throttle,
    )
    if sp is None:
        return None
    blit_sprite(painter, sp, x, y, dpr)
    return sp.box_rect_rel_qt.translated(x, y)


def draw_ghost_marker(
    painter: QtGui.QPainter,
    x: float,
    y: float,
    marker: str,
    markersize: float,
    color: QtGui.QColor,
    pt_to_px: float = 100.0 / 72.0,
):
    if marker == "None":
        return
    r = 2.0 if marker == "." else max(2.0, 0.5 * float(markersize) * pt_to_px)
    painter.save()
    painter.setPen(QtGui.QPen(color, max(0.8, pt_to_px)))
    painter.setBrush(
        color if marker in ("o", "s", "^", "D", ".") else QtCore.Qt.BrushStyle.NoBrush
    )
    if marker in ("o", "."):
        painter.drawEllipse(QtCore.QPointF(x, y), r, r)
    elif marker == "s":
        painter.drawRect(QtCore.QRectF(x - r, y - r, r * 2.0, r * 2.0))
    elif marker == "^":
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x, y - r),
                    QtCore.QPointF(x + r, y + r * 0.8),
                    QtCore.QPointF(x - r, y + r * 0.8),
                ]
            )
        )
    elif marker == "D":
        painter.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x, y - r),
                    QtCore.QPointF(x + r, y),
                    QtCore.QPointF(x, y + r),
                    QtCore.QPointF(x - r, y),
                ]
            )
        )
    elif marker == "x":
        painter.drawLines(
            [
                QtCore.QLineF(x - r, y - r, x + r, y + r),
                QtCore.QLineF(x - r, y + r, x + r, y - r),
            ]
        )
    elif marker == "+":
        painter.drawLines(
            [
                QtCore.QLineF(x - r, y, x + r, y),
                QtCore.QLineF(x, y - r, x, y + r),
            ]
        )
    else:
        painter.drawEllipse(QtCore.QPointF(x, y), r, r)
    painter.restore()


def draw_ghost_arrow(
    painter: QtGui.QPainter,
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    color: QtGui.QColor,
    linewidth: float,
    arrowstyle: str,
    pt_to_px: float = 100.0 / 72.0,
    mutation_scale: float = 10.0,
    shrink: float = 0.0,
):
    dx = p_start[0] - p_end[0]
    dy = p_start[1] - p_end[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    if shrink > 0.0:
        if length <= shrink * 2.0:
            return
        p_start = (p_start[0] - ux * shrink, p_start[1] - uy * shrink)
        p_end = (p_end[0] + ux * shrink, p_end[1] + uy * shrink)
        length -= shrink * 2.0

    lw_px = max(0.8, float(linewidth) * pt_to_px)
    painter.save()
    painter.setPen(QtGui.QPen(color, lw_px))
    painter.drawLine(QtCore.QLineF(p_start[0], p_start[1], p_end[0], p_end[1]))
    if arrowstyle != "-" and length >= 6.0:
        ah = 0.4 * float(mutation_scale) * pt_to_px
        aw = 0.2 * float(mutation_scale) * pt_to_px

        def _head(tip, sdx, sdy):
            bx = tip[0] - sdx * ah
            by = tip[1] - sdy * ah
            p_l = QtCore.QPointF(bx - sdy * aw, by + sdx * aw)
            p_r = QtCore.QPointF(bx + sdy * aw, by - sdx * aw)
            if arrowstyle in ("-|>", "fancy"):
                painter.setBrush(color)
                painter.drawPolygon(
                    QtGui.QPolygonF([QtCore.QPointF(tip[0], tip[1]), p_l, p_r])
                )
            else:
                painter.drawLine(QtCore.QLineF(tip[0], tip[1], p_l.x(), p_l.y()))
                painter.drawLine(QtCore.QLineF(tip[0], tip[1], p_r.x(), p_r.y()))

        if arrowstyle == "<->":
            _head(p_start, ux, uy)
            _head(p_end, -ux, -uy)
        else:
            _head(p_start, ux, uy)
    painter.restore()


def draw_ghost_polyline(
    painter: QtGui.QPainter,
    pts_qt: list[tuple[float, float]],
    color: QtGui.QColor,
    linewidth: float,
    linestyle: str,
    marker: str,
    markersize: float,
    closed: bool = False,
    pt_to_px: float = 100.0 / 72.0,
):
    if not pts_qt:
        return
    draw_pts = [*pts_qt, pts_qt[0]] if closed and len(pts_qt) >= 3 else pts_qt
    if len(draw_pts) >= 2:
        painter.save()
        painter.setPen(
            QtGui.QPen(
                color, max(0.8, float(linewidth) * pt_to_px), qt_pen_style(linestyle)
            )
        )
        painter.drawPolyline(
            QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in draw_pts])
        )
        painter.restore()
    for px, py in pts_qt:
        draw_ghost_marker(painter, px, py, marker, markersize, color, pt_to_px=pt_to_px)


def draw_extended_line(painter, ax, p1_data, p2_qt, st, canvas_h, dpr):
    p1 = data_to_qt(ax, p1_data[0], p1_data[1], canvas_h, dpr)
    if p1 is None:
        return
    dx = p2_qt[0] - p1[0]
    dy = p2_qt[1] - p1[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return
    span = max(st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0) * 2.0
    ux, uy = dx / norm, dy / norm
    painter.drawLine(
        QtCore.QLineF(
            p1[0] - ux * span, p1[1] - uy * span, p1[0] + ux * span, p1[1] + uy * span
        )
    )


def _paint_draft_polyline(
    painter,
    ax,
    points,
    tx,
    ty,
    canvas_h,
    dpr,
    color,
    linewidth,
    linestyle,
    marker,
    markersize,
    closed,
    pt_to_px,
):
    pts_qt = [
        p for x, y in points if (p := data_to_qt(ax, x, y, canvas_h, dpr)) is not None
    ]
    pts_qt.append((tx, ty))
    draw_ghost_polyline(
        painter,
        pts_qt,
        color,
        linewidth,
        linestyle,
        marker,
        markersize,
        closed=closed,
        pt_to_px=pt_to_px,
    )


def _paint_draft_axline(painter, ax, first_point, tx, ty, st, canvas_h, dpr, pen, color, pt_to_px):
    painter.setPen(pen)
    draw_extended_line(painter, ax, first_point, (tx, ty), st, canvas_h, dpr)
    p1_qt = data_to_qt(ax, first_point[0], first_point[1], canvas_h, dpr)
    if p1_qt is not None:
        draw_ghost_marker(painter, p1_qt[0], p1_qt[1], "o", 5.0, color, pt_to_px=pt_to_px)


def draw_measurement_preview(
    sprite_cache,
    painter,
    ax,
    figure,
    orientation: str,
    ref_d,
    study_d,
    bar_pos_d: float,
    canvas_h: float,
    dpr: float,
    color_str: str,
    base_alpha: float,
    color: QtGui.QColor,
    is_dark: bool,
    linewidth: float = 0.75,
    fontsize: float = 8.0,
    box_visible: bool = True,
    box_outline: bool = False,
    box_shape: str = "rounded",
    box_linewidth: float = 0.5,
    decimals: int = 3,
    pct_decimals: int = 2,
    display_mode: str = "both",
    label_text: str = "",
    show_delta: bool | None = None,
    show_pct: bool | None = None,
    show_prefix: bool = False,
    show_pivots: bool = False,
    label_side: str | None = None,
    arrowstyle: str = "-|>",
    pt_to_px: float = 100.0 / 72.0,
    throttle_key: str | None = None,
    bypass_throttle: bool = False,
):
    xr, yr = ref_d
    xs, ys = study_d
    vertical = orientation == "vertical"
    if vertical:
        b0 = data_to_qt(ax, bar_pos_d, yr, canvas_h, dpr)
        b1 = data_to_qt(ax, bar_pos_d, ys, canvas_h, dpr)
        w_ref = data_to_qt(ax, xr, yr, canvas_h, dpr)
        w_std = data_to_qt(ax, xs, ys, canvas_h, dpr)
        mid_d = (bar_pos_d, scale_midpoint(ax, yr, ys, is_x=False))
        r_val, s_val = yr, ys
    else:
        b0 = data_to_qt(ax, xr, bar_pos_d, canvas_h, dpr)
        b1 = data_to_qt(ax, xs, bar_pos_d, canvas_h, dpr)
        w_ref = data_to_qt(ax, xr, yr, canvas_h, dpr)
        w_std = data_to_qt(ax, xs, ys, canvas_h, dpr)
        mid_d = (scale_midpoint(ax, xr, xs, is_x=True), bar_pos_d)
        r_val, s_val = xr, xs
    if b0 is None or b1 is None or w_ref is None or w_std is None:
        return

    # Witness lines (dotted, matching MeasurementElement.apply)
    w_color = QtGui.QColor(color)
    w_color.setAlphaF(color.alphaF() * 0.75)
    painter.setPen(
        QtGui.QPen(
            w_color, max(0.85, linewidth * 1.0 * pt_to_px), QtCore.Qt.PenStyle.DotLine
        )
    )
    painter.drawLine(QtCore.QLineF(w_ref[0], w_ref[1], b0[0], b0[1]))
    painter.drawLine(QtCore.QLineF(w_std[0], w_std[1], b1[0], b1[1]))

    # Anchor dots (optional pivots, off by default)
    if show_pivots:
        draw_ghost_marker(painter, w_ref[0], w_ref[1], "o", 3.5, color, pt_to_px=pt_to_px)
        draw_ghost_marker(painter, w_std[0], w_std[1], "o", 3.5, color, pt_to_px=pt_to_px)

    # Dimension bar & one-sided arrow pointing to study (b1), matching xy=bar[1], xytext=bar[0]
    if arrowstyle != "None":
        draw_ghost_arrow(
            painter,
            b1,
            b0,
            color,
            linewidth,
            arrowstyle,
            pt_to_px=pt_to_px,
            mutation_scale=10.0,
            shrink=0.0,
        )

    # Small orthogonal end caps at both ends of the dimension bar
    cap_half = 4.5 * pt_to_px
    painter.save()
    painter.setPen(QtGui.QPen(color, max(0.85, float(linewidth) * pt_to_px)))
    for pt in (b0, b1):
        if vertical:
            painter.drawLine(QtCore.QLineF(pt[0] - cap_half, pt[1], pt[0] + cap_half, pt[1]))
        else:
            painter.drawLine(QtCore.QLineF(pt[0], pt[1] - cap_half, pt[0], pt[1] + cap_half))
    painter.restore()

    # Live formatted readout sprite
    mid_qt = data_to_qt(ax, mid_d[0], mid_d[1], canvas_h, dpr)
    if mid_qt is None:
        return
    text = format_measurement_text(
        orientation,
        r_val,
        s_val,
        decimals=decimals,
        pct_decimals=pct_decimals,
        display_mode=display_mode,
        label_text=label_text,
        show_prefix=show_prefix,
        show_delta=show_delta,
        show_pct=show_pct,
    )
    if not text:
        return
    (ox_pt, oy_pt), ha, va, multialign = measurement_label_placement(orientation, label_side)
    ox = ox_pt * pt_to_px
    oy = -oy_pt * pt_to_px
    draw_ghost_text_sprite(
        sprite_cache,
        painter,
        ax,
        figure,
        dpr,
        mid_qt[0] + ox,
        mid_qt[1] + oy,
        text,
        fontsize,
        color_str,
        base_alpha,
        is_dark,
        box_visible=box_visible,
        box_outline=box_outline,
        box_shape=box_shape,
        box_linewidth=box_linewidth,
        ha=ha,
        va=va,
        multialignment=multialign,
        fontfamily="monospace",
        throttle_key=throttle_key,
        bypass_throttle=bypass_throttle,
    )


def _paint_reposition_preview(
    ctrl, painter, ax, figure, st, tx, ty, canvas_h, dpr, is_dark, pt_to_px, bypass_throttle
):
    elem = ctrl._reposition_target
    rk = ctrl._reposition_kind
    sc = ctrl._sprite_cache
    gc = ghost_color(elem.color, elem.alpha)
    if isinstance(elem, HLineElement):
        painter.setPen(
            QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle))
        )
        painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
        if elem.show_label:
            cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
            lbl = elem.label_text.strip() or (
                f"y = {cur_d[1]:.{elem.decimals}f}"
                if cur_d is not None
                else elem.formatted_label()
            )
            lx = st.ax_x0 + 0.99 * (st.ax_x1 - st.ax_x0)
            draw_ghost_text_sprite(
                sc,
                painter,
                ax,
                figure,
                dpr,
                lx,
                ty,
                lbl,
                elem.fontsize,
                elem.color,
                elem.alpha,
                is_dark,
                box_visible=False,
                ha="right",
                va="bottom",
                throttle_key="hline",
                bypass_throttle=bypass_throttle,
            )
    elif isinstance(elem, VLineElement):
        painter.setPen(
            QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle))
        )
        painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
        if elem.show_label:
            cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
            lbl = elem.label_text.strip() or (
                f"x = {cur_d[0]:.{elem.decimals}f}"
                if cur_d is not None
                else elem.formatted_label()
            )
            ly = st.ax_y1 - 0.99 * (st.ax_y1 - st.ax_y0)
            draw_ghost_text_sprite(
                sc,
                painter,
                ax,
                figure,
                dpr,
                tx,
                ly,
                lbl,
                elem.fontsize,
                elem.color,
                elem.alpha,
                is_dark,
                box_visible=False,
                ha="left",
                va="top",
                throttle_key="vline",
                bypass_throttle=bypass_throttle,
            )
    elif isinstance(elem, PointElement):
        marker = elem.marker if elem.marker != "None" else "o"
        draw_ghost_marker(painter, tx, ty, marker, elem.markersize, gc, pt_to_px=pt_to_px)
        if elem.show_coords:
            cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
            if cur_d is not None:
                lbl = f"({cur_d[0]:.{elem.decimals}f}, {cur_d[1]:.{elem.decimals}f})"
                draw_ghost_text_sprite(
                    sc,
                    painter,
                    ax,
                    figure,
                    dpr,
                    tx + 8.0 * pt_to_px,
                    ty - 8.0 * pt_to_px,
                    lbl,
                    elem.fontsize,
                    elem.color,
                    elem.alpha,
                    is_dark,
                    box_visible=True,
                    ha="left",
                    va="baseline",
                    throttle_key="point",
                    bypass_throttle=bypass_throttle,
                )
    elif isinstance(elem, TextElement):
        draw_ghost_text_sprite(
            sc,
            painter,
            ax,
            figure,
            dpr,
            tx,
            ty,
            elem.text,
            elem.fontsize,
            elem.color,
            elem.alpha,
            is_dark,
            box_visible=elem.box_visible,
            box_outline=elem.box_outline,
            box_shape=elem.box_shape,
            box_linewidth=elem.box_linewidth,
            rotation=elem.rotation,
            ha="left",
            va="baseline",
        )
    elif isinstance(elem, CalloutElement) and rk in ("move_label", "move_anchor"):
        if rk == "move_label":
            ap = data_to_qt(ax, elem.anchor[0], elem.anchor[1], canvas_h, dpr)
            tp = (tx, ty)
            text = elem.formatted_text()
            tkey = None
        else:
            ap = (tx, ty)
            tp = data_to_qt(ax, elem.text_pos[0], elem.text_pos[1], canvas_h, dpr)
            cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
            text = (
                elem.formatted_text(anchor=cur_d)
                if cur_d is not None
                else elem.formatted_text()
            )
            tkey = "callout_anchor"
        if ap is not None and tp is not None:
            sp = sc.get(
                ax,
                figure,
                dpr,
                text,
                elem.fontsize,
                elem.color,
                elem.alpha,
                is_dark,
                box_visible=elem.box_visible,
                box_outline=elem.box_outline,
                box_shape=elem.box_shape,
                box_linewidth=elem.box_linewidth,
                ha="left",
                va="baseline",
                throttle_key=tkey,
                bypass_throttle=bypass_throttle,
            )
            if elem.arrowstyle != "None" and sp is not None:
                box_rect = sp.box_rect_rel_qt.translated(tp[0], tp[1])
                tail = clip_segment_to_rect_edge(ap, box_rect)
                if tail is not None:
                    draw_ghost_arrow(
                        painter,
                        ap,
                        tail,
                        gc,
                        elem.linewidth,
                        elem.arrowstyle,
                        pt_to_px=pt_to_px,
                        mutation_scale=elem.fontsize,
                        shrink=2.0 * pt_to_px,
                    )
            if elem.show_point:
                draw_ghost_marker(painter, ap[0], ap[1], "o", 3.5, gc, pt_to_px=pt_to_px)
            if sp is not None:
                blit_sprite(painter, sp, tp[0], tp[1], dpr)
    elif isinstance(elem, AxLineElement) and rk == "move_slope":
        draw_ghost_text_sprite(
            sc,
            painter,
            ax,
            figure,
            dpr,
            tx,
            ty,
            elem.formatted_slope(),
            elem.fontsize,
            elem.color,
            elem.alpha,
            is_dark,
            box_visible=True,
            ha="center",
            va="center",
        )
    elif isinstance(elem, AxLineElement) and ctrl._points:
        pen = QtGui.QPen(
            gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle)
        )
        _paint_draft_axline(
            painter, ax, ctrl._points[0], tx, ty, st, canvas_h, dpr, pen, gc, pt_to_px
        )
    elif isinstance(elem, PolylineElement) and rk == "delete_vertex":
        vi = elem.nearest_vertex_index(tx, ty, canvas_h, dpr)
        if 0 <= vi < len(elem.points):
            vq = data_to_qt(ax, elem.points[vi][0], elem.points[vi][1], canvas_h, dpr)
            if vq is not None:
                del_col = QtGui.QColor("#F87171") if is_dark else QtGui.QColor("#DC2626")
                painter.setPen(QtGui.QPen(del_col, 2.0))
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                hr = max(6.0, 0.5 * elem.markersize * pt_to_px + 3.0)
                painter.drawEllipse(QtCore.QPointF(vq[0], vq[1]), hr, hr)
                painter.drawLine(
                    QtCore.QLineF(vq[0] - 4.0, vq[1] - 4.0, vq[0] + 4.0, vq[1] + 4.0)
                )
                painter.drawLine(
                    QtCore.QLineF(vq[0] - 4.0, vq[1] + 4.0, vq[0] + 4.0, vq[1] - 4.0)
                )
    elif isinstance(elem, PolylineElement) and rk == "move_vertex":
        if ctrl._reposition_vertex_idx is None:
            vi = elem.nearest_vertex_index(tx, ty, canvas_h, dpr)
            if 0 <= vi < len(elem.points):
                vq = data_to_qt(ax, elem.points[vi][0], elem.points[vi][1], canvas_h, dpr)
                if vq is not None:
                    painter.setPen(QtGui.QPen(gc, 2.0))
                    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    hr = max(6.0, 0.5 * elem.markersize * pt_to_px + 3.0)
                    painter.drawEllipse(QtCore.QPointF(vq[0], vq[1]), hr, hr)
        else:
            vi = ctrl._reposition_vertex_idx
            pts_qt = []
            for i, (px, py) in enumerate(elem.points):
                if i == vi:
                    pts_qt.append((tx, ty))
                else:
                    pq = data_to_qt(ax, px, py, canvas_h, dpr)
                    if pq is not None:
                        pts_qt.append(pq)
            draw_ghost_polyline(
                painter,
                pts_qt,
                gc,
                elem.linewidth,
                elem.linestyle,
                elem.marker,
                elem.markersize,
                elem.closed,
                pt_to_px=pt_to_px,
            )
    elif isinstance(elem, ShapeElement):
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        if cur_d is None:
            return
        tmp_p0, tmp_p1, tmp_p2 = elem.p0, elem.p1, elem.p2
        if rk == "move_center":
            cx, cy = elem.center
            dx, dy = cur_d[0] - cx, cur_d[1] - cy
            tmp_p0 = (elem.p0[0] + dx, elem.p0[1] + dy)
            tmp_p1 = (elem.p1[0] + dx, elem.p1[1] + dy)
            if tmp_p2 is not None:
                tmp_p2 = (tmp_p2[0] + dx, tmp_p2[1] + dy)
        elif rk == "move_radius":
            r = max(1e-6, math.hypot(cur_d[0] - elem.p0[0], cur_d[1] - elem.p0[1]))
            tmp_p1 = (elem.p0[0] + r, elem.p0[1] + r)
        elif rk == "move_radii":
            tmp_p1 = (elem.p0[0] + max(1e-6, abs(cur_d[0] - elem.p0[0])), elem.p0[1] + max(1e-6, abs(cur_d[1] - elem.p0[1])))
        elif rk == "move_size":
            h = max(1e-6, max(abs(cur_d[0] - elem.p0[0]), abs(cur_d[1] - elem.p0[1])))
            tmp_p1 = (elem.p0[0] + h, elem.p0[1] + h)
        elif rk in ("move_p0", "move_v0"):
            tmp_p0 = cur_d
        elif rk in ("move_p1", "move_v1"):
            tmp_p1 = cur_d
        elif rk == "move_v2":
            tmp_p2 = cur_d
        painter.setPen(QtGui.QPen(gc, max(0.8, elem.linewidth * pt_to_px), qt_pen_style(elem.linestyle)))
        if elem.fill_enabled:
            fc = QtGui.QColor(elem.fill_color or elem.color)
            fc.setAlphaF(min(0.45, elem.fill_alpha))
            painter.setBrush(fc)
        else:
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        if elem.shape == "foci_ellipse":
            tmp = ShapeElement(ax, "foci_ellipse", tmp_p0, tmp_p1, tmp_p2 or tmp_p1)
            qpts = [data_to_qt(ax, p[0], p[1], canvas_h, dpr) for p in tmp._perimeter_points(65)]
            if all(p is not None for p in qpts):
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in qpts]))
            for fp in (tmp_p0, tmp_p1):
                qp = data_to_qt(ax, fp[0], fp[1], canvas_h, dpr)
                if qp is not None:
                    draw_ghost_marker(painter, qp[0], qp[1], "+", 5.0, gc, pt_to_px=pt_to_px)
        elif elem.shape == "triangle":
            qpts = [data_to_qt(ax, v[0], v[1], canvas_h, dpr) for v in (tmp_p0, tmp_p1, tmp_p2 or tmp_p1)]
            if all(p is not None for p in qpts):
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in qpts]))
        else:
            x0, y0, w, h = shape_bounds(elem.shape, tmp_p0, tmp_p1)
            q0 = data_to_qt(ax, x0, y0, canvas_h, dpr)
            q1 = data_to_qt(ax, x0 + w, y0 + h, canvas_h, dpr)
            if q0 is not None and q1 is not None:
                rect = QtCore.QRectF(min(q0[0], q1[0]), min(q0[1], q1[1]), max(1.0, abs(q1[0] - q0[0])), max(1.0, abs(q1[1] - q0[1])))
                if elem.shape in ("oval", "circle"):
                    painter.drawEllipse(rect)
                else:
                    painter.drawRect(rect)
    elif isinstance(elem, SpanElement):
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        if cur_d is not None:
            is_h = elem.orientation == "horizontal"
            v0, v1 = elem.v0, elem.v1
            cur_v = cur_d[1] if is_h else cur_d[0]
            if rk == "move_start":
                v0 = cur_v
            elif rk == "move_end":
                v1 = cur_v
            p0 = data_to_qt(ax, 1.0, min(v0, v1), canvas_h, dpr) if is_h else data_to_qt(ax, min(v0, v1), 1.0, canvas_h, dpr)
            p1 = data_to_qt(ax, 1.0, max(v0, v1), canvas_h, dpr) if is_h else data_to_qt(ax, max(v0, v1), 1.0, canvas_h, dpr)
            if p0 is not None and p1 is not None:
                band = (
                    QtCore.QRectF(st.ax_x0, min(p0[1], p1[1]), st.ax_x1 - st.ax_x0, max(1.0, abs(p1[1] - p0[1])))
                    if is_h
                    else QtCore.QRectF(min(p0[0], p1[0]), st.ax_y0, max(1.0, abs(p1[0] - p0[0])), st.ax_y1 - st.ax_y0)
                )
                painter.fillRect(band, gc)
    elif isinstance(elem, DiagonalMeasurementElement):
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        if cur_d is not None:
            ref_d = cur_d if rk == "move_ref" else elem.ref
            study_d = cur_d if rk == "move_study" else elem.study
            p0 = data_to_qt(ax, ref_d[0], ref_d[1], canvas_h, dpr)
            p1 = data_to_qt(ax, study_d[0], study_d[1], canvas_h, dpr)
            if p0 is not None and p1 is not None:
                if elem.show_pivots:
                    draw_ghost_marker(painter, p0[0], p0[1], "o", 3.5, gc, pt_to_px=pt_to_px)
                    draw_ghost_marker(painter, p1[0], p1[1], "o", 3.5, gc, pt_to_px=pt_to_px)
                if elem.arrowstyle != "None":
                    draw_ghost_arrow(painter, p1, p0, gc, elem.linewidth, elem.arrowstyle, pt_to_px=pt_to_px, mutation_scale=10.0, shrink=0.0)
                tmp = DiagonalMeasurementElement(
                    ax, ref_d, study_d, decimals=elem.decimals,
                    show_dx=elem.show_dx, show_dy=elem.show_dy, show_dist=elem.show_dist,
                    show_slope=elem.show_slope, show_angle=elem.show_angle, show_inv_dx=elem.show_inv_dx,
                )
                txt = tmp.formatted_text()
                if txt:
                    mid = data_to_qt(ax, scale_midpoint(ax, ref_d[0], study_d[0], True), scale_midpoint(ax, ref_d[1], study_d[1], False), canvas_h, dpr)
                    if mid is not None:
                        draw_ghost_text_sprite(sc, painter, ax, figure, dpr, mid[0], mid[1] - 8.0 * pt_to_px, txt, elem.fontsize, elem.color, elem.alpha, is_dark, box_visible=elem.box_visible, box_outline=elem.box_outline, box_shape=elem.box_shape, box_linewidth=elem.box_linewidth, ha="center", va="bottom", multialignment="left", fontfamily="monospace", throttle_key="meas_d", bypass_throttle=bypass_throttle)
    elif isinstance(elem, MeasurementElement):
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        if cur_d is not None:
            ref_d, study_d, bar_d = elem.ref, elem.study, elem.bar_pos
            if rk == "move_bar":
                bar_d = cur_d[0] if elem.orientation == "vertical" else cur_d[1]
            elif rk == "move_ref":
                ref_d = cur_d
            elif rk == "move_study":
                study_d = cur_d
            draw_measurement_preview(
                sc,
                painter,
                ax,
                figure,
                elem.orientation,
                ref_d,
                study_d,
                bar_d,
                canvas_h,
                dpr,
                elem.color,
                elem.alpha,
                gc,
                is_dark,
                linewidth=elem.linewidth,
                fontsize=elem.fontsize,
                box_visible=elem.box_visible,
                box_outline=elem.box_outline,
                box_shape=elem.box_shape,
                box_linewidth=elem.box_linewidth,
                decimals=elem.decimals,
                pct_decimals=elem.pct_decimals,
                display_mode=elem.display_mode,
                label_text=elem.label_text,
                show_delta=elem.show_delta,
                show_pct=elem.show_pct,
                show_prefix=elem.show_prefix,
                show_pivots=elem.show_pivots,
                label_side=elem.label_side,
                arrowstyle=elem.arrowstyle,
                pt_to_px=pt_to_px,
                throttle_key=None if rk == "move_bar" else f"meas_{rk}",
                bypass_throttle=bypass_throttle,
            )
    elif isinstance(elem, PolylineElement) and rk == "redraw" and ctrl._points:
        _paint_draft_polyline(
            painter,
            ax,
            ctrl._points,
            tx,
            ty,
            canvas_h,
            dpr,
            gc,
            elem.linewidth,
            elem.linestyle,
            elem.marker,
            elem.markersize,
            elem.closed,
            pt_to_px,
        )


def _paint_placement_preview(
    ctrl, painter, ax, figure, st, tx, ty, canvas_h, dpr, default_col, is_dark, pt_to_px
):
    kind = ctrl.mode
    sc = ctrl._sprite_cache
    gc = ghost_color(default_col, 1.0)
    if kind == "hline":
        painter.setPen(
            QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine)
        )
        painter.drawLine(QtCore.QLineF(st.ax_x0, ty, st.ax_x1, ty))
    elif kind == "vline":
        painter.setPen(
            QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine)
        )
        painter.drawLine(QtCore.QLineF(tx, st.ax_y0, tx, st.ax_y1))
    elif kind == "point":
        draw_ghost_marker(painter, tx, ty, "o", 7.0, gc, pt_to_px=pt_to_px)
    elif kind == "text":
        draw_ghost_text_sprite(
            sc,
            painter,
            ax,
            figure,
            dpr,
            tx,
            ty,
            "Note",
            8.0,
            default_col,
            1.0,
            is_dark,
            box_visible=True,
            box_outline=False,
            ha="left",
            va="baseline",
        )
    elif kind.startswith("shape_") and ctrl._points:
        shape_name = kind[6:]
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        if cur_d is None:
            return
        painter.setPen(QtGui.QPen(gc, max(0.8, pt_to_px)))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        if shape_name == "foci_ellipse":
            for fp in ctrl._points:
                qp = data_to_qt(ax, fp[0], fp[1], canvas_h, dpr)
                if qp is not None:
                    draw_ghost_marker(painter, qp[0], qp[1], "+", 5.0, gc, pt_to_px=pt_to_px)
            if len(ctrl._points) == 1:
                qp = data_to_qt(ax, ctrl._points[0][0], ctrl._points[0][1], canvas_h, dpr)
                if qp is not None:
                    painter.drawLine(QtCore.QLineF(qp[0], qp[1], tx, ty))
            elif len(ctrl._points) == 2:
                tmp = ShapeElement(ax, "foci_ellipse", ctrl._points[0], ctrl._points[1], cur_d)
                qpts = [data_to_qt(ax, p[0], p[1], canvas_h, dpr) for p in tmp._perimeter_points(65)]
                if all(p is not None for p in qpts):
                    painter.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in qpts]))
        elif shape_name == "triangle":
            qpts = [data_to_qt(ax, v[0], v[1], canvas_h, dpr) for v in ctrl._points]
            qpts = [p for p in qpts if p is not None] + [(tx, ty)]
            if len(qpts) >= 2:
                painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(p[0], p[1]) for p in qpts]))
        else:
            p0 = ctrl._points[0]
            if shape_name == "circle":
                r = max(1e-6, math.hypot(cur_d[0] - p0[0], cur_d[1] - p0[1]))
                p1_eff = (p0[0] + r, p0[1] + r)
                cp = data_to_qt(ax, p0[0], p0[1], canvas_h, dpr)
                if cp is not None:
                    draw_ghost_marker(painter, cp[0], cp[1], "+", 5.0, gc, pt_to_px=pt_to_px)
            elif shape_name == "square":
                h = max(1e-6, max(abs(cur_d[0] - p0[0]), abs(cur_d[1] - p0[1])))
                p1_eff = (p0[0] + h, p0[1] + h)
            else:
                p1_eff = cur_d
            x0, y0, w, h = shape_bounds(shape_name, p0, p1_eff)
            q0 = data_to_qt(ax, x0, y0, canvas_h, dpr)
            q1 = data_to_qt(ax, x0 + w, y0 + h, canvas_h, dpr)
            if q0 is not None and q1 is not None:
                rect = QtCore.QRectF(min(q0[0], q1[0]), min(q0[1], q1[1]), max(1.0, abs(q1[0] - q0[0])), max(1.0, abs(q1[1] - q0[1])))
                if shape_name in ("oval", "circle"):
                    painter.drawEllipse(rect)
                else:
                    painter.drawRect(rect)
    elif kind in ("hspan", "vspan") and ctrl._points:
        p0 = data_to_qt(ax, ctrl._points[0][0], ctrl._points[0][1], canvas_h, dpr)
        if p0 is not None:
            fill = QtGui.QColor(default_col)
            fill.setAlphaF(0.18)
            band = (
                QtCore.QRectF(st.ax_x0, min(p0[1], ty), st.ax_x1 - st.ax_x0, max(1.0, abs(ty - p0[1])))
                if kind == "hspan"
                else QtCore.QRectF(min(p0[0], tx), st.ax_y0, max(1.0, abs(tx - p0[0])), st.ax_y1 - st.ax_y0)
            )
            painter.fillRect(band, fill)
    elif kind == "axline" and ctrl._points:
        pen = QtGui.QPen(gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine)
        _paint_draft_axline(
            painter, ax, ctrl._points[0], tx, ty, st, canvas_h, dpr, pen, gc, pt_to_px
        )
    elif kind == "polyline" and ctrl._points:
        _paint_draft_polyline(
            painter,
            ax,
            ctrl._points,
            tx,
            ty,
            canvas_h,
            dpr,
            gc,
            0.75,
            "-",
            "o",
            4.5,
            False,
            pt_to_px,
        )
    elif kind == "callout" and ctrl._points:
        ap = data_to_qt(ax, ctrl._points[0][0], ctrl._points[0][1], canvas_h, dpr)
        if ap is not None:
            lbl = f"({ctrl._points[0][0]:.3f}, {ctrl._points[0][1]:.3f})"
            sp = sc.get(
                ax,
                figure,
                dpr,
                lbl,
                8.0,
                default_col,
                1.0,
                is_dark,
                box_visible=True,
                box_outline=False,
                ha="left",
                va="baseline",
            )
            if sp is not None:
                box_rect = sp.box_rect_rel_qt.translated(tx, ty)
                tail = clip_segment_to_rect_edge(ap, box_rect)
                if tail is not None:
                    draw_ghost_arrow(
                        painter,
                        ap,
                        tail,
                        gc,
                        0.75,
                        "-|>",
                        pt_to_px=pt_to_px,
                        mutation_scale=8.0,
                        shrink=2.0 * pt_to_px,
                    )
                blit_sprite(painter, sp, tx, ty, dpr)
    elif kind == "measure_d" and ctrl._points:
        cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
        p0 = data_to_qt(ax, ctrl._points[0][0], ctrl._points[0][1], canvas_h, dpr)
        if p0 is not None and cur_d is not None:
            draw_ghost_arrow(painter, (tx, ty), p0, gc, 0.75, "-|>", pt_to_px=pt_to_px, mutation_scale=10.0, shrink=0.0)
            tmp = DiagonalMeasurementElement(ax, ctrl._points[0], cur_d)
            mid = data_to_qt(ax, scale_midpoint(ax, ctrl._points[0][0], cur_d[0], True), scale_midpoint(ax, ctrl._points[0][1], cur_d[1], False), canvas_h, dpr)
            if mid is not None:
                draw_ghost_text_sprite(sc, painter, ax, figure, dpr, mid[0], mid[1] - 8.0 * pt_to_px, tmp.formatted_text(), 8.0, default_col, 1.0, is_dark, ha="center", va="bottom", multialignment="left", fontfamily="monospace")
    elif kind in ("measure_v", "measure_h") and ctrl._points:
        orientation = "vertical" if kind == "measure_v" else "horizontal"
        if len(ctrl._points) == 1:
            ap = data_to_qt(ax, ctrl._points[0][0], ctrl._points[0][1], canvas_h, dpr)
            if ap is not None:
                painter.setPen(
                    QtGui.QPen(
                        gc, max(0.5, 0.75 * pt_to_px), QtCore.Qt.PenStyle.DashLine
                    )
                )
                painter.drawLine(QtCore.QLineF(ap[0], ap[1], tx, ty))
                draw_ghost_marker(
                    painter, ap[0], ap[1], "o", 4.5, gc, pt_to_px=pt_to_px
                )
        else:
            cur_d = qt_to_data(ax, tx, ty, canvas_h, dpr)
            if cur_d is not None:
                bar_d = cur_d[0] if orientation == "vertical" else cur_d[1]
                draw_measurement_preview(
                    sc,
                    painter,
                    ax,
                    figure,
                    orientation,
                    ctrl._points[0],
                    ctrl._points[1],
                    bar_d,
                    canvas_h,
                    dpr,
                    default_col,
                    1.0,
                    gc,
                    is_dark,
                    pt_to_px=pt_to_px,
                )


def paint_tool_preview(
    ctrl,
    painter: QtGui.QPainter,
    figure,
    canvas_size: QtCore.QSize,
    dpr: float,
):
    if ctrl.mode is None or ctrl._canvas is None:
        return
    canvas_h = float(canvas_size.height())
    overlay = getattr(ctrl._canvas, "tool_overlay", None)
    if overlay is None:
        return

    if ctrl.mode == "edit":
        if ctrl._hovered_element is not None:
            is_dark = plot_is_dark(figure, (ctrl._hovered_element.axes,))
            ctrl._hovered_element.paint_highlight(painter, canvas_h, dpr, is_dark)
        return

    if ctrl.mode.startswith("extrema_"):
        ln = ctrl._hovered_line
        if ln is not None and ln.axes is not None:
            st = ScaleTransform.from_axes(ln.axes, canvas_h, dpr)
            if st is not None:
                cache_key = (
                    id(ln),
                    canvas_size.width(),
                    canvas_size.height(),
                    dpr,
                    ln.axes.get_xlim(),
                    ln.axes.get_ylim(),
                )
                cached = getattr(ctrl, "_hovered_line_cache", None)
                if cached is not None and cached[0] == cache_key:
                    poly = cached[1]
                else:
                    try:
                        disp = ln.get_transform().transform(np.asarray(ln.get_xydata(), dtype=np.float64))
                    except (ValueError, TypeError):
                        return
                    if disp.shape[0] < 2:
                        return
                    pts = [
                        QtCore.QPointF(float(x) / dpr, canvas_h - float(y) / dpr)
                        for x, y in disp
                        if math.isfinite(x) and math.isfinite(y)
                    ]
                    if len(pts) < 2:
                        return
                    poly = QtGui.QPolygonF(pts)
                    ctrl._hovered_line_cache = (cache_key, poly)
                is_dark = plot_is_dark(figure, (ln.axes,))
                painter.save()
                painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
                painter.setClipRect(QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0))
                halo = QtGui.QPen(MarkupElement._highlight_halo_color(is_dark), 5.5)
                halo.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
                halo.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
                painter.setPen(halo)
                painter.drawPolyline(poly)
                painter.setPen(MarkupElement._highlight_pen(is_dark, 1.5))
                painter.drawPolyline(poly)
                painter.restore()
        return

    pos = overlay.constrained_pos or overlay.cursor_pos
    if pos is None:
        return
    snap = overlay.snap_result
    tx = snap.x_qt if snap is not None else float(pos.x())
    ty = snap.y_qt if snap is not None else float(pos.y())
    ax = ctrl._anchor_axes or (snap.axes if snap is not None else None)
    if ax is None:
        axes_list = axes_at_point(figure, tx, ty, canvas_h, dpr)
        if not axes_list:
            return
        ax = axes_list[-1]
    st = ScaleTransform.from_axes(ax, canvas_h, dpr)
    if st is None:
        return

    is_dark = plot_is_dark(figure, (ax,))
    default_col = default_markup_color(ax)
    pt_to_px = float(figure.dpi) / (72.0 * max(1e-6, float(dpr)))
    snap_key = (
        (snap.kind, round(snap.x_data, 9), round(snap.y_data, 9))
        if snap is not None
        else None
    )
    bypass_throttle = snap_key != ctrl._last_preview_snap_key
    ctrl._last_preview_snap_key = snap_key

    painter.save()
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
    painter.setClipRect(
        QtCore.QRectF(st.ax_x0, st.ax_y0, st.ax_x1 - st.ax_x0, st.ax_y1 - st.ax_y0)
    )

    if ctrl.mode == "reposition" and ctrl._reposition_target is not None:
        _paint_reposition_preview(
            ctrl,
            painter,
            ax,
            figure,
            st,
            tx,
            ty,
            canvas_h,
            dpr,
            is_dark,
            pt_to_px,
            bypass_throttle,
        )
    else:
        _paint_placement_preview(
            ctrl,
            painter,
            ax,
            figure,
            st,
            tx,
            ty,
            canvas_h,
            dpr,
            default_col,
            is_dark,
            pt_to_px,
        )

    painter.restore()
