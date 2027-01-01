from __future__ import annotations

import math

from matplotlib.backends.qt_compat import QtCore, QtGui

from .elements import (
    AxLineElement,
    CalloutElement,
    HLineElement,
    MeasurementElement,
    PointElement,
    PolylineElement,
    TextElement,
    VLineElement,
    clip_segment_to_rect_edge,
    data_to_qt,
    default_markup_color,
    format_measurement_text,
    qt_to_data,
    scale_midpoint,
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
    fontsize: float = 7.5,
    box_visible: bool = True,
    box_outline: bool = False,
    box_shape: str = "rounded",
    box_linewidth: float = 0.5,
    decimals: int = 3,
    pct_decimals: int = 2,
    display_mode: str = "both",
    label_text: str = "",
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
            w_color, max(0.5, linewidth * 0.65 * pt_to_px), QtCore.Qt.PenStyle.DotLine
        )
    )
    painter.drawLine(QtCore.QLineF(w_ref[0], w_ref[1], b0[0], b0[1]))
    painter.drawLine(QtCore.QLineF(w_std[0], w_std[1], b1[0], b1[1]))

    # Anchor dots
    draw_ghost_marker(painter, w_ref[0], w_ref[1], "o", 3.5, color, pt_to_px=pt_to_px)
    draw_ghost_marker(painter, w_std[0], w_std[1], "o", 3.5, color, pt_to_px=pt_to_px)

    # Dimension bar & arrowheads (matches Matplotlib mutation_scale=10pt, shrink=0)
    draw_ghost_arrow(
        painter,
        b0,
        b1,
        color,
        linewidth,
        "<->",
        pt_to_px=pt_to_px,
        mutation_scale=10.0,
        shrink=0.0,
    )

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
    )
    ox = 8.0 * pt_to_px if vertical else 0.0
    oy = 0.0 if vertical else -8.0 * pt_to_px
    ha = "left" if vertical else "center"
    va = "center" if vertical else "bottom"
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
        multialignment="left",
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
                8.5,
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
                8.5,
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
                    8.5,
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
            if sp is not None:
                blit_sprite(painter, sp, tp[0], tp[1], dpr)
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
            10.0,
            default_col,
            1.0,
            is_dark,
            box_visible=True,
            box_outline=False,
            ha="left",
            va="baseline",
        )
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
                9.5,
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
                        "->",
                        pt_to_px=pt_to_px,
                        mutation_scale=9.5,
                        shrink=2.0 * pt_to_px,
                    )
                blit_sprite(painter, sp, tx, ty, dpr)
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
