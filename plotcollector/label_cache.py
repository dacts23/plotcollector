from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import time

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.qt_compat import QtCore, QtGui
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform

from .elements import build_label_bbox


@dataclass(frozen=True)
class _LabelSprite:
    image: QtGui.QImage
    anchor_dx_qt: float
    anchor_dy_qt: float
    box_rect_rel_qt: QtCore.QRectF


class _MplLabelSpriteCache:
    _MAX_ENTRIES = 16
    _BASE_W = 512
    _BASE_H = 160
    _MAX_W = 2048
    _MAX_H = 1024
    _THROTTLE_S = 0.033

    def __init__(self, on_flush=None, parent=None):
        self._cache: OrderedDict[tuple, _LabelSprite] = OrderedDict()
        self._renderer: RendererAgg | None = None
        self._renderer_dpi: float = 0.0
        self._r_w: int = self._BASE_W
        self._r_h: int = self._BASE_H
        self._dirty_slice: tuple[int, int, int, int] | None = None
        self._last_render_t: float = 0.0
        self._last_throttle_sprite: dict[str, _LabelSprite] = {}
        self._flush_timer = QtCore.QTimer(parent)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(35)
        if on_flush is not None:
            self._flush_timer.timeout.connect(on_flush)

    def clear_throttle(self):
        self._flush_timer.stop()
        self._last_throttle_sprite.clear()
        if self._r_w > self._BASE_W or self._r_h > self._BASE_H:
            self._r_w = self._BASE_W
            self._r_h = self._BASE_H
            self._renderer = None
            self._renderer_dpi = 0.0
            self._dirty_slice = None

    def clear(self):
        self.clear_throttle()
        self._cache.clear()
        self._renderer = None
        self._renderer_dpi = 0.0
        self._dirty_slice = None

    def _ensure_renderer(self, dpi: float, w: int | None = None, h: int | None = None) -> RendererAgg:
        tw = w if w is not None else self._r_w
        th = h if h is not None else self._r_h
        if self._renderer is None or abs(self._renderer_dpi - dpi) > 1e-3 or self._r_w != tw or self._r_h != th:
            self._r_w = tw
            self._r_h = th
            self._renderer_dpi = dpi
            self._renderer = RendererAgg(tw, th, dpi)
            self._dirty_slice = None
        return self._renderer

    def get(
        self,
        ax,
        figure,
        dpr: float,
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
    ) -> _LabelSprite | None:
        if not text:
            return None
        dpi = float(figure.dpi)
        key = (
            text,
            round(float(fontsize), 2),
            str(color),
            round(float(alpha), 2),
            bool(box_visible),
            bool(box_outline),
            str(box_shape),
            round(float(box_linewidth), 2),
            bool(is_dark),
            ha,
            va,
            multialignment,
            fontfamily,
            round(float(rotation), 2),
            round(dpi, 2),
            round(float(dpr), 3),
        )
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            if throttle_key is not None:
                self._last_throttle_sprite[throttle_key] = hit
            return hit

        now = time.monotonic()
        if (
            throttle_key is not None
            and not bypass_throttle
            and throttle_key in self._last_throttle_sprite
            and (now - self._last_render_t) < self._THROTTLE_S
        ):
            if not self._flush_timer.isActive():
                self._flush_timer.start()
            return self._last_throttle_sprite[throttle_key]

        sprite = self._render(
            ax, figure, dpr, dpi, text, fontsize, color, alpha, box_visible, box_outline, box_shape, box_linewidth, ha, va, multialignment, fontfamily, rotation
        )
        if sprite is None:
            return None
        self._last_render_t = now
        self._cache[key] = sprite
        self._cache.move_to_end(key)
        while len(self._cache) > self._MAX_ENTRIES:
            self._cache.popitem(last=False)
        if throttle_key is not None:
            self._last_throttle_sprite[throttle_key] = sprite
        return sprite

    def _render(
        self,
        ax,
        figure,
        dpr: float,
        dpi: float,
        text: str,
        fontsize: float,
        color: str,
        alpha: float,
        box_visible: bool,
        box_outline: bool,
        box_shape: str,
        box_linewidth: float,
        ha: str,
        va: str,
        multialignment: str,
        fontfamily: str | None = None,
        rotation: float = 0.0,
    ) -> _LabelSprite | None:
        bbox = build_label_bbox(ax, alpha, outline=box_outline, shape=box_shape, linewidth=box_linewidth) if box_visible else None
        for _attempt in range(2):
            r = self._ensure_renderer(dpi)
            w, h = self._r_w, self._r_h
            buf = np.asarray(r.buffer_rgba())
            if self._dirty_slice is not None:
                dr0, dr1, dc0, dc1 = self._dirty_slice
                buf[dr0:dr1, dc0:dc1] = 0
                self._dirty_slice = None
            else:
                r.clear()

            ax_px = w * 0.5
            ay_px = h * 0.5
            artist = Text(
                ax_px,
                ay_px,
                text,
                color=color,
                fontsize=fontsize,
                alpha=alpha,
                ha=ha,
                va=va,
                multialignment=multialignment,
                rotation=rotation,
                bbox=bbox,
                **({"fontfamily": fontfamily} if fontfamily is not None else {}),
            )
            artist.set_figure(figure)
            artist.set_transform(IdentityTransform())
            try:
                artist.draw(r)
            except ValueError:
                # Guard half-typed invalid $...$ mathtext without mutating escaped \$ sequences.
                r.clear()
                artist.set_parse_math(False)
                artist.draw(r)

            patch = artist.get_bbox_patch()
            bb = (patch if patch is not None else artist).get_window_extent(r)
            if bb.width <= 0 or bb.height <= 0:
                return None
            need_w = (bb.x0 <= 2 or bb.x1 >= w - 2) and w < self._MAX_W
            need_h = (bb.y0 <= 2 or bb.y1 >= h - 2) and h < self._MAX_H
            if need_w or need_h:
                new_w = min(self._MAX_W, max(w * 2, int(math.ceil(bb.width)) + 64)) if need_w else w
                new_h = min(self._MAX_H, max(h * 2, int(math.ceil(bb.height)) + 64)) if need_h else h
                if new_w != w or new_h != h:
                    self._ensure_renderer(dpi, new_w, new_h)
                    continue

            pad_px = max(2, int(math.ceil(0.5 * box_linewidth * dpi / 72.0)) + 1)
            col0 = max(0, int(math.floor(bb.x0)) - pad_px)
            col1 = min(w, int(math.ceil(bb.x1)) + pad_px)
            row0 = max(0, h - int(math.ceil(bb.y1)) - pad_px)
            row1 = min(h, h - int(math.floor(bb.y0)) + pad_px)
            if col1 <= col0 or row1 <= row0:
                return None

            self._dirty_slice = (row0, row1, col0, col1)
            crop = np.ascontiguousarray(buf[row0:row1, col0:col1])
            ch, cw = crop.shape[:2]
            qimg = QtGui.QImage(crop.data, cw, ch, cw * 4, QtGui.QImage.Format.Format_RGBA8888).copy()
            qimg.setDevicePixelRatio(dpr)

            anchor_dx_qt = (col0 - ax_px) / dpr
            anchor_dy_qt = (row0 - (h - ay_px)) / dpr
            box_rect_rel_qt = QtCore.QRectF(
                (float(bb.x0) - ax_px) / dpr,
                (ay_px - float(bb.y1)) / dpr,
                (float(bb.x1) - float(bb.x0)) / dpr,
                (float(bb.y1) - float(bb.y0)) / dpr,
            )
            return _LabelSprite(
                image=qimg,
                anchor_dx_qt=anchor_dx_qt,
                anchor_dy_qt=anchor_dy_qt,
                box_rect_rel_qt=box_rect_rel_qt,
            )
        return None
