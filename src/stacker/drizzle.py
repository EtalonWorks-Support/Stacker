# Copyright 2026 EtalonWorks LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Drizzle: the frames' own pixels laid onto a finer grid, and the advice on whether that is worth doing.

The combine is the variable-pixel linear reconstruction of Fruchter and Hook (2002, PASP 114, 144), as the STScI
``drizzle`` package implements it. Pixel values keep their level (they are per input pixel, not per output pixel)."""

import numpy as np
from drizzle.resample import Drizzle

from . import register

MAX_SCALE = 3.0
_SAMPLED = 3.0          # px: at this star width or wider a finer grid adds no detail
_UNDER = 2.0            # px: below this the grid is halved, else refined by 1.5
_MIN_FRAMES = 15
_COVERED = 0.75         # of the sub-pixel positions that some frame must take
_SCATTER = 0.2          # of the output weight over its median: the DrizzlePac handbook's limit for an even coverage
_PIXFRACS = (0.6, 0.7, 0.8, 0.9, 1.0)
_PATCH = 128


def _inverse(move: register.Transform) -> register.Transform:
    return register.Transform(np.linalg.inv(move.matrix), 0, 0.0)


def _pixmap(move, shape, scale, offset=(0, 0)) -> np.ndarray:
    """Where each pixel of a frame of ``shape`` (its corner at ``offset``) falls on the output grid."""
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float64)
    x, y = _inverse(move).apply(xx + offset[0], yy + offset[1])
    return np.dstack([(x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5])


def combine(frames, moves, *, weights, shape, scale: float, pixfrac: float):
    """``(image, weight)`` on the grid ``scale`` times finer than the reference grid of ``shape``; NaN where no pixel
    fell. ``frames`` yields ``(image, good)`` for each frame, on the frame's own pixels; ``moves`` are the transforms
    from reference pixels to each frame's."""
    drop = Drizzle(out_shape=(round(shape[0] * scale), round(shape[1] * scale)), fillval="NaN", disable_ctx=True)
    for (image, good), move, weight in zip(frames, moves, weights):
        good = good & np.isfinite(image)
        drop.add_image(np.where(good, image, 0).astype(np.float32), exptime=1.0, pixmap=_pixmap(move, image.shape, scale),
                       weight_map=(float(weight) * good).astype(np.float32), pixfrac=pixfrac,
                       pixel_scale_ratio=1 / scale, in_units="cps")
    out, total = np.asarray(drop.out_img, np.float32), np.asarray(drop.out_wht, np.float32)
    out[total <= 0] = np.nan
    return out, total


def choose_pixfrac(scale: float, moves, shape, weights):
    """``(pixfrac, scatter)``: the smallest drop that still covers the output evenly, measured on a patch in the middle
    of the field, and the scatter of the weight it gives; the scatter is above the limit where even whole pixels do not."""
    size = min(_PATCH, *shape)
    y0, x0 = (shape[0] - size) // 2, (shape[1] - size) // 2
    inner = slice(int(8 * scale), int((size - 8) * scale))
    for pixfrac in _PIXFRACS:
        drop = Drizzle(out_shape=(round(size * scale), round(size * scale)), disable_ctx=True)
        for move, weight in zip(moves, weights):
            u, v = move.apply(x0 + size / 2, y0 + size / 2)
            corner = (int(round(u - size / 2)), int(round(v - size / 2)))  # the frame's pixels over the patch
            where = _pixmap(move, (size, size), 1.0, corner) - (x0, y0)
            drop.add_image(np.zeros((size, size), np.float32), exptime=1.0, pixmap=(where + 0.5) * scale - 0.5,
                           weight_map=np.full((size, size), weight, np.float32), pixfrac=pixfrac,
                           pixel_scale_ratio=1 / scale, in_units="cps")
        total = np.asarray(drop.out_wht)[inner, inner]
        scatter = float(total.std() / np.median(total)) if np.median(total) > 0 else float("inf")
        if scatter <= _SCATTER:
            break
    return pixfrac, scatter


def uneven(weight) -> str | None:
    """A warning when the weight of a drizzled master, over the middle half of it, scatters past the limit."""
    h, w = weight.shape
    middle = weight[h // 4:h - h // 4, w // 4:w - w // 4]
    median = float(np.median(middle))
    scatter = float(middle.std()) / median if median > 0 else float("inf")
    if scatter <= _SCATTER:
        return None
    return (f"the finer grid is covered unevenly (weight scatter {scatter:.2f}, limit {_SCATTER:g}): "
            "use a smaller scale or a larger drop size")


def _dither_covered(scale: float, moves, shape) -> float:
    """The part of the sub-pixel cells, ``ceil(scale)`` to a side, in which some frame's pixel grid sits."""
    n = int(np.ceil(scale))
    where = [move.apply(shape[1] / 2, shape[0] / 2) for move in moves]
    return len({(int((x % 1) * n), int((y % 1) * n)) for x, y in where}) / n ** 2


def advise(fwhm_px: float, moves, shape, weights) -> dict:
    """The scale and drop size worth using for frames whose stars are ``fwhm_px`` wide; scale 1 means do not drizzle."""
    out = {"scale": 1.0, "pixfrac": 1.0, "fwhm_px": round(float(fwhm_px), 2)}
    if fwhm_px >= _SAMPLED:
        return {**out, "reason": f"well sampled: stars {fwhm_px:.1f} px wide, and drizzle adds detail below "
                                 f"{_SAMPLED:g} px"}
    if len(moves) < _MIN_FRAMES:
        return {**out, "reason": f"{len(moves)} frames: fewer than {_MIN_FRAMES} leave the finer grid noisy"}
    scale = 2.0 if fwhm_px < _UNDER else 1.5
    if _dither_covered(scale, moves, shape) < _COVERED:
        return {**out, "reason": "the frames are not dithered by parts of a pixel, so drizzle has nothing to recover"}
    pixfrac, scatter = choose_pixfrac(scale, moves, shape, weights)
    if scatter > _SCATTER:
        return {**out, "reason": f"the frames cover a {scale:g}x grid too unevenly (weight scatter {scatter:.2f})"}
    return {**out, "scale": scale, "pixfrac": pixfrac, "weight_scatter": round(scatter, 3),
            "reason": f"undersampled: stars {fwhm_px:.1f} px wide, {len(moves)} dithered frames"}


def scaled_header(header, scale: float):
    """``header``'s plate solution carried to the grid ``scale`` times finer."""
    out = header.copy()
    for axis in (1, 2):
        out[f"CRPIX{axis}"] = (header[f"CRPIX{axis}"] - 0.5) * scale + 0.5
        for key in (f"CDELT{axis}",):
            if key in out:
                out[key] = header[key] / scale
    for key in list(out):
        parts = key.split("_")
        if parts[0] in ("CD1", "CD2"):
            out[key] = header[key] / scale
        elif len(parts) == 3 and parts[0] in ("A", "B", "AP", "BP"):
            out[key] = header[key] * scale ** (1 - int(parts[1]) - int(parts[2]))
    return out
