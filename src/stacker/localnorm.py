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

"""Local normalization: each frame's sky brought to a reference frame's by a smooth surface.

The surface is fitted to the difference between the frame and the reference, not to the frame's own background: what
both hold, stars and nebulae alike, cancels before the fit, so it cannot be taken for sky. Fitting differences and
taking off a low-order surface is also what Montage does between the images of a mosaic (Katz, Berriman and Mann,
https://arxiv.org/abs/1011.5294). The flux scale stays one number per frame."""

from dataclasses import dataclass

import numpy as np

METHODS = ("off", "plane", "quadratic")
_TERMS = {"plane": 3, "quadratic": 6}
# how far the fitted cells must reach across the frame, along each axis, to hold a surface of so many terms (the whole
# axis is 2): a surface held to a narrow strip is wild beyond it
_SPAN = {6: 1.0, 3: 0.25}
_CELL = 256             # px, the cells whose medians the surface is fitted to
_REFERENCE_FRAMES = 20  # at most this many frames make the reference
_FEW = 3                # a night with fewer frames does not make the reference while another has this many
_CLIP = 3.0
_ROWS = 256


@dataclass
class Normalised:
    reference: list      # indices of the frames the reference was made of
    coefficients: list   # of each frame's surface, as surface() reads them


def reference_frames(nights, noise) -> list:
    """The frames the others are brought to: the quietest of the quietest night, where the sky is darkest and its
    gradient smallest. ``noise`` is each frame's sky noise on the common flux scale."""
    by_night: dict = {}
    for i, night in enumerate(nights):
        by_night.setdefault(night, []).append(i)
    full = [members for members in by_night.values() if len(members) >= _FEW] or list(by_night.values())
    cleanest = min(full, key=lambda members: float(np.median([noise[i] for i in members])))
    return sorted(cleanest, key=lambda i: noise[i])[:_REFERENCE_FRAMES]


def _terms(x, y, n: int) -> list:
    return [np.ones_like(x), x, y, x * x, x * y, y * y][:n]


def surface(coefficients, xx, yy, shape) -> np.ndarray:
    """A frame's surface at the pixels ``xx``, ``yy`` of the reference grid of ``shape``."""
    x, y = 2 * xx / (shape[1] - 1) - 1, 2 * yy / (shape[0] - 1) - 1
    return sum(c * term for c, term in zip(coefficients, _terms(x, y, len(coefficients)))).astype(np.float32)


def _cells(difference: np.ndarray, protect: np.ndarray, cell: int):
    """Middle and median of each cell of ``difference`` with data in a quarter of it or more."""
    ny, nx = max(round(difference.shape[0] / cell), 1), max(round(difference.shape[1] / cell), 1)
    ye = np.linspace(0, difference.shape[0], ny + 1).astype(int)
    xe = np.linspace(0, difference.shape[1], nx + 1).astype(int)
    out = []
    for j in range(ny):
        for i in range(nx):
            part = slice(ye[j], ye[j + 1]), slice(xe[i], xe[i + 1])
            values = difference[part]
            usable = np.isfinite(values) & ~protect[part]
            if usable.sum() >= 0.25 * values.size:
                rows, columns = np.nonzero(usable)
                out.append((xe[i] + columns.mean(), ye[j] + rows.mean(), np.median(values[usable])))
    return np.array(out, np.float64).reshape(-1, 3).T


def _fit(difference, protect, method: str) -> np.ndarray:
    """The surface's coefficients, by least squares over the cells without those that stand off it. A surface of fewer
    terms where the cells are too few, or lie too close together, to hold the one asked for: down to the difference's
    median alone."""
    cell = int(np.clip(min(difference.shape) // 8, 16, _CELL))
    x, y, value = _cells(difference, protect, cell)
    out = np.zeros(_TERMS[method])
    x, y = 2 * x / (difference.shape[1] - 1) - 1, 2 * y / (difference.shape[0] - 1) - 1
    reach = min(np.ptp(x), np.ptp(y)) if value.size else 0.0
    n = next((n for n, span in _SPAN.items() if n <= out.size and value.size >= 2 * n and reach >= span), None)
    if n is None:
        out[0] = np.median(value) if value.size else 0.0
        return out
    design = np.stack(_terms(x, y, n), axis=1)
    keep = np.ones(value.size, bool)
    for _ in range(5):
        out[:n] = np.linalg.lstsq(design[keep], value[keep], rcond=None)[0]
        rest = value - design @ out[:n]
        spread = 1.4826 * np.median(np.abs(rest[keep]))
        again = np.abs(rest) <= _CLIP * spread
        if again.sum() < 2 * n or np.array_equal(again, keep):
            break
        keep = again
    return out


def normalise(stack, scales, offsets, nights, sigmas, *, method: str, protect: np.ndarray) -> Normalised | None:
    """Take from each registered frame of ``stack`` (N, H, W), in place, the surface that brings
    ``scales[i] * stack[i] + offsets[i]`` to the reference. ``nights`` and ``sigmas`` are each frame's night and sky
    noise before scaling; ``protect`` marks the bright stars, which take no part in the fit. None for method ``off``."""
    if method == "off":
        return None
    n, height, width = stack.shape
    chosen = reference_frames(nights, [s * k for s, k in zip(sigmas, scales)])
    total, count = np.zeros((height, width)), np.zeros((height, width), np.uint16)
    for i in chosen:
        values = np.float32(scales[i]) * stack[i] + np.float32(offsets[i])
        finite = np.isfinite(values)
        total += np.where(finite, values, 0)
        count += finite
    with np.errstate(invalid="ignore", divide="ignore"):
        reference = (total / count).astype(np.float32)
    del total, count
    # every surface is fitted before any frame is changed: the reference frames are among them
    coefficients = [_fit(np.float32(scales[i]) * stack[i] + np.float32(offsets[i]) - reference, protect, method)
                    for i in range(n)]
    for i in range(n):
        for y0 in range(0, height, _ROWS):
            yy, xx = np.mgrid[y0:min(y0 + _ROWS, height), 0:width].astype(np.float64)
            stack[i, y0:y0 + yy.shape[0]] -= surface(coefficients[i], xx, yy, (height, width)) / np.float32(scales[i])
    return Normalised(chosen, coefficients)
