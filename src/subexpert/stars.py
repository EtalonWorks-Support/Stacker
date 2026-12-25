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

"""Star detection for registration, flux scaling and the astrometric fit."""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

_MAD_TO_SIGMA = 1.4826
DETECT_SIGMA = 5.0
SATURATED = 0.9
_MIN_AREA = 9
_MAX_STARS = 2000
_APERTURE_FWHM = 1.5
_NARROW = 0.5


@dataclass(frozen=True)
class Stars:
    """Unsaturated stars of one frame, brightest first; ``sky`` and ``sigma`` are the frame's sky level and noise.
    Saturated stars are only located, in ``saturated_x`` and ``saturated_y``: they take no part in registration or flux
    scaling, but they are stars to protect from rejection."""
    x: np.ndarray
    y: np.ndarray
    flux: np.ndarray
    peak: np.ndarray
    fwhm: np.ndarray
    sky: float
    sigma: float
    saturated_x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    saturated_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ecc: np.ndarray = field(default_factory=lambda: np.zeros(0))  # eccentricity, sqrt(1 - (minor / major) ** 2)
    angle: np.ndarray = field(default_factory=lambda: np.zeros(0))  # of the long axis, degrees from +x towards +y


def sky_level(image: np.ndarray) -> tuple[float, float]:
    """The median and the robust standard deviation of the finite pixels (every 4th in each axis)."""
    sample = image[::4, ::4]
    sample = sample[np.isfinite(sample)]
    median = float(np.median(sample))
    return median, float(_MAD_TO_SIGMA * np.median(np.abs(sample - median)))


def mesh_background(image: np.ndarray, size: int = 256) -> np.ndarray:
    """The median of each ``size`` px cell, interpolated back to the image; NaN pixels are ignored."""
    return mesh_expand(mesh_cells(image, size), image.shape)


def mesh_cells(image: np.ndarray, size: int = 256) -> np.ndarray:
    """The coarse cells behind :func:`mesh_background`."""
    ny, nx = max(round(image.shape[0] / size), 1), max(round(image.shape[1] / size), 1)
    ye = np.linspace(0, image.shape[0], ny + 1).astype(int)
    xe = np.linspace(0, image.shape[1], nx + 1).astype(int)
    cells = np.full((ny, nx), np.nan, np.float32)
    for j in range(ny):
        for i in range(nx):
            values = image[ye[j]:ye[j + 1]:4, xe[i]:xe[i + 1]:4]
            values = values[np.isfinite(values)]
            if values.size:
                cells[j, i] = np.median(values)
    cells[~np.isfinite(cells)] = np.nanmedian(cells)
    if min(ny, nx) >= 3:  # a lone bright cell (a galaxy) must not stand out; the end cells keep their own value
        cells[1:-1, 1:-1] = ndimage.median_filter(cells, 3)[1:-1, 1:-1]
    return cells


def mesh_expand(cells: np.ndarray, shape, rows: slice = slice(None)) -> np.ndarray:
    """``cells`` interpolated to the ``rows`` of an image of ``shape``."""
    return _spread(_spread(cells, shape[1], 1), shape[0], 0, rows)


def _spread(cells: np.ndarray, n: int, axis: int, part: slice = slice(None)) -> np.ndarray:
    """Linear interpolation of cell-centre values to ``n`` pixels (or their ``part``) along ``axis``, extrapolated past
    the end cells."""
    m = cells.shape[axis]
    if m == 1:
        return np.repeat(cells, len(range(n)[part]), axis=axis)
    position = (np.arange(n, dtype=np.float32)[part] + 0.5) * m / n - 0.5
    j = np.clip(np.floor(position).astype(int), 0, m - 2)
    f = (position - j).astype(np.float32).reshape((-1, 1) if axis == 0 else (1, -1))
    return np.take(cells, j, axis) * (1 - f) + np.take(cells, j + 1, axis) * f


def resolved(found: Stars) -> Stars:
    """Without the detections far narrower than the frame's stars: hot pixels and cosmic rays."""
    keep = found.fwhm >= _NARROW * np.median(found.fwhm) if found.fwhm.size else np.zeros(0, bool)
    return replace(found, **{n: getattr(found, n)[keep] for n in ("x", "y", "flux", "peak", "fwhm", "ecc", "angle")
                             if getattr(found, n).size})


def detect(image: np.ndarray, max_stars: int = _MAX_STARS) -> Stars:
    """Connected regions of the smoothed image above ``DETECT_SIGMA``, measured on the sky-subtracted image."""
    finite = np.isfinite(image)
    sky, sigma = sky_level(image)
    residual = np.where(finite, image - mesh_background(image), 0.0).astype(np.float32)
    smooth = ndimage.gaussian_filter(residual, 1.5)
    noise = sky_level(smooth)[1]
    labels, n = ndimage.label(smooth > DETECT_SIGMA * noise)
    rows = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        member = labels[box] == index
        area = int(member.sum())
        if area < _MIN_AREA:
            continue
        values = np.where(member, smooth[box], 0.0)
        iy, ix = np.unravel_index(np.argmax(values), values.shape)
        rows.append((float(values[iy, ix]), box[0].start + iy, box[1].start + ix, area))
    rows.sort(reverse=True)
    measured = [m for m in (_measure(image, residual, finite, y, x, area) for _, y, x, area in rows[:max_stars]) if m]
    out = sorted((m for m in measured if m[3] < SATURATED and m[2] > 0), key=lambda m: -m[2])
    x, y, flux, peak, fwhm, ecc, angle = np.array(out, float).reshape(-1, 7).T
    width = float(np.median([m[4] for m in out])) if out else 0.0
    saturated = np.array([(m[0], m[1]) for m in measured
                          if m[3] >= SATURATED and m[4] >= _NARROW * width], float).reshape(-1, 2).T
    return Stars(x, y, flux, peak, fwhm, sky=sky, sigma=sigma, ecc=ecc, angle=angle, saturated_x=saturated[0],
                 saturated_y=saturated[1])


def width_of(star: np.ndarray) -> float:
    """The width ``detect`` would give a noise-free star at the middle of ``star``, a square at least 45 px across."""
    centre = star.shape[0] // 2
    area = int((star > 0.1 * star.max()).sum())
    return _measure(star, star, np.ones(star.shape, bool), centre, centre, area)[4]


def _measure(image, residual, finite, y0, x0, area):
    """``(x, y, flux, peak, fwhm, eccentricity, angle)`` by Gaussian-weighted moments, or None for a clipped source."""
    half = int(np.clip(np.sqrt(area), 6, 20))
    x, y, width = float(x0), float(y0), half / 2.5  # width: the weighting Gaussian's sigma
    for _ in range(4):
        ix, iy = int(round(x)), int(round(y))
        box = (slice(iy - half, iy + half + 1), slice(ix - half, ix + half + 1))
        if iy - half < 0 or ix - half < 0 or iy + half >= image.shape[0] or ix + half >= image.shape[1]:
            return None
        if not finite[box].all():
            return None
        yy, xx = np.mgrid[box[0], box[1]]
        data = residual[box]
        weighted = data * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width ** 2))
        total = weighted.sum()
        if total <= 0:
            return None
        x += 2 * float((weighted * (xx - x)).sum() / total)
        y += 2 * float((weighted * (yy - y)).sum() / total)
        second = float((weighted * ((xx - x) ** 2 + (yy - y) ** 2)).sum() / total) / 2
        # the moment of a Gaussian source under a Gaussian weight is 1 / (1/source + 1/weight)
        source = 1.0 / max(1.0 / max(second, 0.25) - 1.0 / width ** 2, 1.0 / half ** 2)
        width = float(np.clip(np.sqrt(source), 0.8, half / 2.0))
        if abs(x - x0) > half or abs(y - y0) > half:
            return None
    fwhm = 2.3548 * width
    radius = min(_APERTURE_FWHM * fwhm, half)
    flux = float(data[(xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2].sum())
    return (x, y, flux, float(image[box].max()), fwhm, *_shape(weighted, total, xx - x, yy - y, width))


def _shape(weighted, total, dx, dy, width) -> tuple[float, float]:
    """Eccentricity and the long axis's angle from the second moments under the Gaussian weight of sigma ``width``, with the weight taken out again; NaN where
    that leaves no ellipse (both NaN)."""
    cross = (weighted * dx * dy).sum()
    seen = np.array([[(weighted * dx ** 2).sum(), cross], [cross, (weighted * dy ** 2).sum()]]) / total
    try:
        (short, long), axes = np.linalg.eigh(np.linalg.inv(np.linalg.inv(seen) - np.eye(2) / width ** 2))
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    if short <= 0:
        return np.nan, np.nan
    return float(np.sqrt(1 - short / long)), float(np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) % 180)
