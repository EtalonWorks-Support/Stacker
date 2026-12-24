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

"""Rejection and weighted combination of registered frames."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from . import memory
from .stars import mesh_cells, mesh_expand

REJECT_SIGMA = 4.0
SIGNAL_TERM = 0.5
PROTECT_PEAK_SIGMA = 50.0
PROTECT_RADIUS_FWHM = 2.0
SHARPNESS = 0.0
SATURATED_BIT, REPAIRED_BIT, TRAIL_BIT, NO_DATA_BIT = 1, 2, 4, 8  # of the pixel mask
METHODS = ("noise-model", "winsorized", "none")  # the first is the default
_WINSOR_SIGMA = 1.5        # Huber's clamp in winsorized sigma clipping
_WINSOR_CORRECTION = 1.134  # the clamped scatter of a normal sample is this much too small
_WINSOR_TOLERANCE = 5e-4    # the estimate is repeated until the scatter changes by less than this fraction,
_WINSOR_ITERATIONS = 50     # at most this often
_WINSOR_ROUNDS = 5          # rejection passes: each re-estimates from what the last one kept


@dataclass(frozen=True)
class Stack:
    image: np.ndarray      # float32; NaN where no frame covers
    variance: np.ndarray   # float32; the variance of the image, NaN below two frames
    coverage: np.ndarray   # uint16; frames that survived
    weights: np.ndarray    # per frame, summing to 1
    rejected: np.ndarray   # per frame, the fraction of its covered pixels that were rejected
    n_effective: float


def protection_mask(found, shape, peak_sigma: float = PROTECT_PEAK_SIGMA,
                    radius_fwhm: float = PROTECT_RADIUS_FWHM) -> np.ndarray:
    """Where nothing is rejected: within ``radius_fwhm`` median FWHM of each star of the reference frame whose peak
    stands more than ``peak_sigma`` sky noises above the sky, and of each saturated star."""
    mask = np.zeros(shape, bool)
    bright = found.peak - found.sky > peak_sigma * found.sigma
    x_all = np.concatenate([found.x[bright], found.saturated_x])
    y_all = np.concatenate([found.y[bright], found.saturated_y])
    if not x_all.size or not found.fwhm.size:
        return mask
    radius = radius_fwhm * float(np.median(found.fwhm))
    half = int(np.ceil(radius))
    for x, y in zip(x_all, y_all):
        ys = np.arange(max(int(y) - half, 0), min(int(y) + half + 2, shape[0]))
        xs = np.arange(max(int(x) - half, 0), min(int(x) + half + 2, shape[1]))
        mask[np.ix_(ys, xs)] |= (ys[:, None] - y) ** 2 + (xs[None, :] - x) ** 2 <= radius ** 2
    return mask


def combine(stack, *, scales, offsets, sigmas, gain: float, protect: np.ndarray, rejection: str = METHODS[0],
            reject_sigma: float = REJECT_SIGMA, signal_term: float = SIGNAL_TERM, rows_per_strip: int | None = None, sky=None,
            widths=None, sharpness: float = SHARPNESS, rejected_out=None, spare=None):
    """The weighted mean of ``scales[i] * stack[i] + offsets[i]`` over the pixels that survive rejection.

    ``stack`` is (N, H, W), NaN where a frame does not cover; it may be a memory map. ``sigmas`` are the frames' sky
    noises before scaling and ``gain`` the electrons per unit of an unscaled frame. ``rejection`` picks the method:

    - ``noise-model``: a pixel is rejected when it is more than ``reject_sigma`` from the per-pixel median, with
      ``sigma**2 = sky + shot + (signal_term * signal)**2``. Nothing is rejected where ``protect`` is set, and a
      rejected high pixel takes its neighbours with it. With ``widths``, a change of seeing is allowed for on top: a
      frame sharper than the median may stand higher by what its narrower stars gain at the peak, and a broader one
      higher by what its wider wings reach beside them.
    - ``winsorized``: winsorized sigma clipping, the spread of each pixel taken from its own frames; ``signal_term``
      and ``protect`` take no part.
    - ``none``: every covering frame is kept.

    Frames are weighted by the inverse of their sky noise squared. ``sharpness`` from 0 to 1 also weighs each by
    ``widths`` (each frame's star FWHM in pixels) to the power ``-2 * sharpness``; at 1 that is the usual
    ``1 / (noise * width)**2``.

    ``spare``, a boolean (N, H, W) array, marks what rejection leaves in.

    ``rejected_out``, a boolean (N, H, W) array, is filled with what rejection took out of each frame.

    For the rejection test only, each frame's sky is first levelled to the frames' median on a coarse mesh; ``sky`` is
    that pair of meshes from :func:`sky_meshes`, measured from ``stack`` when not given."""
    n, height, width = stack.shape
    rows_per_strip = rows_per_strip or memory.strip_rows(n, width, copies=11 if rejection == "winsorized" else 7)
    scales = np.asarray(scales, np.float32)
    offsets = np.asarray(offsets, np.float32)
    sky_sigma = np.asarray(sigmas, np.float32) * scales
    weight = 1.0 / sky_sigma.astype(np.float64) ** 2
    if sharpness and widths is not None:
        widths = np.asarray(widths, np.float64)
        weight *= (widths / widths.min()) ** (-2 * sharpness)
    weight = weight / weight.sum()  # in double precision: the sums below are the master's pixels

    meshes, reference = sky or sky_meshes(stack, scales, offsets, rows_per_strip)
    sky = float(np.median(reference[::4, ::4]))
    seeing = None
    if rejection == "noise-model" and widths is not None:
        seeing = _Seeing(stack, scales, offsets, meshes, reference, widths, sky_sigma, rows_per_strip)

    image = np.full((height, width), np.nan, np.float32)
    variance = np.full((height, width), np.nan, np.float32)
    coverage = np.zeros((height, width), np.uint16)
    n_rejected, n_covered = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for y0 in range(0, height, rows_per_strip):
        y1 = min(y0 + rows_per_strip, height)
        lo, hi = max(y0 - 1, 0), min(y1 + 1, height)  # one row of halo for the growth of rejected pixels
        values = scales[:, None, None] * stack[:, lo:hi] + offsets[:, None, None]
        levelled = values - (meshes[:, lo:hi] - reference[lo:hi])
        covered = np.isfinite(values)
        if rejection == "noise-model":
            median = _median(levelled, covered)
            signal = np.maximum(median - sky, 0.0)
            limit_common = scales[:, None, None] * signal / gain + (signal_term * signal) ** 2
            deviation = levelled - median
            limit = reject_sigma * np.sqrt(sky_sigma[:, None, None] ** 2 + limit_common)
            high, low = deviation > limit, deviation < -limit
            if seeing is not None:
                seeing.allow(high, deviation - limit, lo, hi)
            out = high | low
            allowed = ~protect[lo:hi]
            high &= allowed
            grown = binary_dilation(high, structure=np.ones((1, 3, 3), bool))
            keep = covered & ~((out | grown) & allowed)
        elif rejection == "winsorized":
            keep = covered & ~_winsorized_outliers(levelled, covered, reject_sigma)
        else:
            keep = covered

        if spare is not None:
            keep = keep | (spare[:, lo:hi] & covered)
        inner = slice(y0 - lo, y0 - lo + (y1 - y0))
        keep, covered = keep[:, inner], covered[:, inner]
        if rejected_out is not None:
            rejected_out[:, y0:y1] = covered & ~keep
        n_covered += covered.sum(axis=(1, 2))
        n_rejected += (covered & ~keep).sum(axis=(1, 2))
        count = keep.sum(axis=0)
        coverage[y0:y1] = count
        # in double precision, a frame at a time so that no second copy of the whole strip is held
        total, squares, summed, level = (np.zeros(count.shape) for _ in range(4))
        for w, part, value, lev in zip(weight, keep, values[:, inner], levelled[:, inner]):
            total += w * part
            squares += w ** 2 * part
            summed += w * np.where(part, value, 0).astype(np.float64)
            level += w * np.where(part, lev, 0).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            image[y0:y1] = summed / total
            mean, spread = level / total, np.zeros(count.shape)
            for w, part, lev in zip(weight, keep, levelled[:, inner]):
                spread += w * np.where(part, lev - mean, 0) ** 2
            variance[y0:y1] = np.where(count >= 2, spread / total / (total ** 2 / squares - 1), np.nan)
    n_effective = float(1.0 / np.sum(weight.astype(np.float64) ** 2))
    return Stack(image, variance, coverage, weight.astype(np.float32), n_rejected / np.maximum(n_covered, 1), n_effective)


class _Seeing:
    """What a change of seeing alone would add to each frame, read off the median of the frames.

    A frame broader than the median is the median blurred to its star width: where that stands above the median, in a
    star's wings, the frame may too. A frame sharper than the median has no such exact form; where the median stands
    above its own blur by the difference of the widths, at a star's peak, it is scaled so that a Gaussian star comes out
    exact. Flat sky and even slopes are the same under a blur, so nothing extra is allowed there."""

    def __init__(self, stack, scales, offsets, meshes, reference, widths, sky_sigma, rows_per_strip: int):
        widths = np.asarray(widths, np.float64)
        middle = float(np.median(widths))
        # the Gaussian that takes the narrower of each frame and the median to the wider, from their widths
        self.blur = np.round(np.sqrt(np.abs(widths ** 2 - middle ** 2) / (8 * np.log(2))) * 4) / 4
        self.broader = widths > middle
        self.factor = np.where(self.broader, 1.0, 2 * (middle / widths) ** 2 - 1)
        self.reach = int(3 * self.blur.max() + 0.5)
        # twice the noise of the median: less than this is not told apart from noise
        self.floor = 2 * 1.25 * float(np.median(sky_sigma)) / np.sqrt(len(widths))
        height = stack.shape[1]
        self.median = np.empty(stack.shape[1:], np.float32)
        for y0 in range(0, height, rows_per_strip):
            part = slice(y0, min(y0 + rows_per_strip, height))
            values = scales[:, None, None] * stack[:, part] + offsets[:, None, None]
            values -= meshes[:, part] - reference[part]
            self.median[part] = _median(values, np.isfinite(values))

    def allow(self, high, over, lo: int, hi: int) -> None:
        """Unmark in ``high`` the pixels of rows ``lo`` to ``hi`` whose excess ``over`` the limit a change of seeing
        explains."""
        top, bottom = max(lo - self.reach, 0), min(hi + self.reach, len(self.median))
        median, inner = self.median[top:bottom], slice(lo - top, hi - top)
        blurred = {}
        for i, (size, broader, factor) in enumerate(zip(self.blur, self.broader, self.factor)):
            if size == 0 or not high[i].any():
                continue
            if size not in blurred:
                blurred[size] = _blur(median, size)[inner]
            gained = blurred[size] - median[inner] if broader else median[inner] - blurred[size]
            high[i] &= over[i] > factor * np.maximum(gained - self.floor, 0)


def _blur(image: np.ndarray, size: float) -> np.ndarray:
    """``image`` under a Gaussian of ``size`` px, taken over its finite pixels only: where no frame covers must not
    stand as a step beside the pixels that one does."""
    valid = np.isfinite(image)
    if valid.all():
        return gaussian_filter(image, size, truncate=3)
    total = gaussian_filter(np.where(valid, image, 0), size, truncate=3)
    weight = gaussian_filter(valid.astype(np.float32), size, truncate=3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / weight


class _Meshes:
    """Each frame's sky, held as its coarse cells: ``meshes[:, rows]`` interpolates them to those rows."""

    def __init__(self, cells: list, shape):
        self.cells, self.shape = cells, shape

    def __getitem__(self, index) -> np.ndarray:
        _, rows = index
        return np.stack([mesh_expand(cells, self.shape, rows) for cells in self.cells]).astype(np.float32, copy=False)


def sky_meshes(stack, scales, offsets, rows_per_strip: int | None = None):
    """Each scaled frame's sky on a coarse mesh, and the median of those: ``values - (mesh - median)`` is a frame
    levelled to the others."""
    rows_per_strip = rows_per_strip or memory.strip_rows(len(stack), stack.shape[2])
    meshes = _Meshes([mesh_cells(scales[i] * stack[i] + offsets[i]) for i in range(len(stack))], stack.shape[1:])
    reference = np.empty(stack.shape[1:], np.float32)
    for y in range(0, stack.shape[1], rows_per_strip):
        reference[y:y + rows_per_strip] = np.median(meshes[:, y:y + rows_per_strip], axis=0)
    return meshes, reference


def levelled_median(stack, scales, offsets, meshes, reference, rows_per_strip: int | None = None) -> np.ndarray:
    """The per-pixel median of the levelled frames."""
    rows_per_strip = rows_per_strip or memory.strip_rows(len(stack), stack.shape[2])
    out = np.empty(stack.shape[1:], np.float32)
    scales, offsets = np.asarray(scales, np.float32), np.asarray(offsets, np.float32)
    for y in range(0, stack.shape[1], rows_per_strip):
        values = scales[:, None, None] * stack[:, y:y + rows_per_strip] + offsets[:, None, None]
        values -= meshes[:, y:y + rows_per_strip] - reference[y:y + rows_per_strip]
        out[y:y + rows_per_strip] = _median(values, np.isfinite(values))
    return out


def pixel_mask(flags: np.ndarray, stack: np.ndarray, coverage: np.ndarray,
               rows_per_strip: int | None = None) -> np.ndarray:
    """The master's flags from the frames' (``flags`` and ``stack`` are (N, H, W), registered, ``stack`` NaN where a
    frame does not cover): saturated in any frame that covers the pixel, repaired in more than half of those, on a
    masked trail in any frame, and no data where ``coverage`` is zero."""
    out = np.zeros(coverage.shape, np.uint8)
    rows_per_strip = rows_per_strip or memory.strip_rows(len(flags), coverage.shape[1])
    for y in range(0, coverage.shape[0], rows_per_strip):
        strip, here = flags[:, y:y + rows_per_strip], np.isfinite(stack[:, y:y + rows_per_strip])
        saturated = (here & (strip & SATURATED_BIT > 0)).any(axis=0)
        repaired = 2 * (here & (strip & REPAIRED_BIT > 0)).sum(axis=0) > here.sum(axis=0)
        out[y:y + rows_per_strip] = (saturated * SATURATED_BIT | repaired * REPAIRED_BIT
                                     | (strip & TRAIL_BIT > 0).any(axis=0) * TRAIL_BIT
                                     | (coverage[y:y + rows_per_strip] == 0) * NO_DATA_BIT)
    return out


def _winsorized_outliers(values: np.ndarray, covered: np.ndarray, sigma: float) -> np.ndarray:
    """Where a value is more than ``sigma`` winsorized standard deviations from the pixel's median, repeated on what is
    left until nothing more goes. A pixel with fewer than three values loses none."""
    n = len(values)
    flat = values.reshape(n, -1)
    kept = covered.reshape(n, -1).copy()
    active = np.arange(flat.shape[1])
    for _ in range(_WINSOR_ROUNDS):
        here = np.where(kept[:, active], flat[:, active], np.nan)
        median, spread = _winsorized(here, kept[:, active])
        out = (np.abs(here - median) > sigma * spread) & (kept[:, active].sum(axis=0) >= 3)
        kept[:, active] &= ~out
        active = active[out.any(axis=0)]  # only a pixel that lost a value can lose another
        if not active.size:
            break
    return covered & ~kept.reshape(values.shape)


def _winsorized(values: np.ndarray, covered: np.ndarray):
    """The median and winsorized standard deviation of each column of ``values`` (N, pixels): the values are clamped to
    the median plus or minus 1.5 of their scatter, again and again until the scatter stops changing."""
    count = covered.sum(axis=0)
    median = _median(values, covered)
    spread = _spread(values, covered, count)
    active = np.arange(values.shape[1])
    clamped = values.copy()
    for _ in range(_WINSOR_ITERATIONS):
        some, mask = clamped[:, active], covered[:, active]
        some = np.clip(some, median[active] - _WINSOR_SIGMA * spread[active],
                       median[active] + _WINSOR_SIGMA * spread[active])
        before = spread[active]
        median[active] = _median(some, mask)
        spread[active] = _WINSOR_CORRECTION * _spread(some, mask, count[active])
        clamped[:, active] = some
        active = active[np.abs(spread[active] - before) > _WINSOR_TOLERANCE * before]
        if not active.size:
            break
    return median, spread


def _spread(values: np.ndarray, covered: np.ndarray, count: np.ndarray) -> np.ndarray:
    """The standard deviation over axis 0 of the covered values."""
    kept = np.where(covered, values, 0.0)
    mean = kept.sum(axis=0) / np.maximum(count, 1)
    squares = np.where(covered, (kept - mean) ** 2, 0.0).sum(axis=0)
    return np.sqrt(squares / np.maximum(count - 1, 1)).astype(np.float32)


def _median(values: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """The per-pixel median over axis 0 of the finite values; NaN where there are none."""
    ordered = np.sort(values, axis=0)  # NaN sorts last
    count = covered.sum(axis=0)
    low = np.take_along_axis(ordered, np.maximum((count - 1) // 2, 0)[None], 0)[0]
    high = np.take_along_axis(ordered, (count // 2)[None], 0)[0] if values.shape[0] > 1 else low
    return (low + high) / 2
