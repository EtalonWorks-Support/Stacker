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

"""Point spread functions measured from a master's stars, and the kernels that turn one into another.

A kernel here is never negative and sums to 1, so every pixel it makes is a weighted mean of the pixels around it: it
can only blur, cannot ring, and keeps flux. It is fitted on the pixel grid by non-negative least squares with a
smoothness penalty. Common-resolution convolution kernels are discussed by Aniano et al. (2011, PASP 123, 1218)."""

import math

import numpy as np
from scipy import linalg, ndimage, optimize

from . import stars

_FWHM = 2 * math.sqrt(2 * math.log(2))      # of a Gaussian of sigma 1
_PEAK_SIGMA = 20.0      # a star must stand this many sky sigma high to shape the PSF
_PEAK_MAX = 0.8         # and stay under this part of full scale
_WIDTHS = (0.75, 1.35)  # of the frame's median width: what is taken for a star
_RING = 6               # px: the sky is taken from the outermost ring of a star's cutout
_LADDER = (0.3, 0.1, 0.03, 0.01, 0.003)     # smoothness penalties tried, strongest first
_SLACK = 1.1            # the strongest penalty whose misfit is within this of the best is taken
_FLOOR = 0.003          # of the peak: below it the fit's weight stops growing


def _disk(half: int, radius: float):
    """Offsets ``(dy, dx)`` within ``radius`` of the middle of a ``(2 half + 1)`` square."""
    dy, dx = np.mgrid[-half:half + 1, -half:half + 1]
    inside = dy ** 2 + dx ** 2 <= radius ** 2
    return dy[inside], dx[inside]


def candidates(found: stars.Stars, shape, half: int, marked: np.ndarray | None) -> np.ndarray:
    """Which of ``found`` can shape a PSF: bright, unsaturated, of a star's width, alone and whole."""
    if not len(found.x):
        return np.zeros(0, bool)
    width = float(np.median(found.fwhm))
    height = found.peak - found.sky
    good = (height > _PEAK_SIGMA * found.sigma) & (found.peak < _PEAK_MAX)
    good &= (found.fwhm > _WIDTHS[0] * width) & (found.fwhm < _WIDTHS[1] * width)
    good &= (found.x >= half + 2) & (found.x < shape[1] - half - 3) & (found.y >= half + 2) & (found.y < shape[0] - half - 3)
    all_x, all_y = np.append(found.x, found.saturated_x), np.append(found.y, found.saturated_y)
    all_flux = np.append(found.flux, np.full(found.saturated_x.shape, np.inf))
    for i in np.flatnonzero(good):
        distance = np.hypot(all_x - found.x[i], all_y - found.y[i])
        distance[i] = np.inf
        if np.any((distance < 3 * width) & (all_flux > 0.05 * found.flux[i])):
            good[i] = False
        elif marked is not None:
            x, y, near = int(round(found.x[i])), int(round(found.y[i])), int(2 * width)
            if marked[max(y - near, 0):y + near + 1, max(x - near, 0):x + near + 1].any():
                good[i] = False
    return good


def _sky(values: np.ndarray) -> float:
    """The mean without what stands 3 robust sigma from the median: a neighbour's leftover light. Unlike a mean with one
    end cut off, it does not lean with the noise, so sharp and blurred images are levelled alike."""
    middle = np.median(values)
    spread = 1.4826 * np.median(np.abs(values - middle))
    return float(values[np.abs(values - middle) <= 3 * spread].mean())


def cutouts(image: np.ndarray, found: stars.Stars, chosen: np.ndarray, half: int, width: float):
    """Each chosen star, by its index in ``found``, centred on a ``(2 half + 1)`` square, sky taken off, neighbours NaN, unit flux in the middle.
    ``width`` is the star width the neighbours are masked for: one for every image compared, so that they are all
    masked alike. Returns the cutouts and which of ``chosen`` gave one: a star with no data too near gives none."""
    all_x, all_y = np.append(found.x, found.saturated_x), np.append(found.y, found.saturated_y)
    all_flux = np.append(found.flux, np.full(found.saturated_x.shape, np.inf))
    margin = half + 3
    yy, xx = np.mgrid[-margin:margin + 1, -margin:margin + 1]
    ring = (np.hypot(yy, xx) > half - _RING) & (np.hypot(yy, xx) <= half + 2)
    middle = np.hypot(yy, xx)[3:-3, 3:-3] <= 2 * width
    out, used = [], []
    for i in chosen:
        x, y = float(found.x[i]), float(found.y[i])
        ix, iy = int(round(x)), int(round(y))
        if ix < margin or iy < margin or ix + margin >= image.shape[1] or iy + margin >= image.shape[0]:
            continue
        cut = image[iy - margin:iy + margin + 1, ix - margin:ix + margin + 1].astype(np.float64)
        bad = ~np.isfinite(cut)
        if bad[3:-3, 3:-3][middle].any() or bad.mean() > 0.2:
            continue
        for j in np.flatnonzero((np.abs(all_x - x) < 2 * half) & (np.abs(all_y - y) < 2 * half)):
            if j != i:      # the brighter the neighbour, the further its light reaches
                reach = width * (1 + float(np.clip(np.log10(max(all_flux[j] / found.flux[i], 1e-3) * 20), 0, 2.5)))
                bad |= np.hypot(xx - (all_x[j] - ix), yy - (all_y[j] - iy)) < reach
        sky = cut[ring & ~bad]
        if sky.size < 50:
            continue
        level = _sky(sky)
        moved = ndimage.shift(np.where(bad, 0.0, cut - level), (iy - y, ix - x), order=3)[3:-3, 3:-3]
        gone = ndimage.shift(bad.astype(np.float64), (iy - y, ix - x), order=1)[3:-3, 3:-3] > 0.01
        moved[gone] = np.nan
        flux = np.nansum(moved[middle])
        if not flux > 0 or gone[middle].mean() > 0.05:
            continue
        out.append(np.float32(moved / flux))
        used.append(i)
    shape = (0, 2 * half + 1, 2 * half + 1)
    return (np.stack(out) if out else np.zeros(shape, np.float32)), np.array(used, int)


def stack_cutouts(cut: np.ndarray) -> np.ndarray:
    """The PSF of ``cut`` (stars, rows, columns): each pixel's median over the stars, which light from a neighbour that
    only some of them have does not move."""
    psf = np.zeros(cut.shape[1:])
    for row in range(cut.shape[1]):     # by rows, to hold one row's sort at a time
        values = cut[:, row]
        any_star = np.isfinite(values).any(axis=0)
        psf[row, any_star] = np.nanmedian(values[:, any_star], axis=0)
    half = psf.shape[0] // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    psf[np.hypot(yy, xx) > half] = 0
    total = psf.sum()
    return psf / total if total > 0 else psf


def covariance(psf: np.ndarray) -> np.ndarray:
    """The 2 x 2 covariance, in (x, y), of the elliptical Gaussian that best weights ``psf``'s own second moments
    (adaptive moments, Hirata and Seljak 2003, MNRAS 343, 459)."""
    half = psf.shape[0] // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    cov = np.eye(2) * 6.0
    for _ in range(100):
        inverse = np.linalg.inv(cov)
        weighted = psf * np.exp(-0.5 * (inverse[0, 0] * xx ** 2 + 2 * inverse[0, 1] * xx * yy + inverse[1, 1] * yy ** 2))
        total = weighted.sum()
        dx, dy = xx - (weighted * xx).sum() / total, yy - (weighted * yy).sum() / total
        cross = (weighted * dx * dy).sum()
        new = 2 * np.array([[(weighted * dx ** 2).sum(), cross], [cross, (weighted * dy ** 2).sum()]]) / total
        if not (total > 0 and new[0, 0] > 0 and new[1, 1] > 0 and np.linalg.det(new) > 0):
            break
        done = np.allclose(new, cov, rtol=1e-5)
        cov = new
        if done:
            break
    return cov


def width(cov: np.ndarray) -> float:
    """The full width at half maximum, the geometric mean of the two axes."""
    return float(_FWHM * np.linalg.det(cov) ** 0.25)


def ellipticity(cov: np.ndarray) -> np.ndarray:
    """The distortion ``(e1, e2)``: ``(a^2 - b^2) / (a^2 + b^2)`` turned by twice the long axis's angle."""
    total = cov[0, 0] + cov[1, 1]
    return np.array([(cov[0, 0] - cov[1, 1]) / total, 2 * cov[0, 1] / total])


def enclosing_radius(psf: np.ndarray, fraction: float, outer: float) -> float:
    """The radius holding ``fraction`` of the flux within ``outer`` px."""
    half = psf.shape[0] // 2
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    radius = np.hypot(xx, yy).ravel()
    order = np.argsort(radius, kind="stable")
    radius, total = radius[order], np.cumsum(psf.ravel()[order])
    inside = radius <= outer
    return float(np.interp(fraction * total[inside][-1], np.maximum.accumulate(total[inside]), radius[inside]))


def common_covariance(target: np.ndarray, others: list) -> np.ndarray:
    """The least covariance to add to ``target``'s so that no other one is wider than it in any direction."""
    wide = target.copy()
    for cov in others:
        values, axes = np.linalg.eigh(cov - wide)
        wide = wide + (axes * np.maximum(values, 0)) @ axes.T
    return wide - target


def gaussian(cov: np.ndarray, half: int) -> np.ndarray:
    """A unit-sum Gaussian of covariance ``cov`` (x, y) on a ``(2 half + 1)`` square."""
    inverse = np.linalg.inv(cov)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    out = np.exp(-0.5 * (inverse[0, 0] * xx ** 2 + 2 * inverse[0, 1] * xx * yy + inverse[1, 1] * yy ** 2))
    return out / out.sum()


def solve(source: np.ndarray, target: np.ndarray, radius: int, penalties=_LADDER):
    """``(kernel, penalty)``: the kernel of ``(2 radius + 1)`` px, never negative and of sum 1, that brings ``source``
    closest to ``target``. Both are PSFs of one size, at least ``2 radius`` px larger than the kernel."""
    half = source.shape[0] // 2
    fit = half - radius
    fy, fx = _disk(fit, fit)
    ky, kx = _disk(radius, radius)
    design = source[half + fy[:, None] - ky[None, :], half + fx[:, None] - kx[None, :]].astype(np.float64)
    wanted = target[half + fy, half + fx].astype(np.float64)
    weight = 1.0 / np.sqrt(np.clip(wanted / wanted.max(), 0, None) + _FLOOR)
    n = ky.size
    offset = np.full(fy.size, wanted.max() * 1e-2)          # a level left in either cutout's sky is not the kernel's
    weighted = np.column_stack([design * weight[:, None], offset * weight, -offset * weight])
    normal = weighted.T @ weighted
    right = weighted.T @ (wanted * weight)
    scale = float(np.mean(np.diag(normal)[:n]))

    index = -np.ones((2 * radius + 3, 2 * radius + 3), int)
    index[ky + radius + 1, kx + radius + 1] = np.arange(n)
    laplacian = 4 * np.eye(n)
    for step_y, step_x in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        near = index[ky + radius + 1 + step_y, kx + radius + 1 + step_x]
        laplacian[np.flatnonzero(near >= 0), near[near >= 0]] = -1
    smooth = laplacian.T @ laplacian
    one = np.append(np.ones(n), [0, 0])
    heavy = 1e4 * scale

    tried = []
    for penalty in penalties:
        matrix = normal + heavy * np.outer(one, one)
        matrix[:n, :n] += penalty ** 2 * scale * smooth
        matrix[np.diag_indices_from(matrix)] += 1e-9 * scale
        upper = linalg.cholesky(matrix)
        solved, _ = optimize.nnls(upper, linalg.solve_triangular(upper, right + heavy * one, trans="T"),
                                  maxiter=20 * (n + 2))
        misfit = float(np.linalg.norm(weighted @ solved - wanted * weight))
        tried.append((misfit, penalty, solved[:n]))
    best = min(t[0] for t in tried)
    _, penalty, values = next(t for t in tried if t[0] <= _SLACK * best)
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1))
    kernel[ky + radius, kx + radius] = values / values.sum()
    return kernel, penalty


def differences(made: np.ndarray, wanted: np.ndarray) -> dict:
    """How far the PSF ``made`` is from ``wanted``."""
    a, b = covariance(made), covariance(wanted)
    outer = min(4 * width(b), made.shape[0] // 2)
    return {"width_ratio": width(a) / width(b),
            "elongation_difference": float(np.hypot(*(ellipticity(a) - ellipticity(b)))),
            "r80_ratio": enclosing_radius(made, 0.8, outer) / enclosing_radius(wanted, 0.8, outer),
            "r95_ratio": enclosing_radius(made, 0.95, outer) / enclosing_radius(wanted, 0.95, outer)}
