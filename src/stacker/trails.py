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

"""Straight trails (satellites, aircraft): found in a frame's difference from the other frames, and checked in the
stack. Positions are pixel centres ``(x, y)``."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

_BIN = 4
_SIGNAL_TERM = 0.5
_THRESHOLD = 2.5       # of a binned pixel's signal to noise
_CLIP = (-3.0, 5.0)    # of the residual before binning, so one hot spot cannot carry a bin's neighbourhood
_SOLID = 8             # binned px: a patch this wide is a galaxy's or a halo's residual, not a trail
_THETA = np.radians(np.arange(0.0, 180.0, 0.5))
_RHO = 2.0             # binned px per accumulator cell
_GAP = 20              # binned px a line may lack and still be one segment
_MIN_LENGTH = 50       # binned px
_MIN_FILL = 0.35       # of a segment's length that must be above the threshold
_MIN_POINTS = 20
_MAX_TRAILS = 10
_JOIN = 500            # px two pieces of one line may be apart
_REACH = 20            # px to each side examined when measuring
_MIN_PEAK = 0.8        # of the residual's noise: fainter lines are mostly chance
MARGIN = 3.0           # px masked beyond a trail's measured width
EXTEND = 20.0          # px masked beyond its measured ends
_SEGMENT = 256.0
_MIN_PIXELS = 200
LEVEL_LIMIT = 0.25     # of the sky noise: the band's level against its two sides
NOISE_LIMIT = 1.15     # the band's noise against its two sides'


@dataclass(frozen=True)
class Trail:
    x1: float
    y1: float
    x2: float
    y2: float
    width: float  # px across which the trail shows
    peak: float   # its brightness, in units of the residual's noise

    @property
    def length(self) -> float:
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))


def residual(frame: np.ndarray, median: np.ndarray, sky: float, sky_sigma: float, gain: float,
             signal_term: float = _SIGNAL_TERM) -> np.ndarray:
    """A levelled ``frame`` minus the frames' ``median``, in units of its expected noise: the sky's, the shot noise of
    the signal above ``sky``, and ``signal_term`` of that signal, so that seeing differences on stars and the target
    stay small. ``gain`` is in electrons per unit."""
    signal = np.maximum(median - sky, 0.0)
    return (frame - median) / np.sqrt(sky_sigma ** 2 + signal / gain + (signal_term * signal) ** 2)


def find(residual: np.ndarray) -> list[Trail]:
    """The trails in ``residual``, a frame minus the other frames' level in units of its noise (NaN where the frame has
    no data), longest-voted first."""
    points = _bright_bins(residual)
    y, x = (a.astype(np.float32) for a in np.nonzero(points))
    if x.size < _MIN_POINTS:
        return []
    offset = int(np.hypot(*points.shape) / _RHO) + 1
    cells = 2 * offset + 1

    def votes(px, py):
        out = np.empty((_THETA.size, cells), np.int32)
        for i, theta in enumerate(_THETA):
            rho = np.rint((px * np.cos(theta) + py * np.sin(theta)) / _RHO).astype(np.int64) + offset
            out[i] = np.bincount(rho, minlength=cells)
        return out

    accumulator = votes(x, y)
    blocked = np.zeros_like(accumulator, bool)
    found = []
    for _ in range(300):
        i, j = np.unravel_index(np.argmax(np.where(blocked, 0, accumulator)), accumulator.shape)
        if len(found) == _MAX_TRAILS or blocked[i, j] or accumulator[i, j] < _MIN_POINTS:
            break
        theta, rho = _THETA[i], (j - offset) * _RHO
        near = np.abs(x * np.cos(theta) + y * np.sin(theta) - rho) <= _RHO
        segment = _segment(y[near] * np.cos(theta) - x[near] * np.sin(theta))
        trail = None if segment is None else _measure(residual, theta, rho, segment)
        if trail is None:
            blocked[max(i - 2, 0):i + 3, max(j - 1, 0):j + 2] = True
            continue
        found.append(trail)
        used = band((points.shape[0] * _BIN, points.shape[1] * _BIN), trail, margin=3 * _BIN,
                    extend=_GAP * _BIN)[1::_BIN, 1::_BIN][y.astype(int), x.astype(int)]
        if not (used & near).any():  # the measured line left the points that voted for it: do not pick them again
            blocked[max(i - 2, 0):i + 3, max(j - 1, 0):j + 2] = True
            found.pop()
            continue
        accumulator -= votes(x[used], y[used])
        x, y = x[~used], y[~used]
    return _joined(found)


def _joined(found: list[Trail]) -> list[Trail]:
    """``found`` with the pieces of one line made one trail: a trail is lost where the noise is large, as over a bright
    target, and comes out in pieces."""
    out: list[Trail] = []
    for trail in sorted(found, key=lambda t: -t.length):
        while True:
            for k, other in enumerate(out):
                one = _one(other, trail)
                if one is not None:
                    trail = one
                    del out[k]
                    break
            else:
                break
        out.append(trail)
    return out


def _one(a: Trail, b: Trail) -> Trail | None:
    """The trail that ``a`` and ``b`` are pieces of, or None if they are not on one line and close along it."""
    long, short = (a, b) if a.length >= b.length else (b, a)
    along, across = _coordinates(long, np.array([short.x1, short.x2]), np.array([short.y1, short.y2]))
    if np.abs(across).max() > max(long.width, short.width) / 2 + MARGIN:
        return None
    if along.min() > long.length + _JOIN or along.max() < -_JOIN:
        return None
    ends = [(long.x1, long.y1), (long.x2, long.y2), (short.x1, short.y1), (short.x2, short.y2)]
    places = [0.0, long.length, *along]
    first, last = ends[int(np.argmin(places))], ends[int(np.argmax(places))]
    return Trail(*first, *last, max(a.width, b.width), max(a.peak, b.peak))




def _bright_bins(residual):
    """The ``_BIN`` px cells that stand out, without wide solid patches."""
    height, width = (n // _BIN * _BIN for n in residual.shape)
    cells = residual[:height, :width].reshape(height // _BIN, _BIN, width // _BIN, _BIN)
    finite = np.isfinite(cells)
    total = np.where(finite, np.clip(cells, *_CLIP), 0).sum(axis=(1, 3))
    count = finite.sum(axis=(1, 3))
    points = total / np.sqrt(np.maximum(count, 1)) > _THRESHOLD
    solid = ndimage.binary_opening(points, structure=np.ones((_SOLID, _SOLID), bool))
    if solid.any():
        points &= ~ndimage.binary_dilation(solid, structure=np.ones((3, 3), bool))
    return points


def _segment(along):
    """The ends, along the line, of the longest well-filled run of points; None if none is long enough."""
    places = np.unique(np.rint(along))
    if places.size < _MIN_POINTS:
        return None
    runs = np.split(places, np.nonzero(np.diff(places) > _GAP)[0] + 1)
    run = max(runs, key=lambda r: r[-1] - r[0])
    length = run[-1] - run[0] + 1
    if length < _MIN_LENGTH or run.size < _MIN_FILL * length:
        return None
    return float(run[0]), float(run[-1])


def _samples(residual, centre, direction, normal, along, across):
    """``residual`` at ``centre + along * direction + across * normal`` (nearest pixel), NaN outside."""
    x = centre[0] + along[:, None] * direction[0] + across[None, :] * normal[0]
    y = centre[1] + along[:, None] * direction[1] + across[None, :] * normal[1]
    ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inside = (ix >= 0) & (ix < residual.shape[1]) & (iy >= 0) & (iy < residual.shape[0])
    out = np.full(x.shape, np.nan, np.float32)
    out[inside] = residual[iy[inside], ix[inside]]
    return out


def _profile(samples):
    """The median along the line at each distance across it; 0 where nothing was sampled."""
    seen = np.isfinite(samples).any(axis=0)
    out = np.zeros(samples.shape[1])
    out[seen] = np.nanmedian(samples[:, seen], axis=0)
    return out


def _core(profile):
    """The run of the profile around its maximum that stands above a fifth of it: (first, last, maximum)."""
    top = int(np.argmax(profile))
    above = profile > max(0.2 * profile[top], 0.3)
    first = last = top
    while first > 0 and above[first - 1]:
        first -= 1
    while last < profile.size - 1 and above[last + 1]:
        last += 1
    return first, last, float(profile[top])


def _measure(residual, theta, rho, segment):
    """The trail near the line ``x cos(theta) + y sin(theta) = rho`` of the binned image, measured on ``residual``."""
    normal = np.array([np.cos(theta), np.sin(theta)])
    direction = np.array([-np.sin(theta), np.cos(theta)])
    centre = normal * rho * _BIN + (_BIN - 1) / 2
    across = np.arange(-_REACH, _REACH + 1, dtype=float)
    lo, hi = segment[0] * _BIN, segment[1] * _BIN
    # straighten: where across the line the trail lies, piece by piece
    where, offset = [], []
    edges = np.linspace(lo, hi, max(int((hi - lo) // 100), 2) + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        profile = _profile(_samples(residual, centre, direction, normal, np.arange(a, b), across))
        first, last, peak = _core(profile)
        if peak > _MIN_PEAK:
            weight = np.clip(profile[first:last + 1], 0, None)
            where.append((a + b) / 2)
            offset.append(float(weight @ across[first:last + 1] / weight.sum()))
    if len(where) < 2:
        return None
    slope, shift = np.polyfit(where, offset, 1)
    centre = centre + shift * normal
    direction = direction + slope * normal
    stretch = float(np.hypot(*direction))
    direction = direction / stretch
    normal = np.array([direction[1], -direction[0]]) * np.sign(direction[1] * normal[0] - direction[0] * normal[1])
    lo, hi = lo * stretch, hi * stretch
    profile = _profile(_samples(residual, centre, direction, normal, np.arange(lo, hi), across))
    first, last, peak = _core(profile)
    if peak < _MIN_PEAK:
        return None
    # the ends: how far the middle of the trail goes on beyond the voted run
    along = np.arange(lo - _GAP * _BIN, hi + _GAP * _BIN)
    middle = _samples(residual, centre, direction, normal, along, across[first:last + 1])
    seen = np.isfinite(middle)
    level = np.where(seen, middle, 0).sum(axis=1) / np.maximum(seen.sum(axis=1), 1)
    on = ndimage.median_filter(level, 17, mode="constant") > max(0.25 * peak, 0.5)
    places = along[on]
    if not places.size:
        return None
    runs = np.split(places, np.nonzero(np.diff(places) > _GAP * _BIN)[0] + 1)
    run = max(runs, key=lambda r: r[-1] - r[0])
    if run[-1] - run[0] < _MIN_LENGTH * _BIN:
        return None
    centre = centre + (across[first] + across[last]) / 2 * normal
    ends = [centre + t * direction for t in (run[0], run[-1])]
    return Trail(float(ends[0][0]), float(ends[0][1]), float(ends[1][0]), float(ends[1][1]),
                 float(last - first + 1), peak)


def _coordinates(trail, x, y):
    """How far along the trail from its first end, and how far across it, the pixels ``(x, y)`` are."""
    dx, dy = (trail.x2 - trail.x1) / trail.length, (trail.y2 - trail.y1) / trail.length
    return (x - trail.x1) * dx + (y - trail.y1) * dy, (x - trail.x1) * dy - (y - trail.y1) * dx


def band(shape, trail: Trail, *, margin: float = MARGIN, extend: float = EXTEND) -> np.ndarray:
    """The pixels of a trail: within half its width plus ``margin`` of its line, to ``extend`` px past its ends."""
    half = trail.width / 2 + margin
    mask = np.zeros(shape, bool)
    reach = half + extend
    y0 = max(int(min(trail.y1, trail.y2) - reach), 0)
    y1 = min(int(max(trail.y1, trail.y2) + reach) + 2, shape[0])
    x0 = max(int(min(trail.x1, trail.x2) - reach), 0)
    x1 = min(int(max(trail.x1, trail.x2) + reach) + 2, shape[1])
    for y in range(y0, y1, 256):
        yy, xx = np.ogrid[y:min(y + 256, y1), x0:x1]
        along, across = _coordinates(trail, xx.astype(np.float32), yy.astype(np.float32))
        mask[y:y + along.shape[0], x0:x1] = ((np.abs(across) <= half) & (along >= -extend)
                                             & (along <= trail.length + extend))
    return mask


def check(image: np.ndarray, trail: Trail, protect: np.ndarray) -> dict:
    """Whether the stacked ``image`` still shows ``trail``: in each 256 px of it, the band's level and noise against a
    plane fitted to the two sides. Protected and uncovered pixels take no part."""
    half = trail.width / 2 + 1
    inner, outer = half + MARGIN, half + MARGIN + 2 * half
    whole = band(image.shape, trail, margin=outer - trail.width / 2, extend=0)
    y, x = np.nonzero(whole & ~protect & np.isfinite(image))
    along, across = _coordinates(trail, x.astype(np.float64), y.astype(np.float64))
    values = image[y, x].astype(np.float64)
    levels, ratios = [], []
    for start in np.arange(0.0, trail.length, _SEGMENT):
        here = (along >= start) & (along < start + _SEGMENT)
        core = here & (np.abs(across) <= half)
        side = here & (np.abs(across) > inner) & (np.abs(across) <= outer)
        if core.sum() < _MIN_PIXELS or side.sum() < _MIN_PIXELS:
            continue
        design = np.stack([np.ones(here.size), along - start, across])
        keep = side
        for _ in range(3):  # the plane, without the sides' stars
            plane = np.linalg.lstsq(design[:, keep].T, values[keep], rcond=None)[0]
            residual = values - plane @ design
            spread = 1.4826 * np.median(np.abs(residual[side]))
            keep = side & (np.abs(residual) <= 3 * spread)
        levels.append(float(np.median(residual[core]) / spread))  # spread: the sides' noise
        ratios.append(float(np.median(np.abs(residual[core])) / np.median(np.abs(residual[side]))))
    if not levels:
        return {"passes": None, "segments": 0, "worst_level_sigma": None, "worst_noise_ratio": None}
    worst = max(levels, key=abs)
    return {"passes": bool(abs(worst) <= LEVEL_LIMIT and max(ratios) <= NOISE_LIMIT), "segments": len(levels),
            "worst_level_sigma": round(worst, 3), "worst_noise_ratio": round(max(ratios), 3)}
