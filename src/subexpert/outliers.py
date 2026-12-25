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

"""What differs from the other frames: found in each registered frame, sorted into what is clearly a satellite trail, a
sensor fault or a cosmic ray, and everything else, which is listed for the caller to judge. Positions are pixel centres
``(x, y)`` on the reference grid."""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import trails

_BRIGHT = 50.0          # sky sigma above the sky from which a place of the median counts as a bright source
_SEEING = 0.2           # of a detection's peak: a compact source at least this high in the median can make it, by seeing
_COMPACT_SIGMA = 5.0    # noise of the median's compact part that such a source stands above
_PAD = 3                # px around a detection that are measured with it
_SHARP_PEAK = 5.0       # sigma a pixel needs before the detection can be called a cosmic ray
_NEAR = 3.0             # star widths from a bright star within which a detection is marked as near it
_STREAK = 2.0           # star widths of length, and this elongation, make a detection a short trail
_ELONGATED = 2.0
LINKED = 300           # the strongest detections that are tried for a line-up
_MOVES = 1.0            # star widths apart two detections must be to count as motion
CATEGORIES = ("satellite_trail", "sensor", "cosmic_ray")


@dataclass(eq=False)
class Detection:
    x: float
    y: float
    ys: np.ndarray          # its pixels
    xs: np.ndarray
    flux: float             # summed difference from the other frames, ADU/65535
    peak: float
    significance: float     # of the matched-filter peak, in sigma
    length: float           # px of a line that would give its spread
    elongation: float
    angle: float            # degrees of the long axis from +x towards +y
    sharpness: float        # pixel peak over smoothed peak: 2 for starlight
    pixel_peak: float       # in sigma
    touches_edge: bool
    category: str | None = None   # one of CATEGORIES, or None: flagged
    nearest_star: float | None = None
    near_star: bool = False
    lineup: dict | None = field(default=None)
    by_length: bool = False       # a satellite's by its length alone: the trail search has no such trail

    def pixels(self, shape, grow: int = 2):
        """Its pixels grown by ``grow``, as index arrays within ``shape``."""
        y0, x0 = max(self.ys.min() - grow, 0), max(self.xs.min() - grow, 0)
        box = np.zeros((min(self.ys.max() + grow + 1, shape[0]) - y0, min(self.xs.max() + grow + 1, shape[1]) - x0), bool)
        box[self.ys - y0, self.xs - x0] = True
        if grow:
            box = ndimage.binary_dilation(box, structure=np.ones((3, 3), bool), iterations=grow)
        ys, xs = np.nonzero(box)
        return ys + y0, xs + x0


def find(residual: np.ndarray, difference: np.ndarray, fwhm: float, flag_sigma: float) -> list[Detection]:
    """The places where one frame stands above the others. ``residual`` is the frame minus the others in units of its
    noise, NaN where they cannot be compared, and ``difference`` the same in the frame's units."""
    seen = np.isfinite(residual)
    sigma = max(fwhm / 2.3548, 0.8)
    smooth = ndimage.gaussian_filter(np.where(seen, np.maximum(residual, -5), 0).astype(np.float32), sigma)
    sample = smooth[::7, ::7][seen[::7, ::7]]
    if not sample.size:
        return []
    noise = max(float(1.4826 * np.median(np.abs(sample - np.median(sample)))), 1e-6)
    labels, _ = ndimage.label((smooth > flag_sigma * noise) & seen, structure=np.ones((3, 3), bool))
    out = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        wide = tuple(slice(max(s.start - _PAD, 0), min(s.stop + _PAD, n)) for s, n in zip(box, residual.shape))
        member = labels[wide] == index
        ys, xs = np.nonzero(member)
        if ys.size < 2:
            continue
        near = ndimage.binary_dilation(member, structure=np.ones((3, 3), bool))
        here = seen[wide]
        values = np.where(here & near, difference[wide], 0.0)
        weight = np.maximum(values, 0.0)
        total = float(weight.sum())
        if total <= 0:
            continue
        yy, xx = np.mgrid[:member.shape[0], :member.shape[1]]
        cx, cy = float((weight * xx).sum() / total), float((weight * yy).sum() / total)
        dx, dy = xx - cx, yy - cy
        xx2, yy2, xy = (float((weight * a).sum() / total) for a in (dx * dx, dy * dy, dx * dy))
        spread = np.hypot(xx2 - yy2, 2 * xy)
        major, minor = np.sqrt((xx2 + yy2 + spread) / 2), np.sqrt(max((xx2 + yy2 - spread) / 2, 0.0))
        pixel_peak = float(residual[wide][member].max())
        outside = ndimage.binary_dilation(member, structure=np.ones((3, 3), bool), iterations=_PAD)
        edge = (bool((outside & ~here).any()) or box[0].start == 0 or box[1].start == 0
                or box[0].stop == residual.shape[0] or box[1].stop == residual.shape[1])
        out.append(Detection(
            x=cx + wide[1].start, y=cy + wide[0].start, ys=ys + wide[0].start, xs=xs + wide[1].start,
            flux=float(values.sum()), peak=float(values[member].max()),
            significance=float(smooth[wide][member].max()) / noise,
            length=float(np.sqrt(12 * max(major ** 2 - minor ** 2, 0.0))),
            elongation=float(major / max(minor, 0.3)), angle=float(np.degrees(0.5 * np.arctan2(2 * xy, xx2 - yy2))),
            sharpness=pixel_peak / max(float(smooth[wide][member].max()), 1e-6), pixel_peak=pixel_peak,
            touches_edge=edge))
    return out


def bright_places(median: np.ndarray, reference: np.ndarray, saturated: np.ndarray, sigma: float,
                  fwhm: float) -> np.ndarray:
    """Where an item is beside something bright that every frame has: within ``_NEAR`` star widths of a pixel the
    median of the frames holds ``_BRIGHT`` sky noises above the sky, or of one ``saturated`` in any frame. The star
    list alone misses a star that stands on a galaxy or nebula."""
    with np.errstate(invalid="ignore"):
        bright = (median - reference > _BRIGHT * sigma) | saturated
    return ndimage.maximum_filter(bright, size=2 * int(round(_NEAR * fwhm)) + 1)


def compact_sources(median: np.ndarray, fwhm: float) -> tuple[np.ndarray, float]:
    """The stars and knots every frame has, wherever they stand: at each pixel the highest compact part of the median
    of the frames within ``1.5`` star widths, and the height above which it is more than noise. A sharper or broader
    frame stands above the others around such a source, also where it is too faint for :func:`bright_places` and, on a
    galaxy or nebula, missing from the star list."""
    sigma = max(fwhm / 2.3548, 0.8)
    filled = np.where(np.isfinite(median), median, 0).astype(np.float32)
    part = ndimage.gaussian_filter(filled, sigma / 2) - ndimage.gaussian_filter(filled, 3 * sigma)
    part[~np.isfinite(median)] = 0
    sample = part[::4, ::4][np.isfinite(median[::4, ::4])]
    noise = float(1.4826 * np.median(np.abs(sample - np.median(sample)))) if sample.size else 0.0
    return ndimage.maximum_filter(part, size=2 * int(round(1.5 * fwhm)) + 1), _COMPACT_SIGMA * noise


def classify(found: list[Detection], *, long_trails, repaired: np.ndarray, fwhm: float, min_length: float,
             stars_x, stars_y, shape, bright: np.ndarray | None = None,
             compact: tuple | None = None) -> None:
    """Give each detection of one frame its category and its nearest star. ``long_trails`` are the frame's satellite
    trails, ``repaired`` its hot pixels on the reference grid and ``min_length`` the px from which a streak is a
    satellite's (0: no streak is, unless the trail search says so)."""
    sigma = max(fwhm / 2.3548, 0.8)
    sharp = np.sqrt(2 * 2 * np.pi * sigma ** 2)  # midway between starlight (2) and a single pixel
    bands = [trails.band(shape, t, margin=trails.MARGIN + 2 * fwhm) for t in long_trails]
    for item in found:
        x, y = int(round(item.x)), int(round(item.y))
        x, y = min(max(x, 0), shape[1] - 1), min(max(y, 0), shape[0] - 1)
        searched = any(b[item.ys, item.xs].mean() > 0.5 for b in bands)
        if searched or (min_length and streak(item, fwhm) and item.length >= min_length):
            item.category, item.by_length = "satellite_trail", not searched
        elif repaired[item.ys, item.xs].mean() > 0.3:
            item.category = "sensor"
        elif item.pixel_peak >= _SHARP_PEAK and item.sharpness > sharp:
            item.category = "cosmic_ray"
        if len(stars_x):
            item.nearest_star = float(np.sqrt(((stars_x - item.x) ** 2 + (stars_y - item.y) ** 2).min()))
            item.near_star = item.nearest_star < _NEAR * fwhm
        if bright is not None and bright[item.ys, item.xs].any():
            item.near_star = True
        if compact is not None:
            height = float(compact[0][item.ys, item.xs].max())
            if height > compact[1] and height >= _SEEING * item.peak:
                item.near_star = True


def streak(item: Detection, fwhm: float) -> bool:
    """Whether a detection is longer than a star's shape makes it."""
    return item.length >= _STREAK * fwhm and item.elongation >= _ELONGATED


def line_up(frames: list[list[Detection]], times, fwhm: float) -> list[list[tuple]]:
    """Detections of three or more frames that sit where one object moving at a steady rate would be. ``times`` are the
    frames' in minutes. Returns each group as ``(frame, detection)`` pairs; only the strongest detections are tried."""
    tried = sorted(((i, d) for i, found in enumerate(frames) for d in found if d.category is None and not d.near_star),
                   key=lambda t: -t[1].significance)[:LINKED]
    by_frame = [[d for i, d in tried if i == k] for k in range(len(frames))]
    places = [np.array([(d.x, d.y) for d in found], float).reshape(-1, 2) for found in by_frame]
    tolerance = max(3.0, fwhm)
    groups = []
    for i, a in tried:
        for j, b in tried:
            span = times[j] - times[i]
            if j <= i or span == 0 or np.hypot(b.x - a.x, b.y - a.y) <= _MOVES * fwhm:
                continue
            velocity = np.array([b.x - a.x, b.y - a.y]) / span
            members, miss = [(i, a), (j, b)], 0.0
            for k in range(len(frames)):
                if k in (i, j) or not len(places[k]):
                    continue
                distance = np.hypot(*(places[k] - ((a.x, a.y) + velocity * (times[k] - times[i]))).T)
                if distance.min() <= tolerance:
                    members.append((k, by_frame[k][int(distance.argmin())]))
                    miss += float(distance.min())
            if len(members) >= 3:
                groups.append((-len(members), miss / (len(members) - 2), len(groups), members))
    taken, out = set(), []
    for *_, members in sorted(groups):
        if not any(id(d) in taken for _, d in members):
            taken.update(id(d) for _, d in members)
            out.append(sorted(members, key=lambda t: times[t[0]]))
    return out


def named(identifier: str):
    """``(filter, frame number, x, y)`` of an identifier, or None."""
    parts = identifier.rsplit("-", 3)
    try:
        return parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    except (IndexError, ValueError):
        return None
