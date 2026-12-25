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

"""Frame-to-reference registration and resampling."""

from dataclasses import dataclass

import numpy as np

from subexpert.stars import sky_level

_VOTE_STARS = 100
_VOTE_BIN = 8.0
_MIN_MATCHED = 10
_MAX_RMS = 1.0
CLAMPING = 0.3
CLAMP_FLOOR = 1.0  # in sky noises: negative lobes that carry less than this are noise, not ringing
_STRIP_ROWS = 256


class RegistrationError(ValueError):
    """The frame's stars do not line up with the reference's."""


@dataclass(frozen=True)
class Transform:
    """A projective map from reference pixels to frame pixels."""
    matrix: np.ndarray
    n_matched: int
    rms: float

    def apply(self, x, y):
        m = self.matrix
        w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
        return (m[0, 0] * x + m[0, 1] * y + m[0, 2]) / w, (m[1, 0] * x + m[1, 1] * y + m[1, 2]) / w


def _fit(x, y, u, v, projective: bool) -> np.ndarray:
    """Least-squares affine or projective matrix taking ``(x, y)`` to ``(u, v)``."""
    scale = max(np.ptp(x), np.ptp(y), 1.0)
    cx, cy = x.mean(), y.mean()
    a, b = (x - cx) / scale, (y - cy) / scale
    cu, cv = u.mean(), v.mean()
    p, q = (u - cu) / scale, (v - cv) / scale
    zero, one = np.zeros_like(a), np.ones_like(a)
    rows_u = [a, b, one, zero, zero, zero, -a * p, -b * p]
    rows_v = [zero, zero, zero, a, b, one, -a * q, -b * q]
    n = 8 if projective else 6
    design = np.concatenate([np.stack(rows_u[:n], 1), np.stack(rows_v[:n], 1)])
    solution = np.linalg.lstsq(design, np.concatenate([p, q]), rcond=None)[0]
    normal = np.eye(3)
    normal.flat[:n] = solution
    inward = np.array([[1 / scale, 0, -cx / scale], [0, 1 / scale, -cy / scale], [0, 0, 1]])
    outward = np.array([[scale, 0, cu], [0, scale, cv], [0, 0, 1]])
    matrix = outward @ normal @ inward
    return matrix / matrix[2, 2]


def _vote(rx, ry, fx, fy) -> tuple[int, float, float]:
    """The most common offset ``frame - reference`` among all pairs: ``(votes, dx, dy)``."""
    dx = (fx[None, :] - rx[:, None]).ravel()
    dy = (fy[None, :] - ry[:, None]).ravel()
    keys = np.stack([np.floor(dx / _VOTE_BIN), np.floor(dy / _VOTE_BIN)], 1).astype(np.int64)
    best = (0, 0.0, 0.0)
    for half in (0.0, 0.5):  # a second grid, so that a peak on a bin edge is not split
        keys = np.stack([np.floor(dx / _VOTE_BIN + half), np.floor(dy / _VOTE_BIN + half)], 1).astype(np.int64)
        _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        top = int(np.argmax(counts))
        if counts[top] > best[0]:
            members = inverse.ravel() == top
            best = (int(counts[top]), float(np.median(dx[members])), float(np.median(dy[members])))
    return best


def _nearest(px, py, fx, fy):
    distance = np.hypot(px[:, None] - fx[None, :], py[:, None] - fy[None, :])
    index = np.argmin(distance, axis=1)
    return index, distance[np.arange(len(px)), index]


def match(reference, frame, *, angle_hint: float) -> Transform:
    """The transform taking reference star positions to frame positions.

    ``reference`` and ``frame`` are ``(x, y)`` arrays, brightest first. ``angle_hint`` is the difference of the two
    frames' camera angles in degrees; both of its signs are tried, and the offset is found by voting."""
    rx, ry = (np.asarray(v, float) for v in reference)
    fx, fy = (np.asarray(v, float) for v in frame)
    if min(len(rx), len(fx)) < _MIN_MATCHED:
        raise RegistrationError(f"too few stars ({len(rx)} in the reference, {len(fx)} in the frame)")
    best = None
    for angle in {angle_hint, -angle_hint}:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        px, py = c * rx - s * ry, s * rx + c * ry
        votes, dx, dy = _vote(px[:_VOTE_STARS], py[:_VOTE_STARS], fx[:_VOTE_STARS], fy[:_VOTE_STARS])
        if best is None or votes > best[0]:
            best = (votes, np.array([[c, -s, dx], [s, c, dy], [0.0, 0.0, 1.0]]))
    transform = Transform(best[1], 0, np.inf)
    for tolerance, projective in ((12.0, False), (5.0, False), (3.0, True), (2.0, True), (2.0, True)):
        index, distance = _nearest(*transform.apply(rx, ry), fx, fy)
        good = distance < tolerance
        if good.sum() >= 3 * _MIN_MATCHED:
            good &= distance <= max(3 * np.median(distance[good]), 0.3)
        if good.sum() < _MIN_MATCHED:
            raise RegistrationError(f"only {int(good.sum())} stars match")
        matrix = _fit(rx[good], ry[good], fx[index[good]], fy[index[good]], projective and good.sum() >= 20)
        u, v = Transform(matrix, 0, 0.0).apply(rx[good], ry[good])
        rms = float(np.sqrt(np.mean((u - fx[index[good]]) ** 2 + (v - fy[index[good]]) ** 2)))
        transform = Transform(matrix, int(good.sum()), rms)
    if transform.rms > _MAX_RMS:
        raise RegistrationError(f"residual {transform.rms:.2f} px after matching {transform.n_matched} stars")
    return transform


def _lanczos3(t: np.ndarray) -> np.ndarray:
    return np.sinc(t) * np.sinc(t / 3.0)


def _interpolate(weights, values, floor: float) -> np.ndarray:
    """Six samples interpolated along one axis, clamped: where the negative lobes carry ``CLAMPING`` or more of the
    positive sum and more than ``floor`` (the ring around a sharp star), only the positive terms are used.

    Without the floor, a sky near zero, where the sums are all noise, is clamped on one side of zero only, which
    raises it."""
    positive, negative, weight_pos, weight_neg = (np.zeros(values[0].shape, np.float32) for _ in range(4))
    for w, value in zip(weights, values):
        term = w * value
        up = w >= 0
        positive += np.where(up, term, 0)
        negative -= np.where(up, 0, term)
        weight_pos += np.where(up, w, 0)
        weight_neg -= np.where(up, 0, w)
    ringing = (negative >= CLAMPING * np.abs(positive)) & (negative > floor)
    return np.where(ringing, positive / weight_pos, (positive - negative) / (weight_pos - weight_neg))


def warp(image: np.ndarray, transform: Transform, shape, *, rows_per_strip: int = _STRIP_ROWS) -> np.ndarray:
    """``image`` resampled on the reference grid of ``shape`` with a clamped Lanczos-3 kernel, one axis at a time;
    NaN where the kernel reaches outside the frame."""
    height, width = image.shape
    out = np.full(shape, np.nan, np.float32)
    floor = CLAMP_FLOOR * sky_level(image)[1]
    for y0 in range(0, shape[0], rows_per_strip):
        yy, xx = np.mgrid[y0:min(y0 + rows_per_strip, shape[0]), 0:shape[1]].astype(np.float64)
        u, v = transform.apply(xx, yy)
        iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        inside = (iu >= 2) & (iu < width - 3) & (iv >= 2) & (iv < height - 3)
        iu, iv = iu[inside], iv[inside]
        du, dv = (u[inside] - iu).astype(np.float32), (v[inside] - iv).astype(np.float32)
        wx = [_lanczos3(du - k).astype(np.float32) for k in range(-2, 4)]
        wy = [_lanczos3(dv - k).astype(np.float32) for k in range(-2, 4)]
        rows = [_interpolate(wx, [image[iv + j, iu + i] for i in range(-2, 4)], floor) for j in range(-2, 4)]
        strip = np.full(xx.shape, np.nan, np.float32)
        strip[inside] = _interpolate(wy, rows, floor)
        out[y0:y0 + strip.shape[0]] = strip
    return out


def warp_nearest(flags: np.ndarray, transform: Transform, shape, *, rows_per_strip: int = _STRIP_ROWS) -> np.ndarray:
    """``flags`` on the reference grid of ``shape``, each pixel taken from the nearest frame pixel; 0 outside it."""
    height, width = flags.shape
    out = np.zeros(shape, flags.dtype)
    for y0 in range(0, shape[0], rows_per_strip):
        yy, xx = np.mgrid[y0:min(y0 + rows_per_strip, shape[0]), 0:shape[1]].astype(np.float64)
        u, v = transform.apply(xx, yy)
        iu, iv = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        inside = (iu >= 0) & (iu < width) & (iv >= 0) & (iv < height)
        strip = np.zeros(xx.shape, flags.dtype)
        strip[inside] = flags[iv[inside], iu[inside]]
        out[y0:y0 + strip.shape[0]] = strip
    return out
