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

"""Where catalogue stars fall on a frame, found from the shapes of star triangles, so that no rotation, parity or shift
has to be known. The shape of a triangle (its two shorter sides over its longest) is unchanged by all of them, and the
longest side gives the scale (Groth 1986, AJ 91, 1244; Valdes et al. 1995, PASP 107, 1119)."""

from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

_RATIO_TOLERANCE = 0.006          # of the side ratios of two triangles taken to be the same
_SHORTEST_PX = 30.0               # triangles with a shorter longest side are measured too poorly
_FLATTEST = 0.1                   # height over longest side: a flatter triangle does not fix a transform
_SKEW = 0.03                      # how far the transform of a triangle may be from rotation, mirroring and scaling
_AGREE_PX = 4.0                   # a detection this close to a catalogue star counts for a transform
_MIN_AGREEING = 4                 # the three corners and at least one more
_KEPT = 20
_BLOCK = 20_000                   # transforms scored at once, to bound memory


def _triangles(points: np.ndarray):
    """``(corners, shape, side)``: the corner indices of every usable triangle, ordered by the length of the side
    facing each corner (longest first), the two side ratios, and the longest side."""
    index = np.array(list(combinations(range(len(points)), 3)))
    i, j, k = points[index].transpose(1, 0, 2)
    sides = np.stack([np.hypot(*(j - k).T), np.hypot(*(i - k).T), np.hypot(*(i - j).T)], 1)
    order = np.argsort(-sides, axis=1, kind="stable")
    sides = np.take_along_axis(sides, order, 1)
    index = np.take_along_axis(index, order, 1)
    area = np.abs((j - i)[:, 0] * (k - i)[:, 1] - (j - i)[:, 1] * (k - i)[:, 0])
    longest = sides[:, 0]
    usable = (longest >= _SHORTEST_PX) & (area >= _FLATTEST * longest ** 2)
    return index[usable], sides[usable, 1:] / longest[usable, None], longest[usable]


def candidates(catalogue: np.ndarray, detected: np.ndarray, *, scale_tolerance: float,
               detected_stars: int = 30, catalogue_stars: int = 70) -> list[np.ndarray]:
    """Transforms ``[A | t]`` (``detected = catalogue @ A.T + t``), most detections explained first.

    Both are ``(N, 2)`` positions, brightest first; ``catalogue`` is in pixels of the expected scale, and a transform
    whose scale differs from 1 by more than ``scale_tolerance`` is not proposed."""
    if len(catalogue) < 3 or len(detected) < 3:
        return []
    det, cat = detected[:detected_stars], catalogue[:catalogue_stars]
    det_index, det_shape, det_side = _triangles(det)
    cat_index, cat_shape, cat_side = _triangles(cat)
    if not len(det_index) or not len(cat_index):
        return []
    # alike in both ratios and in size: a box of half width 1 in these units
    width = np.log1p(scale_tolerance)

    def key(shape, side):
        return np.column_stack([shape / _RATIO_TOLERANCE, np.log(side) / width])

    pairs = cKDTree(key(det_shape, det_side)).query_ball_tree(cKDTree(key(cat_shape, cat_side)), 1.0, p=np.inf)
    mine = np.repeat(np.arange(len(pairs)), [len(p) for p in pairs])
    if not mine.size:
        return []
    theirs = np.concatenate([np.asarray(p, int) for p in pairs if p])

    source = np.concatenate([cat[cat_index[theirs]], np.ones((mine.size, 3, 1))], axis=2)
    solution = np.linalg.solve(source, det[det_index[mine]])                  # (n, 3, 2): A.T over t
    linear = solution[:, :2, :].transpose(0, 2, 1)
    singular = np.linalg.svd(linear, compute_uv=False)
    scale = np.sqrt(singular[:, 0] * singular[:, 1])
    similar = ((singular[:, 1] > (1 - _SKEW) * singular[:, 0])
               & (scale <= 1 + scale_tolerance) & (scale >= 1 / (1 + scale_tolerance)))
    linear, shift = linear[similar], solution[similar, 2, :]
    if not len(linear):
        return []

    tree = cKDTree(catalogue)
    back = np.linalg.inv(linear)
    agreeing = np.zeros(len(linear), int)
    for start in range(0, len(linear), _BLOCK):
        block = slice(start, start + _BLOCK)
        points = np.einsum("nij,nkj->nki", back[block], det[None, :, :] - shift[block, None, :])
        distance = tree.query(points, distance_upper_bound=_AGREE_PX)[0]
        agreeing[block] = np.isfinite(distance).sum(1)

    found = []
    for i in np.argsort(-agreeing, kind="stable"):
        if agreeing[i] < _MIN_AGREEING or len(found) == _KEPT:
            break
        transform = np.column_stack([linear[i], shift[i]])
        probe = np.array([[-500.0, -500.0], [500.0, 500.0]])
        mapped = probe @ transform[:, :2].T + transform[:, 2]
        if all(np.abs(mapped - (probe @ f[:, :2].T + f[:, 2])).max() > 10.0 for f in found):
            found.append(transform)
    return found
