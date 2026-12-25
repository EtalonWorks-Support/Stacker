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

"""How wide a master's stars come out for a given sharpness factor, and the factors that bring the filters' stars closest.
Widths are full widths at half maximum, in pixels."""

import numpy as np

from . import stars


def _weights(snr: np.ndarray, widths: np.ndarray, factor: float) -> np.ndarray:
    weight = snr ** 2 * (widths / widths.min()) ** (-2 * factor)
    return weight / weight.sum()


def predicted(snr, widths, factor: float) -> float:
    """The width, as the star search measures one, of the weighted mean of round Gaussian stars of the frames'
    ``widths``. ``snr`` is each frame's relative signal to noise."""
    snr, widths = np.asarray(snr, float), np.asarray(widths, float)
    sigma = widths / (2 * np.sqrt(2 * np.log(2)))
    height = _weights(snr, widths, factor) / sigma ** 2
    half = max(int(np.ceil(5 * sigma.max())), 22)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    star = sum(h * np.exp(-0.5 * (xx ** 2 + yy ** 2) / s ** 2) for h, s in zip(height, sigma))
    star = (star / star.max()).astype(np.float32)
    return float(stars.width_of(star))


def noise_cost(snr, widths, factor: float) -> float:
    """The master's noise over what weights by noise alone would give."""
    snr, widths = np.asarray(snr, float), np.asarray(widths, float)
    weight = _weights(snr, widths, factor)
    return float(np.sqrt(np.sum(weight ** 2 / snr ** 2) * np.sum(snr ** 2)))


def match(filters: dict, pinned: dict | None = None) -> dict:
    """The factor of each filter, from 0 to 1, that brings their predicted widths closest: ``filters`` maps a name to
    ``(snr, widths)`` and ``pinned`` a name to a factor that is set already. No free filter can be narrower than at 1 and
    a pinned one keeps its width, so the widest of those is the aim; a filter already as narrow keeps 0. One filter has
    nothing to match."""
    pinned = pinned or {}
    if len(filters) < 2:
        return {name: pinned.get(name, 0.0) for name in filters}
    aim = max(predicted(*frames, pinned.get(name, 1.0)) for name, frames in filters.items())
    out = {}
    for name, frames in filters.items():
        if name in pinned:
            out[name] = pinned[name]
        elif predicted(*frames, 0.0) <= aim:
            out[name] = 0.0
        elif predicted(*frames, 1.0) >= aim - 1e-9:
            out[name] = 1.0
        else:
            low, high = 0.0, 1.0
            for _ in range(30):
                middle = (low + high) / 2
                if predicted(*frames, middle) > aim:
                    low = middle
                else:
                    high = middle
            out[name] = round(high, 3)
    return out
