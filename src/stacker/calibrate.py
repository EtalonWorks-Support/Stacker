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

"""Master calibration frames and the calibration of one light."""

import numpy as np

from . import frames

_MAD_TO_SIGMA = 1.4826
CLIP_SIGMA = 4.0
HOT_SIGMA = 5.0
TEMPERATURE_TOLERANCE = 2.0  # C between the darks and a light or the bias frames
_STRIP_ROWS = 256


def clipped_mean(stack: np.ndarray, *, scales=None, offset=None, sigma=CLIP_SIGMA, rows_per_strip=_STRIP_ROWS):
    """The mean over frames of ``stack`` (N, H, W) without the values more than ``sigma`` robust standard deviations
    from the pixel's median. Each frame may first have ``offset`` subtracted and be multiplied by its ``scales``.
    Works in row strips, so ``stack`` may stay in its stored integer form."""
    out = np.empty(stack.shape[1:], np.float32)
    unit = 1.0 / frames.FULL_SCALE if np.issubdtype(stack.dtype, np.integer) else 1.0
    for y in range(0, stack.shape[1], rows_per_strip):
        strip = stack[:, y:y + rows_per_strip].astype(np.float32) * np.float32(unit)
        if offset is not None:
            strip -= offset[y:y + rows_per_strip]
        if scales is not None:
            strip *= np.asarray(scales, np.float32)[:, None, None]
        median = np.median(strip, axis=0)
        limit = sigma * _MAD_TO_SIGMA * np.median(np.abs(strip - median), axis=0)
        keep = np.abs(strip - median) <= limit
        out[y:y + rows_per_strip] = np.where(keep, strip, 0).sum(axis=0, dtype=np.float64) / keep.sum(axis=0)
    return out


def load_stack(paths) -> np.ndarray:
    """The raw frames at ``paths`` as one ``uint16`` array (N, H, W)."""
    first = frames.read_raw(paths[0])
    stack = np.empty((len(paths), *first.shape), np.uint16)
    stack[0] = first
    for i, path in enumerate(paths[1:], 1):
        stack[i] = frames.read_raw(path)
    return stack


def master(paths) -> np.ndarray:
    """A master bias or dark: the clipped mean of the frames."""
    return clipped_mean(load_stack(paths))


def master_flat(paths, bias: np.ndarray) -> np.ndarray:
    """The flat of one filter: bias subtracted, each frame scaled to the common median, combined, mean 1."""
    stack = load_stack(paths)
    offset = float(np.median(bias[::8, ::8]))
    medians = np.array([np.median(f[::4, ::4]) / frames.FULL_SCALE - offset for f in stack])
    flat = clipped_mean(stack, offset=bias, scales=np.median(medians) / medians)
    return flat / np.float32(flat.mean(dtype=np.float64))


def calibrate_light(light: np.ndarray, dark: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """``(light - dark) / flat``. The dark holds the bias; no pedestal is added, negative values are kept."""
    return (light - dark) / flat


def hot_pixels(dark: np.ndarray, sigma: float = HOT_SIGMA) -> np.ndarray:
    """Pixels of the master dark more than ``sigma`` robust standard deviations above its median."""
    median = np.median(dark)
    spread = _MAD_TO_SIGMA * np.median(np.abs(dark - median))
    return dark > median + sigma * spread


def correct_hot_pixels(image: np.ndarray, hot: np.ndarray) -> np.ndarray:
    """``image`` with every ``hot`` pixel replaced by the median of its 3x3 neighbours that are not hot."""
    out = image.copy()
    padded = np.pad(np.where(hot, np.nan, image), 1, constant_values=np.nan)
    ys, xs = np.nonzero(hot)
    if ys.size:
        around = np.stack([padded[ys + dy, xs + dx] for dy in range(3) for dx in range(3)])
        lonely = np.isnan(around).all(axis=0)  # a hot pixel inside a hot clump
        around[:, lonely] = np.median(image)
        values = np.nanmedian(around, axis=0)
        out[ys, xs] = values
    return out
