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

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import disk, frames, memory

_MAD_TO_SIGMA = 1.4826
# the pixels a dark's factor is measured on: this far above the sensor's usual dark current, in its spread and at least
# in units of full scale
_HOT_ENOUGH, _HOT_LEAST = 20.0, 100 / 65535
_FEWEST_HOT, _MOST_HOT = 50, 20000
CLIP_SIGMA = 4.0
HOT_SIGMA = 5.0
TEMPERATURE_TOLERANCE = 2.0  # C between the darks and a light or the bias frames


def clipped_mean(stack: np.ndarray, *, scales=None, offset=None, sigma=CLIP_SIGMA, rows_per_strip=None):
    """The mean over frames of ``stack`` (N, H, W) without the values more than ``sigma`` robust standard deviations
    from the pixel's median. Each frame may first have ``offset`` subtracted and be multiplied by its ``scales``.
    Works in row strips, so ``stack`` may stay in its stored integer form."""
    rows_per_strip = rows_per_strip or memory.strip_rows(len(stack), stack.shape[2], copies=4)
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


def load_stack(paths, path=None) -> np.ndarray:
    """The raw frames at ``paths`` as one ``uint16`` array (N, H, W), held in the file ``path`` when one is given."""
    first = frames.read_raw(paths[0])
    shape = (len(paths), *first.shape)
    stack = np.empty(shape, np.uint16) if path is None else np.lib.format.open_memmap(path, "w+", np.uint16, shape)
    for i, frame in enumerate(paths):
        if path is not None:
            disk.reserve_frame(stack, i)
        stack[i] = first if i == 0 else frames.read_raw(frame)
    return stack


@contextmanager
def _stacked(paths, scratch):
    """The frames as one array, mapped from a file in the folder ``scratch`` when given, so that the system may drop its
    pages rather than hold them all."""
    # the caller lets go of the stack before this ends
    if scratch is None:
        yield load_stack(paths)
        return
    file = Path(scratch) / "raw_stack.npy"
    try:
        yield load_stack(paths, file)
    finally:
        file.unlink(missing_ok=True)


def _built(paths):
    """The pixels of a master given in place of its raw frames, else None."""
    if len(paths) == 1 and frames.is_master(frames.read_header(paths[0])):
        return frames.read_pixels(paths[0]).astype(np.float32)
    return None


def master(paths, scratch=None) -> np.ndarray:
    """A master bias or dark: the clipped mean of the frames, or the master given in their place."""
    if (given := _built(paths)) is not None:
        return given
    with _stacked(paths, scratch) as stack:
        out = clipped_mean(stack)
        del stack  # the file cannot be removed on Windows while it is mapped
    return out


def master_flat(paths, bias: np.ndarray, scratch=None) -> np.ndarray:
    """The flat of one filter: bias subtracted, each frame scaled to the common median, combined, mean 1."""
    if (given := _built(paths)) is not None:
        if frames.is_xisf(paths[0]):  # other software, and our own copy, may scale an XISF flat as they please
            mean = given.mean(dtype=np.float64)
            if not mean > 0:
                raise frames.PixelError(f"{paths[0]} is not a flat: its mean is not above zero")
            given = given / np.float32(mean)
        return given
    offset = float(np.median(bias[::8, ::8]))
    with _stacked(paths, scratch) as stack:
        medians = np.array([np.median(f[::4, ::4]) / frames.FULL_SCALE - offset for f in stack])
        flat = clipped_mean(stack, offset=bias, scales=np.median(medians) / medians)
        del stack
    return flat / np.float32(flat.mean(dtype=np.float64))


def calibrate_light(light: np.ndarray, dark: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """``(light - dark) / flat``. The dark holds the bias; no pedestal is added, negative values are kept."""
    return (light - dark) / flat


def dark_factor(light: np.ndarray, dark: np.ndarray, bias: np.ndarray) -> float | None:
    """By how much ``dark``'s current, what it holds above ``bias``, stands in ``light``: measured on the sensor's hot
    pixels, each against the pixels two away, so that sky and object cancel. It takes in a difference of exposure and of
    temperature together. None where there are too few hot pixels to measure it."""
    current = dark - bias
    middle = np.median(current[::4, ::4])
    spread = _MAD_TO_SIGMA * np.median(np.abs(current[::4, ::4] - middle))
    hot = current > middle + max(_HOT_ENOUGH * spread, _HOT_LEAST)
    hot[:2] = hot[-2:] = hot[:, :2] = hot[:, -2:] = False
    ys, xs = np.nonzero(hot & (light < 0.9))
    if ys.size < _FEWEST_HOT:
        return None
    if ys.size > _MOST_HOT:
        strongest = np.argsort(current[ys, xs])[-_MOST_HOT:]
        ys, xs = ys[strongest], xs[strongest]
    around = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx]
    near = np.array([hot[ys + dy, xs + dx] for dy, dx in around])
    beside = [np.where(near, np.nan, np.array([image[ys + dy, xs + dx] for dy, dx in around]))
              for image in (light, current)]
    usable = ~near.all(axis=0)
    light_over, current_over = (image[ys, xs][usable] - np.nanmedian(around_it[:, usable], axis=0)
                                for image, around_it in zip((light, current), beside))
    return float(np.median(light_over / current_over))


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
