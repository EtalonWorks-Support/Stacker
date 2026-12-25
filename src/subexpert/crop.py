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

"""The rectangle of the masters that autocrop keeps."""

import numpy as np

_STEP = 4  # px: the rectangle is found on blocks of this size, all of whose pixels must be kept


def largest_rectangle(keep: np.ndarray, step: int = _STEP) -> tuple[slice, slice]:
    """The ``(rows, columns)`` of the largest upright rectangle of ``keep`` that is true throughout, to ``step`` px."""
    rows, columns = keep.shape[0] // step, keep.shape[1] // step
    blocks = keep[:rows * step, :columns * step].reshape(rows, step, columns, step).all(axis=(1, 3))
    heights = np.zeros(columns, int)
    best, box = 0, None
    for row in range(rows):
        heights = np.where(blocks[row], heights + 1, 0)
        open_bars = []  # (first column, height), heights rising
        for column, height in enumerate([*heights.tolist(), 0]):
            start = column
            while open_bars and open_bars[-1][1] >= height:
                start, tall = open_bars.pop()
                if tall * (column - start) > best:
                    best, box = tall * (column - start), (row + 1 - tall, row + 1, start, column)
            open_bars.append((start, height))
    if box is None:
        raise ValueError("there is no rectangle to keep")
    top, bottom, left, right = (v * step for v in box)
    return slice(top, bottom), slice(left, right)
