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

"""What a run needs of memory, estimated from the frame size and the counts before any work."""

_PROGRAM = 0.6e9  # the interpreter and libraries of the main process
_STRIP = 4 * 258  # bytes a pixel of one strip of one frame takes, per pixel of the frame's width


def peak_bytes(width: int, height: int, *, lights: int, calibration: int, rejection: str = "noise-model",
               drizzle: float = 0) -> int:
    """The most memory a run holds at once, not counting files mapped from disk, which the system can drop and read
    again. ``lights`` is the number in the filter with the most and ``calibration`` the number of frames in the largest
    set of bias, dark or flat frames; ``drizzle`` is the scale of a drizzled master, 0 for none. The coefficients were
    fitted to measured runs."""
    pixels, strip = width * height, width * _STRIP
    workers = _PROGRAM + 4 * 25 * pixels                  # four frames calibrated at once
    masters = _PROGRAM + calibration * (2 * pixels + 3 * strip)   # the raw stack and its clipped mean
    copies = 11 if rejection == "winsorized" else 7        # of the strip of every frame held at once
    combined = 1.0e9 + lights * (3 * pixels + copies * strip)  # and the sky meshes and coverage flags
    finer = 1.0e9 + pixels * (60 + 8 * drizzle ** 2) if drizzle else 0   # a frame's pixel map, and the finer grid
    return int(max(workers, masters, combined, finer))
