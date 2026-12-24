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

"""Raw frames as capture software writes them: 16-bit FITS, selected by the ``IMAGETYP``, ``OBJECT`` and ``FILTER`` headers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

FULL_SCALE = 65535.0
_SUFFIXES = (".fit", ".fits", ".fts")


@dataclass(frozen=True)
class RawFrame:
    path: Path
    header: fits.Header

    @property
    def filter_name(self) -> str:
        return str(self.header.get("FILTER", "")).strip()


def scan(sources, *, imagetyp: str, obj: str | None = None) -> list[RawFrame]:
    """The frames of one type among ``sources`` (files, or folders searched one level deep), sorted by path."""
    paths = []
    for source in map(Path, sources):
        if source.is_dir():
            paths += [p for p in source.iterdir() if p.suffix.lower() in _SUFFIXES]
        else:
            paths.append(source)
    found = []
    for path in sorted(set(paths)):
        try:
            header = fits.getheader(path)
        except OSError as error:
            raise OSError(f"{path}: {error}") from error
        if str(header.get("IMAGETYP", "")).strip().upper() != imagetyp:
            continue
        if obj is not None and str(header.get("OBJECT", "")).strip() != obj:
            continue
        found.append(RawFrame(path, header))
    return found


def read_raw(path) -> np.ndarray:
    """The frame's pixels as stored ADU (``uint16``)."""
    return fits.getdata(path).astype(np.uint16)


def to_unit(adu: np.ndarray) -> np.ndarray:
    return adu.astype(np.float32) / np.float32(FULL_SCALE)


def read_data(path) -> np.ndarray:
    """The frame's pixels as ``float32`` in the 0 to 1 scale (ADU / 65535)."""
    return to_unit(read_raw(path))
