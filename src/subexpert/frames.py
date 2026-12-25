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

"""Raw frames as capture software writes them: 16-bit FITS or XISF, selected by the ``IMAGETYP``, ``OBJECT`` and ``FILTER`` headers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from . import xisf

FULL_SCALE = 65535.0
_FITS = (".fit", ".fits", ".fts")
_SUFFIXES = (*_FITS, ".xisf")


class PixelError(ValueError):
    """A frame whose pixels are not the camera's own unsigned 16-bit counts."""


@dataclass(frozen=True)
class RawFrame:
    path: Path
    header: fits.Header

    @property
    def filter_name(self) -> str:
        return str(self.header.get("FILTER", "")).strip()


def is_xisf(path) -> bool:
    return Path(path).suffix.lower() == ".xisf"


def read_header(path) -> fits.Header:
    return xisf.read_header(path) if is_xisf(path) else fits.getheader(path)


def read_pixels(path) -> np.ndarray:
    """The pixels of a FITS or XISF file as it states them."""
    return xisf.read(path)[0] if is_xisf(path) else fits.getdata(path)


def _listed(folder: Path) -> list[Path]:
    """The frames of a folder. An XISF file beside a FITS file of its name is that file's copy, not a second frame."""
    found = [p for p in folder.iterdir()
             if p.suffix.lower() in _SUFFIXES and not p.name.startswith(".")]  # a Mac's "._" companions
    stems = {p.stem for p in found if not is_xisf(p)}
    return [p for p in found if not (is_xisf(p) and p.stem in stems)]


def scan(sources, *, imagetyp: str, obj: str | None = None) -> list[RawFrame]:
    """The frames of one type among ``sources`` (files, or folders searched one level deep), sorted by path."""
    paths = []
    for source in map(Path, sources):
        if source.is_dir():
            paths += _listed(source)
        else:
            paths.append(source)
    # named one by one, as a shell's pattern does, a FITS file and its XISF copy are still one frame
    fits_named = {(p.resolve().parent, p.stem) for p in paths if not is_xisf(p)}
    paths = [p for p in paths if not (is_xisf(p) and (p.resolve().parent, p.stem) in fits_named)]
    found, seen = [], set()
    for path in sorted(set(paths)):
        if (resolved := path.resolve()) in seen:  # one file given twice, spelled two ways
            continue
        seen.add(resolved)
        try:
            header = read_header(path)
        except xisf.XisfError:  # it names the file itself
            raise
        except OSError as error:
            raise OSError(f"{path}: {error}") from error
        if _type(header) != imagetyp:
            continue
        if obj is not None and str(header.get("OBJECT", "")).strip() != obj:
            continue
        found.append(RawFrame(path, header))
    return found


def _type(header) -> str:
    """``IMAGETYP`` in one word: capture programs also write "Light Frame", "Flat Field" and the like."""
    return str(header.get("IMAGETYP", "")).strip().upper().removesuffix(" FRAME").removesuffix(" FIELD")


def is_master(header) -> bool:
    """Whether a frame is a calibration master built by ``subexpert-masters``."""
    return _type(header).startswith("MASTER ")


def read_raw(path) -> np.ndarray:
    """The frame's pixels as stored ADU (``uint16``)."""
    data = read_pixels(path)
    if data.ndim != 2:
        raise PixelError(f"{path} is not a monochrome frame of two dimensions")
    if data.dtype != np.uint16:  # anything else is converted only when no value changes
        if data.dtype.kind == "f":
            raise PixelError(f"{path} has floating point pixels, not a camera's raw counts")
        if data.size and (data.min() < 0 or data.max() > FULL_SCALE):
            raise PixelError(f"{path} has pixel values that do not fit in 16 bits")
    return data.astype(np.uint16)


def to_unit(adu: np.ndarray) -> np.ndarray:
    return adu.astype(np.float32) / np.float32(FULL_SCALE)


def read_data(path) -> np.ndarray:
    """The frame's pixels as ``float32`` in the 0 to 1 scale (ADU / 65535)."""
    return to_unit(read_raw(path))
