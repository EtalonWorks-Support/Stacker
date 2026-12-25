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

"""A star table of the whole sky is too large to load: read only the stars around one point from it.

Such a file is a FITS binary table that says ``SKYBAND`` in its table header, the height in degrees of the declination
bands it is sorted by. Its rows are ``ra`` and ``dec`` as integer microdegrees and ``j_m`` as integer millimagnitudes,
ordered by band from the south pole and, within a band, by which of the band's equal steps of RA they fall in: as many
steps as make each about ``SKYBAND`` degrees wide on the sky.

The all-sky table may come in ``BANDS``, one file for each stretch of declination, which says ``DECMIN`` and ``DECMAX``
in its table header. A folder of them reads as one table.
"""

import shlex
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from .names import FETCH, PRODUCT


_ROW = np.dtype([("ra", ">i4"), ("dec", ">i4"), ("j_m", ">i2")])
_COLUMNS = (("ra", "J", 1e-6), ("dec", "J", 1e-6), ("j_m", "I", 1e-3))     # name, FITS form and scale
_DEGREE = 1_000_000          # microdegrees
FORMAT = 1                   # the version of this layout: a released file says CATFMT, a table of one's own need not
# the files a released table comes in, named for their lower edge, south to north
BANDS = {"s90": (-90, -60), "s60": (-60, -30), "s30": (-30, 0), "n00": (0, 30), "n30": (30, 60), "n60": (60, 90)}


class LayoutError(ValueError):
    """A file that says it is a sorted sky table and is not laid out as one."""


def band_of(path) -> float | None:
    """The height of the bands of a sorted sky table, or None where ``path`` is some other file."""
    if not str(path).lower().endswith((".fits", ".fit")):
        return None
    with fits.open(path) as hdul:
        header = hdul[1].header if len(hdul) > 1 else {}
        if "SKYBAND" not in header:
            return None
        if header.get("CATFMT", FORMAT) != FORMAT:
            raise LayoutError(f"{path} is a star catalogue of format {header['CATFMT']}; this {PRODUCT} reads format "
                              f"{FORMAT}: update {PRODUCT}, or get a catalogue of format {FORMAT}")
        found = tuple((header.get(f"TTYPE{n}"), header.get(f"TFORM{n}"), header.get(f"TSCAL{n}")) for n in (1, 2, 3))
        if header["NAXIS1"] != _ROW.itemsize or found != _COLUMNS:
            raise LayoutError(f"{path} says it is a sorted sky table but does not have that layout "
                              "(was it written again by another program?)")
        if Path(path).stat().st_size < hdul[1].fileinfo()["datLoc"] + header["NAXIS1"] * header["NAXIS2"]:
            raise LayoutError(f"{path} is cut short: fewer rows than its header says")
        return header["SKYBAND"]


def _files(path) -> list:
    """The sorted tables at ``path``: the file, or those in the folder, each with the declinations it holds."""
    path = Path(path)
    found = []
    for file in sorted(path.iterdir()) if path.is_dir() else [path]:
        if file.name.startswith(".") or file.is_dir():
            continue
        try:
            if band_of(file) is None:
                continue
        except OSError as error:
            raise OSError(f"{file}: {error}") from error
        with fits.open(file) as hdul:
            found.append((file, hdul[1].header.get("DECMIN", -90), hdul[1].header.get("DECMAX", 90)))
    found.sort(key=lambda entry: entry[1])
    for (one, _, high), (other, low, _) in zip(found, found[1:]):
        if low < high:
            raise LayoutError(f"two tables cover the same declinations: {one.name} and {other.name}; keep one of them")
    return found


def version(path) -> dict | None:
    """The catalogue name, version and format that the sorted table or folder of bands at ``path`` declares."""
    found = []
    for file, _, _ in _files(path):
        header = fits.getheader(file, 1)
        if "CATVER" in header:
            found.append((str(header.get("CATALOG", "")), str(header["CATVER"]), int(header.get("CATFMT", FORMAT))))
    if not found:
        return None
    names, versions, formats = (sorted(set(column)) for column in zip(*found))
    return {"name": ", ".join(names), "version": ", ".join(versions), "format": formats[0]}


def check_cover(path, regions) -> None:
    """Refuse a table at ``path`` that lacks a band one of ``regions``, ``(ra, dec, radius)``, reaches into."""
    held = [(low, high) for _, low, high in _files(path)]
    needed = [name for name, (low, high) in BANDS.items()
              if any(dec - radius < high and dec + radius > low for _, dec, radius in regions)
              and not any(a <= low and b >= high for a, b in held)]
    if needed:
        one_file = not Path(path).is_dir()
        folder = Path(path).parent if one_file else Path(path)
        stretches = ", ".join(f"{name} (declination {BANDS[name][0]} to {BANDS[name][1]})" for name in needed)
        short = f"the star table at {path} lacks" if held else f"{path} holds no star table bands: the field needs"
        raise LayoutError(f"{short} the band{'s' * (len(needed) > 1)} {stretches}; "
                          f"get {'them' if len(needed) > 1 else 'it'} with "
                          f"{FETCH} --out {shlex.quote(str(folder))} --bands {' '.join(needed)}"
                          + (", and give --catalogue the folder, not one file" if one_file else ""))


def read_region(path, ra: float, dec: float, radius: float) -> Table:
    """The stars closer than ``radius`` degrees to ``(ra, dec)`` in the table or folder of bands at ``path``."""
    check_cover(path, [(ra, dec, radius)])
    return vstack([read_cone(file, ra, dec, radius) for file, low, high in _files(path)
                   if dec - radius < high and dec + radius > low])


def _separation(ra, dec, ra0: float, dec0: float):
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    hav = np.sin((dec - dec0) / 2) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1))))


def read_cone(path, ra: float, dec: float, radius: float) -> Table:
    """The stars of the sorted sky table at ``path`` closer than ``radius`` degrees to ``(ra, dec)``."""
    with fits.open(path) as hdul:
        height, start, count = hdul[1].header["SKYBAND"], hdul[1].fileinfo()["datLoc"], hdul[1].header["NAXIS2"]
    rows = np.memmap(path, _ROW, "r", offset=start, shape=(count,))
    bands = round(180 / height)
    ra %= 360

    def band(row) -> int:
        return min(int((int(row["dec"]) + 90 * _DEGREE) // round(height * _DEGREE)), bands - 1)

    # the half width in RA of the cone, at its widest; the whole circle where it takes in a pole
    reach = 180.0
    if abs(dec) + radius < 90:
        reach = np.degrees(np.arcsin(min(1.0, np.sin(np.radians(radius)) / np.cos(np.radians(dec)))))
    found = []
    first = int(np.clip((dec - radius + 90) // height, 0, bands - 1))
    last = int(np.clip((dec + radius + 90) // height, 0, bands - 1))
    for number in range(first, last + 1):
        low = bisect_left(rows, number, key=band)
        high = bisect_right(rows, number, lo=low, key=band)
        middle = np.radians(-90 + (number + 0.5) * height)
        steps = max(1, round(360 * np.cos(middle) / height))

        def step(row) -> int:
            return min(int(int(row["ra"]) / (360 * _DEGREE) * steps), steps - 1)

        # a step more on each side: a star on a step's edge may have been counted into its neighbour
        west, east = int((ra - reach) // (360 / steps)) - 1, int((ra + reach) // (360 / steps)) + 1
        if east - west + 1 >= steps:
            spans = [(0, steps - 1)]
        elif west % steps <= east % steps:
            spans = [(west % steps, east % steps)]
        else:
            spans = [(0, east % steps), (west % steps, steps - 1)]
        for west, east in spans:
            begin = bisect_left(rows, west, lo=low, hi=high, key=step)
            end = bisect_right(rows, east, lo=begin, hi=high, key=step)
            found.append(np.array(rows[begin:end]))
    near = np.concatenate(found) if found else np.zeros(0, _ROW)
    positions = near["ra"] / _DEGREE, near["dec"] / _DEGREE
    inside = _separation(*positions, ra, dec) < radius
    return Table({"ra": positions[0][inside], "dec": positions[1][inside], "j_m": near["j_m"][inside] / 1000})
