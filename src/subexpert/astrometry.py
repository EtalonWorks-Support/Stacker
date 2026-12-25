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

"""The WCS of the reference frame: its stars matched to a local star table, starting from the header pointing. Nothing here makes a network call."""

from dataclasses import dataclass

from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points
import astropy.units as u
from scipy.spatial import cKDTree
from scipy.stats import binom, f as f_distribution

from . import catalogue, patterns, register

# the catalogue tables read: RA, Dec, their proper motions (mas/yr, the RA one times cos Dec; None where the catalogue
# has none) and a magnitude, with the epoch of the positions
# The layouts with proper motions come first: UCAC4 also carries a 2MASS Jmag, and a cross-matched Gaia table a j_m.
_LAYOUTS = (("RAJ2000", "DEJ2000", "pmRA", "pmDE", "f.mag", 2000.0),      # UCAC4 as VizieR serves it
            ("ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", 2016.0),    # Gaia DR3
            ("ra", "dec", None, None, "j_m", 2000.0),                     # 2MASS PSC, from IRSA's query service
            ("ra", "decl", None, None, "j_m", 2000.0),                    # and from its bulk files
            ("RAJ2000", "DEJ2000", None, None, "Jmag", 2000.0))           # 2MASS as VizieR serves it
_NULLS = ("", "\\N", "null")   # how a missing value is written in a column Astropy then reads as text
_SIP_DEGREE = 3
_BENT_STARS = 30          # from this many, curvature of the field is looked for in what a linear fit leaves over
_BENT_CHANCE, _BENT_PX = 1e-4, 0.3   # it counts when this unlikely to be scatter, and this large somewhere
_SCALE_TOLERANCE = 0.25   # how far the header's SCALE may be from the truth
_POINTING_REACH = 0.25    # frame widths the header's RA and DEC may be off and still be found
_MATCH_PX = 2.0           # a detection this close to a catalogue star is that star
_PATTERN_STARS = 30       # the brightest detections whose triangles are looked for (patterns)
_CELLS, _PER_CELL = 5, 3  # the second try takes at most so many from each cell of a grid on the frame
_CATALOGUE_MOST = 6000    # the brightest catalogue stars searched near the pointing: enough for any frame
_REFITS = 12              # at most: each takes in catalogue stars the header's pointing had cut off
# A solution is accepted on these grounds only, however it was found
_CHANCE = 1e-9            # the probability of as many matches by chance
_MIN_SOLVED = 20          # stars matched
_MEDIAN_SIGMA_PX = 0.3    # the standard error of the fit over the frame, median
_WORST_SIGMA_PX = 0.6     # and largest
# an accepted solution with fewer stars or a looser fit than these is wrong more often, and says so
_DOUBT_STARS = 35
_DOUBT_SIGMA_PX = 0.24    # median standard error


class AstrometryError(ValueError):
    """The frame's stars do not match the catalogue."""


@dataclass(frozen=True)
class Solution:
    wcs: WCS
    n_matched: int
    median_residual_arcsec: float
    warning: str | None = None     # why the coordinates deserve a check, where they do


def search_region(header, shape) -> tuple[float, float, float]:
    """RA, Dec and radius (degrees) that hold every catalogue star ``solve`` may look at."""
    return float(header["RA"]), float(header["DEC"]), 3 * _search_radius(header, shape)


def _search_radius(header, shape) -> float:
    reach = 0.5 * np.hypot(*shape) + _POINTING_REACH * shape[1]
    return reach * float(header["SCALE"]) / 3600 * (1 + _SCALE_TOLERANCE)


def is_sorted_table(path) -> bool:
    """Whether ``path`` is a sorted sky table (``catalogue``), of which only a region is read: a file, or a folder of
    its bands."""
    try:
        return Path(path).is_dir() or catalogue.band_of(path) is not None
    except catalogue.LayoutError as error:
        raise AstrometryError(str(error)) from error
    except OSError as error:
        raise OSError(f"{path}: {error}") from error


def check_cover(path, regions) -> None:
    """Refuse a sorted sky table that lacks a band one of ``regions`` (see ``search_region``) reaches into."""
    try:
        catalogue.check_cover(path, regions)
    except catalogue.LayoutError as error:
        raise AstrometryError(str(error)) from error


def catalogue_version(path) -> dict | None:
    """The name, version and format a released sorted sky table declares; None for any other catalogue."""
    return catalogue.version(path) if is_sorted_table(path) else None


def read_table(path, near=None) -> Table:
    """The catalogue file at ``path``: any table Astropy reads, and IRSA's ``.tbl`` (IPAC) files.

    Of a sorted sky table (``catalogue``) only the stars in the region ``near``, ``(ra, dec, radius)``, are read."""
    if near is not None and is_sorted_table(path):
        try:
            return catalogue.read_region(path, *near)
        except catalogue.LayoutError as error:
            raise AstrometryError(str(error)) from error
    try:
        return Table.read(path, format="ascii.ipac") if str(path).lower().endswith(".tbl") else Table.read(path)
    except (OSError, MemoryError):
        raise
    except Exception as error:  # Astropy's readers raise many kinds for a file that is not a table
        raise AstrometryError(f"{path}: cannot read the star table: {error}") from error


def _numbers(table, name: str) -> np.ndarray:
    """Column ``name`` as floats, NaN where the value is missing."""
    column = np.ma.asarray(table[name])
    if column.dtype.kind in "US":
        text = np.char.strip(np.ma.filled(column, "").astype(str))
        column = np.where(np.isin(text, _NULLS), "nan", text)
    try:
        return np.ma.filled(np.ma.asarray(column).astype(float), np.nan)
    except ValueError as error:
        raise AstrometryError(f"catalogue column {name} holds a value that is not a number: {error}") from error


def check_columns(table) -> tuple:
    """The names and epoch of the columns to read, from the first of ``_LAYOUTS`` that ``table`` has."""
    for *names, epoch in _LAYOUTS:
        # VizieR's "f.mag" may come through as "f_mag"
        names = [n if n is None or n in table.colnames else n.replace(".", "_") for n in names]
        if all(n is None or n in table.colnames for n in names):
            return *names, epoch
    raise AstrometryError("the catalogue needs the columns of 2MASS (ra, dec, j_m or RAJ2000, DEJ2000, Jmag), "
                              "UCAC4 (RAJ2000, DEJ2000, pmRA, pmDE, f.mag) or Gaia DR3")


def _positions(table, date_obs: str):
    """RA and Dec (degrees) at the observation date, brightest first, from a table with one of ``_LAYOUTS``."""
    ra_name, dec_name, pmra_name, pmdec_name, magnitude, epoch = check_columns(table)
    order = np.argsort(_numbers(table, magnitude), kind="stable")     # a missing magnitude (NaN) sorts last
    years = Time(date_obs, format="isot", scale="utc").jyear - epoch
    ra, dec, pmra, pmdec = (np.zeros(len(order)) if name is None
                            else _numbers(table, name)[order]
                            for name in (ra_name, dec_name, pmra_name, pmdec_name))
    dec_now = dec + np.nan_to_num(pmdec) * years / 3.6e6
    return ra + np.nan_to_num(pmra) * years / 3.6e6 / np.cos(np.radians(dec)), dec_now


def _guess(header, shape, angle: float, parity: int) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [float(header["RA"]), float(header["DEC"])]
    wcs.wcs.crpix = [(shape[1] + 1) / 2, (shape[0] + 1) / 2]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    wcs.wcs.cd = float(header["SCALE"]) / 3600 * np.array([[c, -s], [s, c]]) @ np.diag([parity, 1])
    return wcs


def solve(found, table, header, shape, *, date_obs: str) -> Solution:
    """Fit a TAN WCS (with SIP terms where the field is found curved) to the detected stars ``found``.

    The header's ``RA``, ``DEC`` and ``SCALE`` say where to look and how large; they need not be exact. The camera angle
    and the parity are found from the shapes of star triangles (``patterns``). A transform that is not supported by
    enough stars, or not fixed well enough by them, is refused rather than returned."""
    ra, dec = _positions(table, date_obs)
    height, width = shape
    guess = _guess(header, shape, 0.0, 1)          # north up: the plane the catalogue is laid out on, in pixels
    centre = SkyCoord(*guess.wcs.crval, unit="deg")
    reach = 0.5 * np.hypot(*shape) + _POINTING_REACH * width
    radius = _search_radius(header, shape)
    separation = SkyCoord(ra * u.deg, dec * u.deg).separation(centre).deg
    near = np.flatnonzero(separation < radius)[:_CATALOGUE_MOST]           # brightest first
    if near.size < _MIN_SOLVED:
        raise AstrometryError(f"only {near.size} catalogue stars near the header pointing: {_MIN_SOLVED} are needed")
    around = np.flatnonzero(separation < 3 * radius)[:4 * _CATALOGUE_MOST]
    gx, gy = guess.world_to_pixel_values(ra[near], dec[near])
    plane = np.stack([gx - (width - 1) / 2, gy - (height - 1) / 2], 1)
    # enough catalogue stars for the area searched to hold as many as are taken from the frame, and some over
    searched = int(np.clip(_PATTERN_STARS * 1.3 * np.pi * (reach * (1 + _SCALE_TOLERANCE)) ** 2 / (width * height), 40, 150))
    # saturated stars are the brightest there are, and take part in finding the pattern, though not in the fit
    located = np.stack([np.concatenate([found.saturated_x, found.x]), np.concatenate([found.saturated_y, found.y])], 1)
    for detected in (located, _spread(located, shape)):
        for start in patterns.candidates(plane, detected, scale_tolerance=_SCALE_TOLERANCE,
                                         detected_stars=_PATTERN_STARS, catalogue_stars=searched):
            for distortion in (True, False):
                solution = _refine(start, plane, ra[near], dec[near], (ra[around], dec[around]), found, guess, shape,
                                   distortion)
                if solution is not None:
                    return solution
    raise AstrometryError("the stars found do not convincingly match the catalogue near the header pointing")


def _spread(located: np.ndarray, shape) -> np.ndarray:
    """``located`` with at most ``_PER_CELL`` from each cell of the grid, brightest first: a clump of bright things that
    are not stars (the galaxies of a cluster, the knots of a nebula) then cannot fill the list."""
    cell = np.clip((located / (shape[1], shape[0]) * _CELLS).astype(int), 0, _CELLS - 1)
    taken = np.zeros((_CELLS, _CELLS), int)
    keep = []
    for i, (column, row) in enumerate(cell):
        if taken[row, column] < _PER_CELL:
            keep.append(i)
        taken[row, column] += 1
    return located[keep]


def _pairs(px, py, found, radius: float):
    """``(catalogue, detection)`` index arrays of the pairs within ``radius``, each star used once."""
    if not found.x.size:
        return np.zeros(0, int), np.zeros(0, int)
    px, py = np.nan_to_num(px, nan=1e12), np.nan_to_num(py, nan=1e12)
    distance, index = cKDTree(np.stack([found.x, found.y], 1)).query(np.stack([px, py], 1), distance_upper_bound=radius)
    close = np.flatnonzero(np.isfinite(distance))
    close = close[np.argsort(distance[close], kind="stable")]
    _, first = np.unique(index[close], return_index=True)
    keep = close[first]
    return keep, index[keep]


def _refine(start, plane, ra, dec, every, found, guess, shape, distortion: bool) -> Solution | None:
    """The WCS that the candidate transform ``start`` leads to, or None where it does not meet the acceptance rules."""
    height, width = shape
    design = np.column_stack([plane, np.ones(len(plane))])
    transform = start
    for radius in (6.0, 4.0, 3.0, _MATCH_PX):
        px, py = transform @ design.T
        keep, index = _pairs(px, py, found, radius)
        if keep.size < _MIN_SOLVED // 2:
            return None
        transform = np.linalg.lstsq(design[keep], np.stack([found.x[index], found.y[index]], 1), rcond=None)[0].T

    # the sky position of the frame's middle, about which the projection is fitted
    half = np.array([(width - 1) / 2, (height - 1) / 2])
    at = np.linalg.solve(transform[:, :2], half - transform[:, 2]) + half
    middle = SkyCoord(*guess.pixel_to_world_values(*at), unit="deg")
    used = None
    for _ in range(_REFITS):
        x, y = found.x[index], found.y[index]
        world = SkyCoord(ra[keep] * u.deg, dec[keep] * u.deg)
        wcs = fit_wcs_from_points((x, y), world, projection="TAN", proj_point=middle)
        fx, fy = wcs.world_to_pixel_values(ra[keep], dec[keep])
        bent = keep.size >= _BENT_STARS and _curved(x, y, x - fx, y - fy, shape)
        sip = distortion and bent  # distortion terms fitted to a flat field only fit its noise
        if sip:
            wcs = fit_wcs_from_points((x, y), world, projection="TAN", proj_point=middle, sip_degree=_SIP_DEGREE)
        middle = SkyCoord(*wcs.pixel_to_world_values(*half), unit="deg")
        # every catalogue star around the frame as now solved: the header pointing may have cut some off
        corner = middle.separation(SkyCoord(*wcs.pixel_to_world_values(0, 0), unit="deg")).deg
        around = SkyCoord(every[0] * u.deg, every[1] * u.deg).separation(middle).deg < 1.2 * corner
        ra, dec = every[0][around], every[1][around]
        fx, fy = wcs.world_to_pixel_values(ra, dec)
        keep, index = _pairs(fx, fy, found, _MATCH_PX)
        if keep.size < _MIN_SOLVED:
            return None
        if used is not None and np.array_equal(used, index):  # the fit has taken in every star it will
            break
        used = index

    if bent and not sip:          # the field is curved, and a solution without distortion terms is wrong somewhere
        return None
    inside = np.sum((fx > 0) & (fx < width - 1) & (fy > 0) & (fy < height - 1))
    chance = -np.expm1(-inside * np.pi * _MATCH_PX ** 2 / (width * height))
    if binom.sf(keep.size - 4, len(found.x) - 3, chance) > _CHANCE:      # three of them made the transform
        return None
    x, y = found.x[index], found.y[index]
    median, worst = _standard_error(x, y, np.hypot(fx[keep] - x, fy[keep] - y), shape, _SIP_DEGREE if sip else 1)
    if median > _MEDIAN_SIGMA_PX or worst > _WORST_SIGMA_PX:
        return None
    wcs.pixel_shape = (width, height)
    matched = wcs.pixel_to_world(x, y)
    residual = matched.separation(SkyCoord(ra[keep] * u.deg, dec[keep] * u.deg)).arcsec
    return Solution(wcs, int(keep.size), float(np.median(residual)), _doubt(int(keep.size), median))


def _doubt(matched: int, median_sigma: float) -> str | None:
    """What makes an accepted solution less sure than most, in words."""
    reasons = []
    if matched < _DOUBT_STARS:
        reasons.append(f"only {matched} stars matched")
    if median_sigma > _DOUBT_SIGMA_PX:
        reasons.append(f"the fit's standard error is {median_sigma:.2f} px")
    return f"check the coordinates before relying on them: {' and '.join(reasons)}" if reasons else None


def _curved(x, y, rx, ry, shape) -> bool:
    """Whether what a linear fit leaves over, ``(rx, ry)`` at ``(x, y)``, has the shape of a field distortion."""
    height, width = shape
    u_, v_ = 2 * x / width - 1, 2 * y / height - 1
    cubic = np.column_stack([u_ ** i * v_ ** j for i in range(4) for j in range(4 - i)])
    flat = np.column_stack([np.ones_like(u_), u_, v_])
    left = np.column_stack([rx, ry])
    fitted = [d @ np.linalg.lstsq(d, left, rcond=None)[0] for d in (flat, cubic)]
    linear, curved = (float(np.sum((left - model) ** 2)) for model in fitted)
    extra, free = 2 * (cubic.shape[1] - flat.shape[1]), 2 * (len(x) - cubic.shape[1])
    if curved <= 0 or free <= 0:
        return False
    ratio = (linear - curved) / extra / (curved / free)
    return bool(f_distribution.sf(ratio, extra, free) < _BENT_CHANCE
                and np.hypot(*(fitted[1] - fitted[0]).T).max() > _BENT_PX)


def _standard_error(x, y, residual, shape, degree: int) -> tuple[float, float]:
    """Median and largest standard error, over the frame, of a polynomial fit of ``degree`` to stars at ``(x, y)`` with
    these residuals: large where the stars are few, scattered about the fit, or do not reach that part of the frame."""
    height, width = shape
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]

    def design(a, b):
        u_, v_ = 2 * a / width - 1, 2 * b / height - 1
        return np.column_stack([u_ ** i * v_ ** j for i, j in powers])

    stars = design(x, y)
    variance = np.sum(residual ** 2) / max(2 * len(x) - 2 * len(powers), 1)
    gx, gy = np.meshgrid(np.linspace(0, width - 1, 5), np.linspace(0, height - 1, 5))
    grid = design(gx.ravel(), gy.ravel())
    leverage = np.einsum("ij,jk,ik->i", grid, np.linalg.pinv(stars.T @ stars), grid)
    error = np.sqrt(2 * variance * leverage)
    return float(np.median(error)), float(error.max())
