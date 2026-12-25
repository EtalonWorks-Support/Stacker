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

"""subexpert-match: blur chosen filters' masters to one point spread function, so combined colours have no rims.

The matched files are new files beside nothing they replace, and are for pictures: blurring correlates the noise of
neighbouring pixels and changes the point spread function, so do not measure from them or model it from them."""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import signal

from . import __version__, history, pipeline, psfmatch, stars, stopping
from .names import COMMAND, MATCH
from .publishing import publish

_MIN_FILTERS = 2
_MIN_STARS = 5          # fewer usable stars in any filter give no PSF
_NODE_STARS = 12        # a part of the field with fewer borrows its nearest neighbours
_STARS_PER_NODE = 150
_AUTO_GRIDS = (5, 3)
_PER_NODE = 4           # usable stars for each part before auto divides the field that finely (parts borrow up to 12)
_MAX_GRID = 7
_KERNEL_MAX = 24        # px, the widest kernel radius
_SAME_STAR_PX = 3.0
_NO_DATA = 8            # subexpert's mask bit
_REACHED_NO_DATA = 16   # added: part of the kernel fell where the master holds nothing
_SPREAD = 0.01          # a mask bit goes to every pixel that takes this part of its value from a marked one
_MARGIN = 0.02          # px^2: covariance an extra blur must exceed to be worth it, as a part of the target's
# what counts as matched, between a filter's measured PSF and the target's
_LIMITS = {"width_ratio": (0.98, 1.02), "elongation_difference": (0.0, 0.02), "r80_ratio": (0.97, 1.03),
           "r95_ratio": (0.95, 1.05)}
_SAID = {"width_ratio": "width {:.3f} of the target's", "elongation_difference": "elongation differs by {:.3f}",
         "r80_ratio": "radius of 80% of the light {:.3f} of the target's",
         "r95_ratio": "wing radius (95% of the light) {:.3f} of the target's"}
_WARNING = ("matched files are blurred and their noise is correlated between neighbouring pixels: they are for pictures, "
            "not for measurement, science or point spread function modelling; use the original masters for those")
_COVERAGE = ("not written: a matched pixel is a weighted mean of many pixels, so no count of frames describes it; the "
             "original master's coverage applies to the original only")
_EXITS = {"ok": (0, "done"), "internal": (1, "anything unforeseen"), "usage": (2, "the command line cannot be read"),
          "inputs": (3, "a report or master cannot be used, too few stars, or an output exists"),
          "settings": (5, "an option's value or combination cannot be used"), "io": (7, "a file cannot be read or written")}


class MatchError(ValueError):
    """The masters cannot be matched; ``code`` names the kind of failure."""

    def __init__(self, message: str, code: str = "inputs"):
        super().__init__(message)
        self.code = code


def _say(message: str) -> None:
    print(f"{MATCH}: {message}", file=sys.stderr, flush=True)


def _read(path: Path):
    with fits.open(path, memmap=False) as hdul:
        data, header = hdul[0].data, hdul[0].header.copy()
    if data is None or data.ndim != 2:
        raise MatchError(f"{path} holds no two-dimensional image")
    return data, header


def _masters(report: Path, filters: list, target) -> tuple[str, dict]:
    """The object's name and each chosen filter's master, after the checks that need no pixels."""
    if len(set(filters)) < _MIN_FILTERS or len(set(filters)) != len(filters):
        raise MatchError("--filters must name at least two different filters", "settings")
    try:
        content = json.loads(report.read_text())
        listed, obj = content["filters"], str(content["object"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MatchError(f"{report} is not a {COMMAND} report: {error}") from error
    unknown = [name for name in filters if name not in listed]
    if unknown:
        raise MatchError(f"the report has no filter {', '.join(unknown)}; it has {', '.join(listed)}", "settings")
    if target is not None and target not in filters:
        raise MatchError(f"--target must be one of the chosen filters, not {target!r}", "settings")
    paths = {}
    for name in filters:
        # beside the report first: a listed path can be relative to the folder subexpert ran in, and name other files here
        path = report.parent / Path(listed[name]["master"]).name
        if not path.is_file():
            path = Path(listed[name]["master"])
        if not path.is_file():
            raise MatchError(f"no {name} master at {listed[name]['master']} or beside the report")
        header = fits.getheader(path)
        if header.get("PSFMATCH"):
            raise MatchError(f"{path} is matched already: match the original masters")
        if paths and (header["NAXIS1"], header["NAXIS2"]) != shape:
            raise MatchError(f"{path} is not of the other masters' size")
        shape = (header["NAXIS1"], header["NAXIS2"])
        paths[name] = path
    return obj, paths


def _beside(path: Path, kind: str) -> Path | None:
    other = path.with_name(f"{path.stem}_{kind}.fits")
    return other if other.is_file() else None


def _saturated(path: Path) -> np.ndarray | None:
    mask = _beside(path, "mask")
    if mask is None:
        return None
    data, header = _read(mask)
    return data & int(header["MASKSAT"]) > 0 if "MASKSAT" in header else None


def _detect(image: np.ndarray) -> stars.Stars:
    return stars.resolved(stars.detect(image))


class _Measured:
    """One filter's stars and their cutouts."""

    def __init__(self, image, found, chosen, half, width):
        self.found = found
        self.cut, self.used = psfmatch.cutouts(image, found, chosen, half, width)
        self.x, self.y = found.x[self.used], found.y[self.used]

    def near(self, centre, box, count: int) -> np.ndarray:
        """The stars of the part ``box`` of the field, brightest first, or the ``count`` nearest ``centre``."""
        x0, x1, y0, y1 = box
        inside = np.flatnonzero((self.x >= x0) & (self.x < x1) & (self.y >= y0) & (self.y < y1))
        if inside.size < count:
            inside = np.argsort(np.hypot(self.x - centre[0], self.y - centre[1]))[:count]
        return inside[:_STARS_PER_NODE]


def _measure(paths: dict) -> tuple[dict, int, float, bool]:
    """Each filter's star cutouts, their half size, the widest filter's median star width, and whether every filter's
    PSF comes from the same stars."""
    found, widths = {}, {}
    for name, path in paths.items():
        image = _read(path)[0].astype(np.float32)
        found[name] = _detect(image)
        if len(found[name].x) < _MIN_STARS:
            raise MatchError(f"{name}: {len(found[name].x)} stars found, too few to measure a point spread function")
        widths[name] = float(np.median(found[name].fwhm))
        _say(f"{name}: {len(found[name].x)} stars, about {widths[name]:.2f} px wide")
    widest = max(widths.values())
    radius = _kernel_radius(widths.values())
    half = radius + max(int(math.ceil(2.5 * widest)), 12)
    out = {}
    for name, path in paths.items():
        image = _read(path)[0].astype(np.float32)
        good = psfmatch.candidates(found[name], image.shape, half, _saturated(path))
        out[name] = _Measured(image, found[name], np.flatnonzero(good), half, widest)
        if len(out[name].x) < _MIN_STARS:
            raise MatchError(f"{name}: only {len(out[name].x)} stars are bright, alone and unsaturated enough to measure "
                             f"a point spread function; {_MIN_STARS} are needed")
    # the same stars in every filter, so a difference between filters is not a difference between stars
    first = next(iter(out.values()))
    common = np.ones(len(first.x), bool)
    for other in out.values():
        common &= [np.min(np.hypot(other.x - x, other.y - y)) < _SAME_STAR_PX for x, y in zip(first.x, first.y)]
    same = bool(common.sum() >= max(_MIN_STARS, 0.5 * min(len(m.x) for m in out.values())))
    if same:
        x, y = first.x[common], first.y[common]
        for measured in out.values():
            index = [int(np.argmin(np.hypot(measured.x - a, measured.y - b))) for a, b in zip(x, y)]
            measured.cut, measured.used = measured.cut[index], measured.used[index]
            measured.x, measured.y = measured.x[index], measured.y[index]
    return out, half, widest, same


def _kernel_radius(widths) -> int:
    widths = list(widths)
    widest, narrowest = max(widths), min(widths)
    blur = math.sqrt(max(widest ** 2 - narrowest ** 2, 0))
    return int(min(max(math.ceil(2 * widest), math.ceil(2 * blur), 6), _KERNEL_MAX))


def _boxes(shape, grid: int) -> list:
    """``(centre, box)`` of each of ``grid`` x ``grid`` parts of the field, row by row."""
    ye, xe = np.linspace(0, shape[0], grid + 1), np.linspace(0, shape[1], grid + 1)
    return [(((xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2), (xe[i], xe[i + 1], ye[j], ye[j + 1]))
            for j in range(grid) for i in range(grid)]


def _psfs(measured: dict, shape, grid: int) -> list:
    """For each part of the field, each filter's PSF."""
    return [{name: psfmatch.stack_cutouts(m.cut[m.near(centre, box, _NODE_STARS)]) for name, m in measured.items()}
            for centre, box in _boxes(shape, grid)]


def _delta(radius: int) -> np.ndarray:
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1))
    kernel[radius, radius] = 1
    return kernel


def _through(psf: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    out = np.clip(signal.fftconvolve(psf, kernel, mode="same"), 0, None)
    return out / out.sum()


def _fit_node(psfs: dict, target: str, radius: int, penalties: dict) -> tuple[dict, np.ndarray | None]:
    """Each filter's kernel in one part of the field, and the covariance of the blur the target itself needs (or None).
    The target takes an extra Gaussian blur only where some filter is wider than it in some direction, which no blur of
    that filter can undo."""
    cov = {name: psfmatch.covariance(psf) for name, psf in psfs.items()}
    extra = psfmatch.common_covariance(cov[target], [c for name, c in cov.items() if name != target])
    size = np.trace(cov[target]) / 2
    needed = np.linalg.eigvalsh(extra)[-1] > _MARGIN * size

    def fit(blur):
        kernels = {}
        wanted = psfs[target]
        if blur is not None:
            kernels[target] = psfmatch.gaussian(blur, radius)
            wanted = _through(psfs[target], kernels[target])
        else:
            kernels[target] = _delta(radius)
        worst = 0.0
        for name, psf in psfs.items():
            if name == target:
                continue
            kernels[name], penalties[name] = psfmatch.solve(
                psf, wanted, radius, penalties=(penalties[name],) if name in penalties else psfmatch._LADDER)
            d = psfmatch.differences(_through(psf, kernels[name]), wanted)
            worst = max(worst, abs(d["width_ratio"] - 1) / 0.015, d["elongation_difference"] / 0.015)
        return kernels, worst

    if not needed:
        kernels, worst = fit(None)
        if worst <= 1:
            return kernels, None
    values, axes = np.linalg.eigh(extra)
    best = None
    for more in (0.01, 0.03, 0.07):     # the non-negative fit wants the target a little softer than the bare least
        blur = (axes * np.maximum(values + more * size, 0.15)) @ axes.T
        kernels, worst = fit(blur)
        if best is None or worst < best[2] - 0.1:
            best = (kernels, blur, worst)
        if worst <= 1:
            break
    if not needed:      # a miss that was not about width: blur the target only if that mends it
        plain, plain_worst = fit(None)
        if plain_worst <= best[2] + 0.1:
            return plain, None
    return best[0], best[1]


def _nodes(measured, shape, grid: int, target: str, radius: int):
    """Kernels of every part of a ``grid``, and the largest width of the extra blur they give the target."""
    penalties: dict = {}
    whole = _psfs(measured, shape, 1)[0]
    _fit_node(whole, target, radius, penalties)     # choose each filter's smoothness on all the stars
    fitted = [_fit_node(psfs, target, radius, penalties) for psfs in _psfs(measured, shape, grid)]
    blurs = [2.3548 * math.sqrt(np.linalg.eigvalsh(blur)[-1]) for _, blur in fitted if blur is not None]
    return [kernels for kernels, _ in fitted], max(blurs, default=0.0)


def _one_is_enough(measured, shape, kernels: dict, target: str, test: int) -> bool:
    """Whether one kernel per filter matches each of ``test`` x ``test`` parts of the field."""
    for psfs in _psfs(measured, shape, test):
        wanted = _through(psfs[target], kernels[target])
        for name, psf in psfs.items():
            if name != target and _misses(psfmatch.differences(_through(psf, kernels[name]), wanted)):
                return False
    return True


def _weights(n: int, grid: int) -> np.ndarray:
    """``(grid, n)``: each node's share along one axis; linear between the parts' middles, level outside them."""
    centres = (np.arange(grid) + 0.5) * n / grid - 0.5
    position = np.arange(n)
    return np.stack([np.interp(position, centres, np.eye(grid)[i]) for i in range(grid)]).astype(np.float32)


def _convolve(data: np.ndarray, kernel: np.ndarray, rows: slice, columns: slice) -> np.ndarray:
    """``data`` convolved with ``kernel``, the part ``rows`` x ``columns`` of it; nothing lies past the edges."""
    r = kernel.shape[0] // 2
    top, bottom = max(rows.start - r, 0), min(rows.stop + r, data.shape[0])
    left, right = max(columns.start - r, 0), min(columns.stop + r, data.shape[1])
    part = np.pad(data[top:bottom, left:right],
                  ((r - (rows.start - top), r - (bottom - rows.stop)), (r - (columns.start - left), r - (right - columns.stop))))
    return signal.oaconvolve(part, kernel.astype(np.float32), mode="valid")


def _apply(image, variance, mask, kernels: list, grid: int):
    """The image, variance and mask through the kernels of a ``grid``. Pixels without data stay without and lend
    nothing; each other pixel is the weighted mean of those around it that have data."""
    shape = image.shape
    finite = np.isfinite(image)
    values = np.where(finite, image, 0).astype(np.float32)
    present = finite.astype(np.float32)
    out = np.zeros(shape, np.float32)
    reached = np.zeros(shape, np.float32)
    if variance is not None:
        known = np.isfinite(variance) & finite
        spread = np.where(known, variance, 0).astype(np.float32)
        counted = known.astype(np.float32)
        out_variance = np.zeros(shape, np.float32)
    bits = [] if mask is None else [b for b in (1, 2, 4) if np.any(mask & b)]
    marked = {b: np.zeros(shape, np.float32) for b in bits}
    wy, wx = _weights(shape[0], grid), _weights(shape[1], grid)
    for j in range(grid):
        for i in range(grid):
            ys, xs = np.flatnonzero(wy[j]), np.flatnonzero(wx[i])
            rows, columns = slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)
            share = np.outer(wy[j][rows], wx[i][columns])
            kernel = kernels[j * grid + i]
            total = _convolve(present, kernel, rows, columns)
            total = np.maximum(total, 1e-6)
            out[rows, columns] += share * (_convolve(values, kernel, rows, columns) / total)
            reached[rows, columns] += share * total
            if variance is not None:
                squared = kernel ** 2
                have = np.maximum(_convolve(counted, squared, rows, columns), 1e-12)
                made = _convolve(spread, squared, rows, columns) / have * _convolve(present, squared, rows, columns)
                out_variance[rows, columns] += share * np.maximum(made, 0) / total ** 2
            for b in bits:
                lent = _convolve(((mask & b > 0) & finite).astype(np.float32), kernel, rows, columns)
                marked[b][rows, columns] += share * (lent / total)
    lost = reached < 0.05       # almost nothing under the kernel has data: keep the pixel as it was
    out = np.where(lost, values, out)
    out[~finite] = np.nan
    if variance is not None:
        out_variance = np.where(lost, spread, out_variance)
        out_variance[~known] = np.nan
    else:
        out_variance = None
    out_mask = None
    if mask is not None:
        out_mask = mask.astype(np.uint8).copy()
        for b in bits:
            out_mask[(marked[b] > _SPREAD) & finite] |= b
        out_mask[(reached < 0.99) & finite] |= _REACHED_NO_DATA
    return out, out_variance, out_mask


def _misses(found: dict) -> list:
    return [_SAID[key].format(found[key]) for key, (low, high) in _LIMITS.items() if not low <= found[key] <= high]


def _shape_of(psf: np.ndarray) -> dict:
    cov = psfmatch.covariance(psf)
    e1, e2 = psfmatch.ellipticity(cov)
    return {"fwhm_px": round(psfmatch.width(cov), 3), "e1": round(float(e1), 4), "e2": round(float(e2), 4)}


def _median_noise(variance) -> float | None:
    if variance is None or not np.isfinite(variance).any():
        return None
    return float(np.sqrt(np.nanmedian(variance)))


def _header(header, target: str, grid: int, fwhm: float):
    out = header.copy()
    out["PSFMATCH"] = (True, "blurred to a common PSF: see COMMENT")
    out["PSFMTGT"] = (target, "filter whose PSF was matched")
    out["PSFMGRID"] = (grid, "kernels each way across the field")
    out["PSFMFWHM"] = (round(fwhm, 3), "[px] star width after matching")
    out["PSFMVERS"] = (__version__, f"{MATCH} version")
    out.add_comment(f"Blurred by {MATCH}; neighbouring pixels' noise is correlated.")
    out.add_comment("For pictures, not for measurement, science or PSF modelling.")
    return out


def run(*, report, filters, out, target=None, grid="auto") -> dict:
    """Match the masters of ``filters`` in the subexpert ``report`` into ``out``; returns the match report."""
    report, out, filters = Path(report), Path(out), list(filters)
    if grid != "auto":
        try:
            grid = int(str(grid))
        except ValueError:
            grid = 0
        if not 1 <= grid <= _MAX_GRID:
            raise MatchError(f"--grid must be auto or a whole number from 1 to {_MAX_GRID}", "settings")
    obj, paths = _masters(report, filters, target)
    stems = {name: path.stem for name, path in paths.items()}
    report_file = out / f"{pipeline._safe(obj)}_match_report.json"
    targets = [report_file] + [out / f"{stem}_matched{kind}.fits" for stem in stems.values()
                               for kind in ("", "_variance", "_mask", "_kernels")]
    existing = [p for p in targets if p.exists()]
    if existing:
        raise MatchError(f"{existing[0]} exists; nothing is overwritten")

    measured, half, widest, same_stars = _measure(paths)
    if not same_stars:
        _say("warning: the filters share too few usable stars, so each PSF is measured on its own filter's stars")
    shape = _read(next(iter(paths.values())))[0].shape
    whole = _psfs(measured, shape, 1)[0]
    if target is None:
        target = max(whole, key=lambda n: psfmatch.width(psfmatch.covariance(whole[n])))
    radius = half - max(int(math.ceil(2.5 * widest)), 12)
    stars_used = min(len(m.x) for m in measured.values())
    _say(f"matching to {target}, {stars_used} stars shape each PSF")
    finest = next((g for g in _AUTO_GRIDS if stars_used >= _PER_NODE * g * g), 1)
    if grid == "auto":
        grid = 1
        kernels, extra = _nodes(measured, shape, 1, target, radius)
        if finest > 1 and not _one_is_enough(measured, shape, kernels[0], target, finest):
            grid = finest
            _say(f"one kernel per filter does not match every part of the field: using {grid} x {grid}")
            kernels, extra = _nodes(measured, shape, grid, target, radius)
    else:
        kernels, extra = _nodes(measured, shape, grid, target, radius)
    if extra:
        _say(f"{target} is blurred too, by up to {extra:.2f} px: no kernel that only blurs brings every other filter "
             "to its PSF as it is (a filter wider or longer in some direction)")

    field_check = (f"compared in {finest} x {finest} parts of the field" if finest > 1 else
                   "not compared part by part: too few stars, so a PSF that changes across the field is not seen")
    if finest == 1:
        _say(f"warning: {field_check}")
    out.mkdir(parents=True, exist_ok=True)
    found, filters_out = {}, {}
    with tempfile.TemporaryDirectory(dir=out, prefix=".match-") as temporary:
        temporary = Path(temporary)
        for name, path in paths.items():
            image, header = _read(path)
            image = image.astype(np.float32)
            variance_path, mask_path = _beside(path, "variance"), _beside(path, "mask")
            variance = None if variance_path is None else _read(variance_path)[0].astype(np.float32)
            mask, mask_header = (None, None) if mask_path is None else _read(mask_path)
            missing = []
            if variance is None:
                missing.append("no variance file beside the master: no matched variance is written")
            if mask is None:
                missing.append("no mask file beside the master: no matched mask is written, and saturated stars are "
                               "told by their level alone")
            for said in missing:
                _say(f"warning: {name}: {said}")
            chosen = [node[name] for node in kernels]
            untouched = all(np.array_equal(k, _delta(radius)) for k in chosen)
            if untouched:
                made, made_variance, made_mask = image, variance, mask
            else:
                made, made_variance, made_mask = _apply(image, variance, mask, chosen, grid)
            # measured on the matched image itself, at the same stars with the same neighbours masked
            again = _Measured(made, measured[name].found, measured[name].used, half, widest)
            found[name] = again
            squared = float(min(np.sum(k ** 2) for k in chosen))     # where the noise is most correlated
            written = out / f"{stems[name]}_matched.fits"
            entry = {"source": str(path), "master": str(written), "blurred": not untouched, "missing": missing,
                     "fwhm_px_before": _shape_of(whole[name])["fwhm_px"], "shape_before": _shape_of(whole[name]),
                     "noise_area_factor": round(1 / squared, 2),
                     "median_noise_before": _median_noise(variance), "median_noise_after": _median_noise(made_variance)}
            psf = psfmatch.stack_cutouts(again.cut)
            entry["fwhm_px_after"] = _shape_of(psf)["fwhm_px"]
            entry["shape_after"] = _shape_of(psf)
            matched_header = _header(header, target, grid, entry["fwhm_px_after"])
            fits.writeto(temporary / written.name, made.astype(np.float32), matched_header)
            if made_variance is not None:
                entry["variance"] = str(out / f"{stems[name]}_matched_variance.fits")
                variance_header = matched_header.copy()
                variance_header["BUNIT"] = "(adu/65535)**2"
                fits.writeto(temporary / Path(entry["variance"]).name, made_variance.astype(np.float32), variance_header)
            if made_mask is not None:
                entry["mask"] = str(out / f"{stems[name]}_matched_mask.fits")
                kind_header = _header(mask_header, target, grid, entry["fwhm_px_after"])
                kind_header["MASKPSF"] = (_REACHED_NO_DATA, "bit: the matching kernel reached no data")
                fits.writeto(temporary / Path(entry["mask"]).name, made_mask.astype(np.uint8), kind_header)
            entry["kernels"] = str(out / f"{stems[name]}_matched_kernels.fits")
            cube = np.stack(chosen).reshape(grid, grid, 2 * radius + 1, 2 * radius + 1)
            kernel_header = fits.Header({"OBJECT": obj, "FILTER": name, "PSFMTGT": target})
            kernel_header.add_comment("Axes: kernel x, kernel y, field x, field y.")
            fits.writeto(temporary / Path(entry["kernels"]).name, cube, kernel_header)
            filters_out[name] = entry
            _say(f"{name}: {entry['fwhm_px_before']:.2f} -> {entry['fwhm_px_after']:.2f} px")

        # each against the target as it came out, over the whole field and part by part
        for name, entry in filters_out.items():
            whole_after = differences_after = psfmatch.differences(psfmatch.stack_cutouts(found[name].cut),
                                                                   psfmatch.stack_cutouts(found[target].cut))
            reasons = [] if name == target else _misses(whole_after)
            if name != target and finest > 1:
                parts = [p for p in _psfs(found, shape, finest)]
                worst = {}
                for part in parts:
                    d = psfmatch.differences(part[name], part[target])
                    for key, value in d.items():
                        centre = 0 if key == "elongation_difference" else 1
                        if abs(value - centre) >= abs(worst.get(key, centre) - centre):
                            worst[key] = value
                part_misses = _misses_parts(worst)
                reasons += [f"in part of the field, {said}" for said in part_misses]
            entry["difference_from_target"] = {k: round(v, 4) for k, v in differences_after.items()}
            entry["matched"] = not reasons
            entry["reasons"] = reasons
            if reasons:
                _say(f"warning: {name} is not matched to {target}: {'; '.join(reasons)}")

        result = {"object": obj, "source_report": str(report), "target": target, "grid": grid,
                  "kernel_radius_px": radius, "stars_used": stars_used, "same_stars_in_every_filter": same_stars,
                  "field_check": field_check, "extra_blur_fwhm_px": round(extra, 3),
                  "warning": _WARNING, "coverage": _COVERAGE, "report": str(report_file),
                  "noise_note": "variance is propagated as if the original pixels' noise were independent; it is each "
                                "pixel's own, and a sum over n pixels has more noise than n such variances, by up to "
                                "noise_area_factor",
                  "filters": filters_out}
        (temporary / report_file.name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for item in sorted(temporary.iterdir(), key=lambda p: p.name == report_file.name):
            publish(item, out / item.name)
    _say(f"warning: {_WARNING}")
    return result


# part by part there are fewer stars, so the noise of the measurement alone moves these further
_PART_LIMITS = {"width_ratio": (0.97, 1.03), "elongation_difference": (0.0, 0.03), "r80_ratio": (0.95, 1.05),
                "r95_ratio": (0.92, 1.08)}


def _misses_parts(found: dict) -> list:
    return [_SAID[key].format(found[key]) for key, (low, high) in _PART_LIMITS.items() if not low <= found[key] <= high]


def _description() -> dict:
    return {"command": f"{MATCH}",
            "purpose": "blur the chosen filters' masters to the softest one's point spread function, for colour combining",
            "warning": _WARNING,
            "inputs": {"--report": f"the report of a {COMMAND} run; the masters are taken from it or from beside it",
                       "--filters": "the filters to match, two or more; leave luminance out to keep it sharp",
                       "--out": "folder; nothing is overwritten",
                       "--target": "the filter to match to (default: the one with the widest stars)",
                       "--grid": f"auto, or 1 to {_MAX_GRID} kernels each way across the field (default auto)",
                       "--json": "print the match report as one JSON object; progress goes to standard error"},
            "outputs": ["{master}_matched.fits", "{master}_matched_variance.fits", "{master}_matched_mask.fits",
                        "{master}_matched_kernels.fits (kernels, indexed field y, field x, kernel y, kernel x)",
                        "{object}_match_report.json"],
            "coverage": _COVERAGE,
            "mask_bits": {"16": "the matching kernel reached no data; bits 1 to 4 spread with the blur"},
            "matched_means": {key: list(limits) for key, limits in _LIMITS.items()},
            "exit_statuses": {str(status): meaning for status, meaning in _EXITS.values()}}


class _Describe(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps(_description(), indent=2))
        parser.exit()


def _summary(result: dict) -> str:
    lines = [f"matched to {result['target']}, {result['grid']} x {result['grid']} kernels per filter"]
    for name, f in result["filters"].items():
        state = "matched" if f["matched"] else "NOT matched: " + "; ".join(f["reasons"])
        lines.append(f"{name}: {f['fwhm_px_before']:.2f} -> {f['fwhm_px_after']:.2f} px, {state}")
    lines += [f"report: {result['report']}", f"warning: {result['warning']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f"{MATCH}", description=__doc__.split(": ", 1)[1].split("\n")[0])
    parser.add_argument("--describe", action=_Describe, nargs=0, help="print the interface as JSON and stop")
    parser.add_argument("--report", required=True, help=f"the report of a {COMMAND} run")
    parser.add_argument("--filters", required=True, nargs="+", metavar="NAME", help="the filters to match, two or more")
    parser.add_argument("--out", required=True, help="folder for the matched files; nothing is overwritten")
    parser.add_argument("--target", help="filter to match to (default: the widest stars)")
    parser.add_argument("--grid", default="auto", help=f"auto or 1 to {_MAX_GRID} kernels each way (default auto)")
    parser.add_argument("--json", action="store_true", help="print the match report as one JSON object")
    parser.add_argument("--project", help="the project folder whose history this goes in (default: the nearest "
                                          "history in the output folder or above it, else a new one there)")
    parser.add_argument("--note", action="append", metavar="TEXT", help="why this was done so, kept in the history")
    args = parser.parse_args(argv)
    args.record = {}
    with history.recorded(history.locate(args.out, args.project), MATCH,
                          sys.argv[1:] if argv is None else argv, args.note) as record:
        args.record = record
        record["settings"] = {k: v for k, v in vars(args).items() if k not in ("record", "describe")}
        record["exit"] = _run(args)
    return record["exit"]


def _run(args) -> int:
    try:
        with stopping.tidily():
            result = run(report=args.report, filters=args.filters, out=args.out, target=args.target, grid=args.grid)
    except MatchError as error:
        return _fail(args, error.code, str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json answers with its one object whatever goes wrong
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    args.record.update(inputs={"report": args.report, "filters": args.filters}, target=result["target"],
                       warnings=[result["warning"]],
                       outputs=[result["report"], *sorted(str(p) for p in Path(args.out).glob(
                           f"{pipeline._safe(result['object'])}_*_matched*.fits"))])
    print(json.dumps({"status": "ok", **result}) if args.json else _summary(result))
    return 0


def _fail(args, code: str, message: str) -> int:
    args.record["error"] = {"code": code, "message": message}
    _say(message)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _EXITS[code][0]


if __name__ == "__main__":
    sys.exit(main())
