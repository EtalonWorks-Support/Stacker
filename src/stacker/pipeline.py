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

"""One target's run: calibration masters, then every filter registered to one reference frame."""

import json
import math
import multiprocessing
import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation

from . import __version__, astrometry, cache, calibrate, combine, crop, drizzle, frames, memory, nights, register, stars, trails
from .settings import Settings

_PROBES = 3  # frames per filter examined to choose the reference filter
_MIN_FRAMES = 3
_WORKERS = 4
_LIGHT_NUMBERS = ("RA", "DEC", "SCALE", "ANGLE", "EGAIN", "EXPOSURE")   # headers every light must carry
_MATCH_PX = 2.0
_SCALE_STARS = 200
MASK_KEYS = ((combine.SATURATED_BIT, "MASKSAT", "bit: saturated in a frame"),
              (combine.REPAIRED_BIT, "MASKREP", "bit: repaired in most frames"),
              (combine.TRAIL_BIT, "MASKTRL", "bit: satellite trail masked in a frame"),
              (combine.NO_DATA_BIT, "MASKNONE", "bit: no frame left"))
# what is written for each filter beside the one report: the file name's ending, what it holds and its unit
OUTPUTS = (("", "master: linear, 0 to 1 scale, NaN where no frame covers", "adu/65535"),
           ("_variance", "variance of the master, NaN below two frames", "(adu/65535)**2"),
           ("_coverage", "frames surviving in each pixel", "frames"),
           ("_mask", "bits for each pixel", None))
_CAMERA_KEYS = ("GAIN", "OFFSET", "XBINNING", "YBINNING", "READOUTM")


class StackError(ValueError):
    """The inputs cannot be stacked."""


class HeaderError(StackError):
    """A frame lacks a header the run needs."""


@dataclass
class _Frame:
    raw: frames.RawFrame
    calibrated: Path
    stars: stars.Stars


def _safe(name: str) -> str:
    """``name`` as part of a file name."""
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", name)


def report_path(out, obj: str) -> Path:
    return Path(out) / f"{_safe(obj)}_report.json"


def master_name(obj: str, filter_name: str, kind: str = "") -> str:
    return f"{_safe(obj)}_{_safe(filter_name) or 'NoFilter'}{kind}.fits"


def _saturated_path(calibrated) -> Path:
    return Path(calibrated).with_suffix(".saturated.npy")


def _flat_file(order: int, flat_night) -> str:
    return f"flat_{order}_{flat_night or 'all'}.npy"  # filter names may not be safe in file names


def _calibrate_one(job, masters_dir: str):
    """Calibrate one light into a temporary file and detect its stars."""
    path, flat_name, calibrated, exposure = job
    masters = Path(masters_dir)
    dark = np.load(masters / f"dark_{exposure:g}.npy", mmap_mode="r")
    hot = np.load(masters / f"hot_{exposure:g}.npy", mmap_mode="r")
    flat = np.load(masters / flat_name, mmap_mode="r")
    raw = frames.read_raw(path)
    np.save(_saturated_path(calibrated), binary_dilation(raw >= stars.SATURATED * frames.FULL_SCALE,
                                                         structure=np.ones((3, 3), bool)))
    image = calibrate.calibrate_light(frames.to_unit(raw), dark, flat)
    image = calibrate.correct_hot_pixels(image, hot)
    np.save(calibrated, image)
    return stars.resolved(stars.detect(image))


def _warp_one(job, stack_path: str, flags_path: str, hot_path: str, shape, keep_calibrated: bool = False):
    index, calibrated, transform = job
    stack = np.load(stack_path, mmap_mode="r+")
    stack[index] = register.warp(np.load(calibrated), transform, shape)
    stack.flush()
    flags = (np.load(_saturated_path(calibrated)) * np.uint8(combine.SATURATED_BIT)
             | np.load(hot_path) * np.uint8(combine.REPAIRED_BIT))
    warped = np.load(flags_path, mmap_mode="r+")
    warped[index] = register.warp_nearest(flags, transform, shape)
    warped.flush()
    if not keep_calibrated:  # drizzle reads the frame's own pixels later
        os.remove(calibrated)
    os.remove(_saturated_path(calibrated))


def _find_trails(job, stack_path: str, median_path: str, reference_path: str, sky: float):
    """The trails of one registered frame: it, levelled to the others, against their median."""
    index, scale, offset, sky_sigma, gain = job
    values = scale * np.load(stack_path, mmap_mode="r")[index] + offset
    values -= stars.mesh_background(values) - np.load(reference_path, mmap_mode="r")
    median = np.load(median_path, mmap_mode="r")
    return trails.find(trails.residual(values, median, sky, sky_sigma, gain))


def _search_trails(stack_path, temporary, scales, offsets, sigmas, gain, pool) -> list:
    """Each frame's trails; ``sigmas`` are the frames' sky noises and ``gain`` the electrons per unit, both unscaled."""
    stack = np.load(stack_path, mmap_mode="r")
    meshes, reference = combine.sky_meshes(stack, scales, offsets)
    median_path, reference_path = temporary / "median.npy", temporary / "sky.npy"
    np.save(median_path, combine.levelled_median(stack, scales, offsets, meshes, reference))
    np.save(reference_path, reference)
    jobs = [(i, np.float32(scale), np.float32(offset), sigma * scale, gain / scale)
            for i, (scale, offset, sigma) in enumerate(zip(scales, offsets, sigmas))]
    found = list(pool.map(partial(_find_trails, stack_path=str(stack_path), median_path=str(median_path),
                                  reference_path=str(reference_path), sky=float(np.median(reference[::4, ::4]))), jobs))
    median_path.unlink()
    reference_path.unlink()
    return found, (meshes, reference)  # the sky as it was before any masking


def _trail_record(trail, transform) -> dict:
    """A trail's ends in the master's pixels and in its raw frame's."""
    x, y = transform.apply(np.array([trail.x1, trail.x2]), np.array([trail.y1, trail.y2]))
    return {"x1": round(trail.x1, 1), "y1": round(trail.y1, 1), "x2": round(trail.x2, 1), "y2": round(trail.y2, 1),
            "frame": {"x1": round(float(x[0]), 1), "y1": round(float(y[0]), 1),
                      "x2": round(float(x[1]), 1), "y2": round(float(y[1]), 1)},
            "length_px": round(trail.length, 1), "width_px": round(trail.width, 1), "peak_sigma": round(trail.peak, 2)}


def _best(candidates: list[_Frame]) -> _Frame:
    """The sharpest of the frames that show nearly as many stars as the richest."""
    most = max(len(f.stars.x) for f in candidates)
    rich = [f for f in candidates if len(f.stars.x) >= 0.8 * most]
    return min(rich, key=lambda f: float(np.median(f.stars.fwhm)) if len(f.stars.x) else math.inf)


def _richest(by_filter, flat_of, order, temporary: Path, pool) -> str:
    """The filter whose frames show the most stars, judged from a few frames spread over each."""
    jobs, names = [], []
    for k, (name, found) in enumerate(by_filter.items()):
        for i in sorted({int(n) for n in np.linspace(0, len(found) - 1, _PROBES)}):
            jobs.append((str(found[i].path), _flat_file(order[name], flat_of[found[i].path]),
                         str(temporary / f"probe_{k}_{i}.npy"), float(found[i].header["EXPOSURE"])))
            names.append(name)
    best = {}
    for job, name, detected in zip(jobs, names, pool.map(partial(_calibrate_one, masters_dir=str(temporary)), jobs)):
        best[name] = max(best.get(name, 0), len(detected.x))
        os.remove(job[2])
        os.remove(_saturated_path(job[2]))
    return max(best, key=best.get)


def _angle_difference(reference, header) -> float:
    return float(reference["ANGLE"]) - float(header["ANGLE"])


def _register(frame: _Frame, reference: _Frame) -> register.Transform:
    return register.match((reference.stars.x, reference.stars.y), (frame.stars.x, frame.stars.y),
                          angle_hint=_angle_difference(reference.raw.header, frame.raw.header))


def _by_reference_star(frame: _Frame, transform, reference: _Frame, measure: str) -> np.ndarray:
    """The frame's ``measure`` (``flux`` or ``fwhm``) of each reference star, NaN where the frame does not show it."""
    x, y = transform.apply(reference.stars.x, reference.stars.y)
    out = np.full(x.shape, np.nan)
    if len(frame.stars.x):
        index, distance = register._nearest(x, y, frame.stars.x, frame.stars.y)
        out[distance < _MATCH_PX] = getattr(frame.stars, measure)[index[distance < _MATCH_PX]]
    return out


def _scale(anchor: np.ndarray, flux: np.ndarray) -> float | None:
    """The factor that brings ``flux`` to ``anchor``, both in reference-star order (brightest first, NaN where a frame
    does not show a star): the median over the brightest stars both show, because a faint star's flux shifts with the
    seeing. None with too few stars in common."""
    ratio = anchor / flux
    ratio = ratio[np.isfinite(ratio)][:_SCALE_STARS]
    return float(np.median(ratio)) if ratio.size >= _MIN_FRAMES else None


@dataclass
class _Inputs:
    lights: dict          # filter -> raw frames
    flats: dict           # filter -> flat night (None: all of them) -> paths
    flat_of: dict         # light path -> the flat night it takes
    darks: dict           # exposure -> paths
    bias: list
    excluded: list        # lights left out, with the reason
    checked: list         # headers the calibration frames were matched to the lights on
    not_checked: list     # headers no frame carries


def _need(found, *keys) -> None:
    for frame in found:
        for key in keys:
            if key not in frame.header:
                raise HeaderError(f"{frame.path}: no {key} header")


def _exposures(found) -> None:
    """Refuse a frame without an exposure that is a number."""
    _need(found, "EXPOSURE")
    for frame in found:
        _number(frame, "EXPOSURE")


def _number(frame, key) -> None:
    try:
        float(frame.header[key])
    except (ValueError, TypeError):  # TypeError: a blank card
        raise StackError(f"{frame.path}: {key} is not a number: {frame.header[key]!r}") from None


def _check_size(found) -> None:
    """Refuse frames that are not all of the first one's size."""
    sizes = [(f, (f.header.get("NAXIS1"), f.header.get("NAXIS2"))) for f in found]
    for frame, size in sizes:
        if size != sizes[0][1]:
            raise StackError(f"{frame.path}: size {size[0]} x {size[1]}, but {sizes[0][0].path.name} is "
                             f"{sizes[0][1][0]} x {sizes[0][1][1]}")


def _value(header, key):
    """A header value in a comparable form: ``"125"`` and ``125`` are the same gain."""
    value = header.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).strip()


def _check_camera(science, darks, bias):
    """Refuse frames taken with different camera settings; return the headers checked and those no frame carries."""
    checked, not_checked = [], []
    for key in _CAMERA_KEYS:
        groups = {name: {_value(f.header, key) for f in found}
                  for name, found in (("lights", science), ("darks", darks), ("bias", bias))}
        if set.union(*groups.values()) == {None}:
            not_checked.append(key)
            continue
        if len(set.union(*groups.values())) != 1:
            shown = "; ".join(f"{name} {sorted(map(str, values))}" for name, values in groups.items())
            raise StackError(f"{key} differs: {shown}")
        checked.append(key)
    return checked, not_checked


def _check_temperature(science, darks, bias, tolerance):
    """The lights within ``tolerance`` degrees of the darks' median sensor temperature, and the rest with the reason.
    None for ``excluded`` when the darks carry no temperature."""
    dark_temps = [float(f.header["CCD-TEMP"]) for f in darks if "CCD-TEMP" in f.header]
    if not dark_temps:
        return science, None
    reference = float(np.median(dark_temps))
    bias_temps = [float(f.header["CCD-TEMP"]) for f in bias if "CCD-TEMP" in f.header]
    for name, temps in (("darks", dark_temps), ("bias frames", [float(np.median(bias_temps))] if bias_temps else [])):
        worst = max(temps, key=lambda t: abs(t - reference), default=reference)
        if abs(worst - reference) > tolerance:
            raise StackError(f"the {name} are not all at one temperature: {worst:.1f} C against {reference:.1f} C")
    kept, excluded = [], []
    for frame in science:
        temperature = float(frame.header.get("CCD-TEMP", reference))
        if abs(temperature - reference) <= tolerance:
            kept.append(frame)
        else:
            excluded.append({"file": str(frame.path),
                             "reason": f"sensor at {temperature:.1f} C, darks at {reference:.1f} C"})
    if not kept:
        raise StackError(f"no light is within {tolerance:g} C of the darks' temperature, {reference:.1f} C")
    return kept, excluded


def _inputs(lights, obj, flats, darks, bias, temperature_tolerance, combine_flats=False) -> _Inputs:
    science = frames.scan(lights, imagetyp="LIGHT", obj=obj)
    if not science:
        raise StackError(f"no lights of {obj!r}")
    _exposures(science)
    wanted = {float(f.header["EXPOSURE"]) for f in science}
    all_darks = frames.scan(darks, imagetyp="DARK")
    _exposures(all_darks)
    dark_frames = [f for f in all_darks if float(f.header["EXPOSURE"]) in wanted]
    missing = sorted(wanted - {float(f.header["EXPOSURE"]) for f in dark_frames})
    if missing:
        raise StackError(f"no darks of {', '.join(f'{e:g} s' for e in missing)}")
    bias_frames = frames.scan(bias, imagetyp="BIAS")
    if not bias_frames:
        raise StackError("no bias frames")
    checked, not_checked = _check_camera(science, dark_frames, bias_frames)
    all_filters = sorted({f.filter_name for f in science})
    every_temperature = all("CCD-TEMP" in f.header for f in science)
    science, excluded = _check_temperature(science, dark_frames, bias_frames, temperature_tolerance)
    (checked if excluded is not None and every_temperature else not_checked).append("CCD-TEMP")
    lost = [name for name in all_filters if not any(f.filter_name == name for f in science)]
    if lost:
        raise StackError(f"no {', '.join(lost)} light is within {temperature_tolerance:g} C of the darks' temperature")
    by_filter = {name: [f for f in science if f.filter_name == name]
                 for name in sorted({f.filter_name for f in science})}
    for name, found in by_filter.items():
        exposures = sorted({float(f.header["EXPOSURE"]) for f in found})
        if len(exposures) != 1:
            raise StackError(f"the {name} lights have several exposure times: {exposures}")
    names = [master_name(obj, name) for name in by_filter]
    if len(set(names)) != len(names):
        raise StackError(f"two filter names give the same file name: {', '.join(by_filter)}")
    flat_frames = frames.scan(flats, imagetyp="FLAT")
    flats_of_filter = {name: [f for f in flat_frames if f.filter_name == name] for name in by_filter}
    missing = [name for name, found in flats_of_filter.items() if not found]
    if missing:
        raise StackError(f"no flats for {', '.join(missing)}")
    _check_size([*science, *dark_frames, *bias_frames, *(f for f in flat_frames if f.filter_name in by_filter)])
    flats_by_filter, flat_of = {}, {}
    for name, members in by_filter.items():
        taken = {frame.path: nights.night(frame.header) for frame in flats_of_filter[name]}
        if combine_flats or None in taken.values():  # without every flat's time they cannot be told apart
            flats_by_filter[name] = {None: list(taken)}
            flat_of.update({frame.path: None for frame in members})
            continue
        by_night = {n: [p for p, at in taken.items() if at == n] for n in sorted(set(taken.values()))}
        chosen = nights.match({nights.night(f.header) for f in members}, by_night)
        flat_of.update({f.path: chosen[nights.night(f.header)] for f in members})
        flats_by_filter[name] = {n: by_night[n] for n in sorted(set(chosen.values()))}
    darks_by_exposure = {e: [f.path for f in dark_frames if float(f.header["EXPOSURE"]) == e] for e in sorted(wanted)}
    return _Inputs(by_filter, flats_by_filter, flat_of, darks_by_exposure, [f.path for f in bias_frames],
                   excluded or [], checked, not_checked)


@dataclass
class _Prepared:
    out: Path
    found: _Inputs
    report_file: Path
    targets: list          # every output but the report
    table: object          # the star table, or None for a sorted sky table, read once the pointing is known


def _check_writable(folder: Path) -> None:
    """Refuse a folder that could not be made or written to, without making it."""
    nearest = next(p for p in (folder, *folder.absolute().parents) if p.exists())
    if not nearest.is_dir() or not os.access(nearest, os.W_OK | os.X_OK):
        raise OSError(f"cannot write in {folder}: {nearest} is not a folder that can be written to")


def _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep) -> _Prepared:
    """Every check that needs no pixels. Writes nothing."""
    out = Path(out)
    for folder in (out, *([Path(keep)] if keep is not None else [])):
        _check_writable(folder)
    found = _inputs(lights, obj, flats, darks, bias, settings.temperature_tolerance, settings.combine_flats)
    by_filter = found.lights
    for frame in (f for members in by_filter.values() for f in members):
        _need([frame], *_LIGHT_NUMBERS, "DATE-OBS")
        for key in _LIGHT_NUMBERS:
            _number(frame, key)
    if settings.reference_filter is not None and settings.reference_filter not in by_filter:
        raise StackError(f"no lights in the reference filter {settings.reference_filter!r}: "
                         f"there are {', '.join(by_filter)}")
    report_file = report_path(out, obj)
    kinds = [kind for kind, _, _ in OUTPUTS] + (["_autocrop"] if settings.autocrop else [])
    kinds += ["_drizzle", "_drizzle_weight"] if settings.drizzle != "off" else []
    targets = [out / master_name(obj, name, kind) for name in by_filter for kind in kinds]
    existing = [p for p in (*targets, report_file) if p.exists()]
    if existing:
        raise StackError(f"{existing[0]} exists; nothing is overwritten")
    # a bad catalogue fails here, before any work; a sorted sky table is read later, around the frame that is solved
    table = None if astrometry.is_sorted_table(catalogue) else astrometry.read_table(catalogue)
    if table is not None:
        astrometry.check_columns(table)
    else:  # any light's frame may become the reference: every one's region must be there
        astrometry.check_cover(catalogue, [astrometry.search_region(f.header, (int(f.header["NAXIS2"]),
                                                                               int(f.header["NAXIS1"])))
                                           for members in by_filter.values() for f in members])
    return _Prepared(out, found, report_file, targets, table)


def _flat_nights(found: _Inputs, name: str) -> dict:
    """For each night of one filter's lights, whose flats it takes; empty when all the flats are one."""
    out = {}
    for frame in found.lights[name]:
        flats_of = found.flat_of[frame.path]
        if flats_of is None:
            continue
        entry = out.setdefault(nights.night(frame.header),
                               {"flats_of": flats_of, "flats": len(found.flats[name][flats_of]), "lights": 0})
        entry["lights"] += 1
    return out


def plan(*, lights, obj: str, flats, darks, bias, catalogue, out, settings: Settings = Settings(), keep=None) -> dict:
    """What ``run`` would do with the same inputs, after the same checks, without doing or writing any of it."""
    prepared = _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep)
    found = prepared.found
    exposures = {name: float(members[0].header["EXPOSURE"]) for name, members in found.lights.items()}
    header = next(iter(found.lights.values()))[0].header
    width, height = int(header["NAXIS1"]), int(header["NAXIS2"])
    frame_bytes = width * height * 4
    calibration = max(len(found.bias), *(len(v) for v in found.darks.values()),
                      *(len(v) for by_night in found.flats.values() for v in by_night.values()))
    counts = [len(members) for members in found.lights.values()]
    finer = {"off": 0.0, "auto": 2.0}.get(settings.drizzle) if settings.drizzle in ("off", "auto") else float(settings.drizzle)
    # every calibrated light, the registered frames of the filter with the most, and the flats
    frames_on_disk = sum(counts) + max(counts) + sum(len(v) for v in found.flats.values())
    if finer:  # its calibrated frames stay for the drizzle, with their rejection maps and each filter's finer master
        frames_on_disk += max(counts) * 1.25 + 2 * finer ** 2 * len(counts)
    return {"object": obj,
            "filters": {name: {"lights": len(members), "exposure_s": exposures[name],
                               "flats": sum(len(v) for v in found.flats[name].values()),
                               "darks": len(found.darks[exposures[name]]), "flat_nights": _flat_nights(found, name)}
                        for name, members in found.lights.items()},
            "bias": len(found.bias),
            "excluded": found.excluded,
            "calibration_match": {"checked": found.checked, "not_checked": found.not_checked},
            "outputs": [str(p) for p in (*prepared.targets, prepared.report_file)],
            "temporary_disk_bytes": int(frames_on_disk * frame_bytes),
            "peak_memory_bytes": memory.peak_bytes(width, height, lights=max(counts), calibration=calibration,
                                                   rejection=settings.rejection, drizzle=finer)}


def run(*, lights, obj: str, flats, darks, bias, catalogue, out, settings: Settings = Settings(), keep=None) -> dict:
    """Stack every filter of ``obj`` into ``out`` and return the report. ``keep`` is a folder of calibration masters:
    those in it that still fit their frames are used, and those built are added to it."""
    prepared = _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep)
    out, found, table = prepared.out, prepared.found, prepared.table
    report_file, targets = prepared.report_file, prepared.targets
    by_filter, flats_by_filter, dark_paths, bias_paths = found.lights, found.flats, found.darks, found.bias
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out, prefix=".stack-") as temporary, \
            ProcessPoolExecutor(_WORKERS, mp_context=multiprocessing.get_context("forkserver")) as pool:  # never fork threads
        temporary = Path(temporary)
        kept = cache.Cache(keep)
        bias_key = cache.fingerprint(bias_paths)
        bias_master = kept.master("bias", bias_key, partial(calibrate.master, bias_paths))
        for exposure, paths in dark_paths.items():
            dark = kept.master(f"dark {exposure:g} s", cache.fingerprint(paths), partial(calibrate.master, paths))
            np.save(temporary / f"dark_{exposure:g}.npy", dark)
            np.save(temporary / f"hot_{exposure:g}.npy", calibrate.hot_pixels(dark, settings.hot_sigma))
        order = {name: i for i, name in enumerate(by_filter)}
        for name, by_night in flats_by_filter.items():
            for flat_night, paths in by_night.items():
                label = f"flat {_safe(name)}" + (f" {flat_night}" if flat_night else "")
                flat = kept.master(label, cache.fingerprint(paths, bias_key),
                                   partial(calibrate.master_flat, paths, bias_master))
                np.save(temporary / _flat_file(order[name], flat_night), flat)
        shape = dark.shape
        del bias_master, dark, flat

        excluded = list(found.excluded)

        def calibrated_frames(name):
            jobs = [(str(f.path), _flat_file(order[name], found.flat_of[f.path]),
                     str(temporary / f"{order[name]}_{i}.npy"), float(f.header["EXPOSURE"]))
                    for i, f in enumerate(by_filter[name])]
            detected = pool.map(partial(_calibrate_one, masters_dir=str(temporary)), jobs)
            return [_Frame(raw, Path(job[2]), found) for raw, job, found in zip(by_filter[name], jobs, detected)]

        reference_filter = settings.reference_filter or _richest(by_filter, found.flat_of, order, temporary, pool)
        print(f"reference filter {reference_filter or '(none)'}", flush=True)
        first = calibrated_frames(reference_filter)
        reference = _best(first)
        if table is None:
            table = astrometry.read_table(catalogue, near=astrometry.search_region(reference.raw.header, shape))
        solution = astrometry.solve(reference.stars, table, reference.raw.header, shape,
                                    date_obs=str(reference.raw.header["DATE-OBS"]))
        if solution.warning:
            print(f"psf-stack: warning: {solution.warning}", file=sys.stderr, flush=True)
        protect = combine.protection_mask(reference.stars, shape, settings.protect_peak_sigma,
                                          settings.protect_radius_fwhm)

        report = {
            "object": obj,
            "settings": asdict(settings),
            "inputs": {"lights": {n: [str(f.path) for f in v] for n, v in by_filter.items()},
                       "flats": [str(p) for by_night in flats_by_filter.values() for v in by_night.values() for p in v],
                       "darks": [str(p) for v in dark_paths.values() for p in v], "bias": [str(p) for p in bias_paths],
                       "catalogue": str(catalogue)},
            "reference_filter": reference_filter,
            "reference_frame": str(reference.raw.path),
            "astrometry": {"n_matched": solution.n_matched,
                           "median_residual_arcsec": solution.median_residual_arcsec,
                           "warning": solution.warning},
            "excluded": excluded,
            "calibration_match": {"checked": found.checked, "not_checked": found.not_checked},
            "filters": {},
        }
        if keep is not None:
            report["calibration_cache"] = {"built": kept.built, "reused": kept.reused}

        keep_rectangle = np.ones(shape, bool)
        # the reference filter first: its calibrated frames are on disk already
        for name in sorted(by_filter, key=lambda n: n != reference_filter):
            members = first if name == reference_filter else calibrated_frames(name)
            registered = []
            for frame in members:
                try:
                    registered.append((frame, _register(frame, reference)))
                except register.RegistrationError as error:
                    excluded.append({"file": str(frame.raw.path), "reason": str(error)})
                    frame.calibrated.unlink()
                    _saturated_path(frame.calibrated).unlink()
            if len(registered) < _MIN_FRAMES:
                raise StackError(f"{name}: only {len(registered)} frames register")
            (result, mask, header, trail_records, trail_checks, numbers, half_covered, registered,
             dropped, advice, finer) = _stack_filter(registered, reference, name, temporary, shape, protect, pool, settings)
            excluded.extend(dropped)
            keep_rectangle &= half_covered
            header["OBJECT"] = obj
            header.update(solution.wcs.to_header(relax=True))
            for (kind, _, unit), data in zip(OUTPUTS, (result.image, result.variance, result.coverage, mask)):
                kind_header = header.copy()
                if unit:
                    kind_header["BUNIT"] = unit
                else:
                    for bit, key, meaning in MASK_KEYS:
                        kind_header[key] = (bit, meaning)
                fits.writeto(temporary / master_name(obj, name, kind), data, kind_header)
            report["filters"][name] = {"master": str(out / master_name(obj, name)), "drizzle_advice": advice,
                "median_noise": float(np.sqrt(np.nanmedian(result.variance))), "frames": [
                {"file": str(frame.raw.path), "weight": float(w), **number, "flat_night": found.flat_of[frame.raw.path],
                 "rejected_fraction": float(r), "trails": found_here}
                for (frame, _), w, number, r, found_here in zip(registered, result.weights, numbers, result.rejected,
                                                              trail_records)],
                "trail_check": trail_checks,
                "trail_pixels_without_data": int(np.count_nonzero((mask & combine.TRAIL_BIT > 0) & (result.coverage == 0)))}
            if finer is not None:
                scale, pixfrac, image, weight = finer
                big = drizzle.scaled_header(header, scale)
                big["DRZSCALE"] = (scale, "output pixels per input pixel, each way")
                big["DRZPIXF"] = (pixfrac, "drizzle drop size")
                big["BUNIT"] = OUTPUTS[0][2]
                fits.writeto(temporary / master_name(obj, name, "_drizzle"), image, big)
                del big["BUNIT"]
                fits.writeto(temporary / master_name(obj, name, "_drizzle_weight"), weight, big)
                report["filters"][name]["drizzle"] = {"scale": scale, "pixfrac": pixfrac,
                                                     "master": str(out / master_name(obj, name, "_drizzle"))}
                if warning := drizzle.uneven(weight):
                    print(f"psf-stack: warning: {name} drizzle: {warning}", file=sys.stderr, flush=True)
                    report["filters"][name]["drizzle"]["warning"] = warning
            print(f"{name}: {len(registered)} of {len(members)} frames, "
                  f"{100 * float(result.rejected.mean()):.2f}% of pixels rejected", flush=True)
            if trail_checks:
                passed = sum(c["passes"] is True for c in trail_checks)
                print(f"{name}: {len(trail_checks)} trail{'s' * (len(trail_checks) > 1)} found, "
                      f"{'masked' if settings.mask_trails else 'not masked'}; "
                      f"{passed} of {len(trail_checks)} pass the check on the master", flush=True)
        if settings.autocrop:
            try:
                report["autocrop"] = _write_cropped(temporary, obj, by_filter, keep_rectangle)
                for name, found_here in report["filters"].items():
                    found_here["autocrop"] = str(out / master_name(obj, name, "_autocrop"))
            except ValueError as error:
                raise StackError(f"autocrop: {error}") from error
        # everything succeeded: only now do the outputs appear, so a failed run can simply be run again
        (temporary / report_file.name).write_text(json.dumps(report, indent=2) + "\n")
        for target in (*targets, report_file):
            if "_drizzle" in target.name and not (temporary / target.name).exists():
                continue  # auto drizzle writes none where it advises against it
            os.replace(temporary / target.name, target)
    return report


@dataclass
class _Grades:
    anchor: _Frame      # the frame the others are scaled to
    scales: list
    numbers: list       # for each frame, what the report says of it
    reasons: list       # for each frame, why it is left out, or None


def _grade(registered, reference, limits: Settings | None = None) -> _Grades:
    """Each frame's flux scale, star width, eccentricity and signal to noise, from the bright stars it shares with the
    filter's best frame; and, with ``limits``, why a frame is left out."""
    anchor_frame = _best([frame for frame, _ in registered])
    at_anchor = next(i for i, (frame, _) in enumerate(registered) if frame is anchor_frame)
    fluxes, widths, shapes = ([_by_reference_star(frame, transform, reference, measure)
                               for frame, transform in registered] for measure in ("flux", "fwhm", "ecc"))
    scales = []
    for (frame, _), flux in zip(registered, fluxes):
        scale = _scale(fluxes[at_anchor], flux)
        if scale is None:
            raise StackError(f"{frame.raw.path}: too few stars in common to scale its flux")
        scales.append(scale)
    relative = [_scale(width, widths[at_anchor]) for width in widths]
    eccentricity = [float(np.median(e[np.isfinite(e)][:_SCALE_STARS])) if np.isfinite(e).any() else None
                    for e in shapes]
    noise = [frame.stars.sigma * scale for (frame, _), scale in zip(registered, scales)]
    anchor_px = float(np.median(anchor_frame.stars.fwhm))
    numbers = [{"relative_fwhm": w, "fwhm_px": w * anchor_px, "eccentricity": e, "relative_snr": min(noise) / n}
               for w, e, n in zip(relative, eccentricity, noise)]
    reasons = [None] * len(registered)
    if limits is not None:
        weights = np.array([n["relative_snr"] ** 2 * n["relative_fwhm"] ** (-2 * limits.sharpness) for n in numbers])
        middle = float(np.median(relative))
        for i, (number, weight) in enumerate(zip(numbers, weights / weights.max())):
            why = []
            if weight < limits.min_weight:
                why.append(f"weight {weight:.3f} of the best frame's, below min_weight {limits.min_weight:g}")
            if limits.max_fwhm and number["relative_fwhm"] > limits.max_fwhm * middle:
                why.append(f"star width {number['relative_fwhm'] / middle:.2f} times the filter's median, above "
                           f"max_fwhm {limits.max_fwhm:g}")
            if limits.max_eccentricity and (number["eccentricity"] or 0) > limits.max_eccentricity:
                why.append(f"eccentricity {number['eccentricity']:.2f}, above max_eccentricity "
                           f"{limits.max_eccentricity:g}")
            reasons[i] = "; ".join(why) or None
    return _Grades(anchor_frame, scales, numbers, reasons)


def _half_covered(stack, rows_per_strip: int = 256) -> np.ndarray:
    """Where at least half of the registered frames have data."""
    count = np.zeros(stack.shape[1:], np.int32)
    for y in range(0, stack.shape[1], rows_per_strip):
        count[y:y + rows_per_strip] = np.isfinite(stack[:, y:y + rows_per_strip]).sum(axis=0)
    return 2 * count >= len(stack)


def _write_cropped(temporary: Path, obj: str, names, keep: np.ndarray) -> dict:
    """Each master cut to the one rectangle of ``keep``; where that is, in the full master's pixels."""
    rows, columns = crop.largest_rectangle(keep)
    for name in names:
        with fits.open(temporary / master_name(obj, name)) as full:
            header, data = full[0].header.copy(), full[0].data[rows, columns]
            header["CRPIX1"] -= columns.start
            header["CRPIX2"] -= rows.start
            header["CROPX0"] = (columns.start, "first column of the full master kept, from 0")
            header["CROPY0"] = (rows.start, "first row of the full master kept, from 0")
            fits.writeto(temporary / master_name(obj, name, "_autocrop"), data, header)
    return {"x0": columns.start, "y0": rows.start, "width": columns.stop - columns.start,
            "height": rows.stop - rows.start}


def _stack_filter(registered, reference, name, temporary, shape, protect, pool, settings):
    """Normalise one filter's registered frames to its best frame, then reject and combine them."""
    measured = _grade(registered, reference, settings)
    dropped = [{"file": str(frame.raw.path), "reason": reason, **numbers}
               for (frame, _), numbers, reason in zip(registered, measured.numbers, measured.reasons) if reason]
    if dropped:
        for (frame, _), reason in zip(registered, measured.reasons):
            if reason:
                frame.calibrated.unlink()
                _saturated_path(frame.calibrated).unlink()
        registered = [pair for pair, reason in zip(registered, measured.reasons) if not reason]
        if len(registered) < _MIN_FRAMES:
            raise StackError(f"{name}: only {len(registered)} frames are within the limits; "
                             f"{Path(dropped[0]['file']).name}: {dropped[0]['reason']}")
        measured = _grade(registered, reference)  # the kept frames' figures, against the best of those that stay
    anchor_frame, scales, numbers = measured.anchor, measured.scales, measured.numbers
    offsets = [anchor_frame.stars.sky - scale * frame.stars.sky for (frame, _), scale in zip(registered, scales)]
    relative = [n["relative_fwhm"] for n in numbers]

    stack_path = temporary / "stack.npy"
    np.lib.format.open_memmap(stack_path, "w+", np.float32, (len(registered), *shape)).flush()
    jobs = [(i, str(frame.calibrated), transform) for i, (frame, transform) in enumerate(registered)]
    flags_path = temporary / "flags.npy"
    np.lib.format.open_memmap(flags_path, "w+", np.uint8, (len(registered), *shape)).flush()
    list(pool.map(partial(_warp_one, stack_path=str(stack_path), flags_path=str(flags_path),
                          hot_path=str(temporary / f"hot_{float(anchor_frame.raw.header['EXPOSURE']):g}.npy"), shape=shape,
                          keep_calibrated=settings.drizzle != "off"), jobs))
    half_covered = _half_covered(np.load(stack_path, mmap_mode="r"))  # before anything is masked

    egain = float(anchor_frame.raw.header["EGAIN"])
    sigmas, gain = [frame.stars.sigma for frame, _ in registered], egain * frames.FULL_SCALE
    found, sky = _search_trails(stack_path, temporary, scales, offsets, sigmas, gain, pool)
    if settings.mask_trails:
        stack, flags = np.load(stack_path, mmap_mode="r+"), np.load(flags_path, mmap_mode="r+")
        for i, frame_trails in enumerate(found):
            for trail in frame_trails:
                on = trails.band(shape, trail)
                stack[i][on] = np.nan
                flags[i][on] |= combine.TRAIL_BIT
        stack.flush()
        flags.flush()
        del stack, flags

    rejected_path = temporary / "rejected.npy"
    rejected = None
    if settings.drizzle != "off":
        rejected = np.lib.format.open_memmap(rejected_path, "w+", bool, (len(registered), *shape))
    result = combine.combine(np.load(stack_path, mmap_mode="r"), rejected_out=rejected, scales=scales, offsets=offsets,
                             sigmas=sigmas,
                             gain=gain, sky=sky, protect=protect, rejection=settings.rejection,
                             reject_sigma=settings.reject_sigma, signal_term=settings.signal_term,
                             widths=relative, sharpness=settings.sharpness)
    covered = np.isfinite(np.load(stack_path, mmap_mode="r"))
    mask = combine.pixel_mask(np.load(flags_path, mmap_mode="r"), covered, result.coverage)
    moves = [transform for _, transform in registered]
    fwhm = float(np.median([n["fwhm_px"] for n in numbers]))
    advice = drizzle.advise(fwhm, moves, shape, result.weights)
    dropped_on = None
    if settings.drizzle != "off":
        scale = advice["scale"] if settings.drizzle == "auto" else float(settings.drizzle)
        if settings.drizzle != "auto" or scale > 1:
            pixfrac = settings.drizzle_pixfrac
            if not pixfrac:
                pixfrac = drizzle.choose_pixfrac(scale, moves, shape, result.weights)[0]
            if settings.mask_trails:
                rejected |= np.load(flags_path, mmap_mode="r") & combine.TRAIL_BIT > 0
            hot = np.load(temporary / f"hot_{float(anchor_frame.raw.header['EXPOSURE']):g}.npy")

            def own_pixels():
                for i, ((frame, move), factor, offset) in enumerate(zip(registered, scales, offsets)):
                    image = np.float32(factor) * np.load(frame.calibrated) + np.float32(offset)
                    out = register.Transform(np.linalg.inv(move.matrix), 0, 0.0)
                    bad = register.warp_nearest(rejected[i].view(np.uint8), out, image.shape).astype(bool)
                    yield image, ~(bad | hot)

            dropped_on = (scale, pixfrac, *drizzle.combine(own_pixels(), moves, weights=result.weights, shape=shape,
                                                           scale=scale, pixfrac=pixfrac))
        del rejected
        rejected_path.unlink()
        for frame, _ in registered:
            frame.calibrated.unlink()
    stack_path.unlink()
    flags_path.unlink()
    header = fits.Header()
    header["FILTER"] = name
    header["DATE-OBS"] = str(anchor_frame.raw.header["DATE-OBS"])
    header["EXPOSURE"] = float(anchor_frame.raw.header["EXPOSURE"])
    header["EGAIN"] = egain
    header["NCOMBINE"] = (max(int(math.floor(result.n_effective + 1e-6)), 1), "effective number of frames")
    header["TOTALEXP"] = (header["EXPOSURE"] * len(registered), "[s] summed exposure of the frames combined")
    header["SWCREATE"] = f"psf-stack {__version__}"
    header["SHARPWT"] = (settings.sharpness, "sharpness factor of the frame weights")
    records = [[_trail_record(t, transform) for t in frame_trails]
               for (_, transform), frame_trails in zip(registered, found)]
    checks = [{"file": str(frame.raw.path), "trail": k, **trails.check(result.image, trail, protect)}
              for (frame, _), frame_trails in zip(registered, found) for k, trail in enumerate(frame_trails)]
    return result, mask, header, records, checks, numbers, half_covered, registered, dropped, advice, dropped_on
