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

import hashlib
import json
import math
import multiprocessing
import os
import re
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import binary_dilation

from . import __version__, astrometry, cache, calibrate, combine, crop, disk, drizzle, flatsets, frames, localnorm, memory, nights, outliers, register, stars, starsize, trails, xisf
from .names import COMMAND
from .publishing import publish_all
from .settings import FLATS_FOR, Settings

_PROBES = 3  # frames per filter examined to choose the reference filter
# scaled darks: warn beyond what was tested, and leave out a light this far from every dark's temperature
_WARN_FACTOR = (0.5, 2.0)
_WARN_APART, _MOST_APART = 5.0, 10.0  # C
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
    dark_exposure: float = 0.0       # of the dark this light took
    dark_factor: float | None = None  # what that dark's current was multiplied by; None: used as it is
    dark_from_ratio: bool = False    # the factor is the exposures', there being too few hot pixels to measure it


def choose_dark(exposure: float, temperature: float | None, darks: dict, tolerance: float) -> float:
    """Which of ``darks`` (exposure -> sensor temperature) a light takes: one at its temperature before one that is
    not; then its own exposure, else the nearest longer, else the longest."""
    def rank(of):
        apart = _apart(temperature, darks[of])
        return apart if apart > tolerance else 0.0, darks[of] is None, of < exposure, abs(of - exposure)

    return min(darks, key=rank)


def _apart(one: float | None, other: float | None) -> float:
    """Degrees between two sensor temperatures, 0 where either is not recorded."""
    return 0.0 if one is None or other is None else abs(one - other)


def _temperature(frame) -> float | None:
    return float(frame.header["CCD-TEMP"]) if "CCD-TEMP" in frame.header else None


def _factor_from(frame) -> str:
    if frame.dark_factor is None:
        return "not scaled"
    return "exposure ratio" if frame.dark_from_ratio else "hot pixels"


def _hot_file(temporary: Path, frame) -> str:
    """The map of the hot pixels of the dark that ``frame`` took."""
    return str(temporary / f"hot_{frame.dark_exposure:g}.npy")


def _job(found, order: dict, name: str, frame, calibrated: Path) -> tuple:
    """What a worker needs to calibrate one light."""
    exposure, source = float(frame.header["EXPOSURE"]), found.dark_of[frame.path]
    scale = None
    if frame.path in found.scaled:
        same = _apart(_temperature(frame), found.dark_temperature[source]) <= found.tolerance
        scale = (exposure, same)
    return str(frame.path), _flat_file(order[name], found.flat_of[frame.path]), str(calibrated), source, scale


def _dark_warning(members: list[_Frame], dark_temperature: dict) -> str | None:
    """What a reader should know about the darks that were scaled for one filter's lights."""
    scaled = [f for f in members if f.dark_factor is not None]
    said = []
    up = [f for f in scaled if f.dark_exposure < float(f.raw.header["EXPOSURE"])]
    if up:
        sources = ", ".join(f"{e:g} s" for e in sorted({f.dark_exposure for f in up}))
        said.append(f"{len(up)} lights took a dark scaled up from a shorter one ({sources}), which also scales up its noise")
    low, high = _WARN_FACTOR
    far = [f.dark_factor for f in scaled if not low <= f.dark_factor <= high]
    if far:
        said.append(f"{len(far)} lights took a factor outside {low:g} to {high:g} "
                    f"({min(far):.2f} to {max(far):.2f}), beyond what was tested")
    warm = [d for f in scaled if (d := _apart(_temperature(f.raw), dark_temperature[f.dark_exposure])) > _WARN_APART]
    if warm:
        said.append(f"{len(warm)} lights are up to {max(warm):.1f} C from their dark's temperature, which has been "
                    "tested only on simulated darks")
    guessed = sum(f.dark_from_ratio for f in scaled)
    if guessed:
        said.append(f"{guessed} lights took the ratio of the exposures: too few hot pixels to measure the factor")
    return "; ".join(said) or None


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
    # neither filter names nor the names of sets of flats may be safe in file names
    return f"flat_{order}_{hashlib.sha1(flat_night.encode()).hexdigest()[:12] if flat_night else 'all'}.npy"


def _start_method() -> str:
    """How worker processes start: never a fork, which would copy threads' locks; Windows has only ``spawn``."""
    return "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"


def _calibrate_one(job, masters_dir: str):
    """Calibrate one light into a temporary file and detect its stars."""
    path, flat_name, calibrated, exposure, scaling = job
    masters = Path(masters_dir)
    dark = np.load(masters / f"dark_{exposure:g}.npy", mmap_mode="r")
    hot = np.load(masters / f"hot_{exposure:g}.npy", mmap_mode="r")
    flat = np.load(masters / flat_name, mmap_mode="r")
    raw = frames.read_raw(path)
    np.save(_saturated_path(calibrated), binary_dilation(raw >= stars.SATURATED * frames.FULL_SCALE,
                                                         structure=np.ones((3, 3), bool)))
    light = frames.to_unit(raw)
    factor, from_ratio = None, False
    if scaling is not None:
        bias = np.load(masters / "bias.npy", mmap_mode="r")
        factor = calibrate.dark_factor(light, dark, bias)
        if factor is None:
            light_exposure, same_temperature = scaling
            if not same_temperature:
                raise StackError(f"{path}: too few hot pixels to measure the dark's factor, and no dark is at this "
                                 "light's temperature")
            factor, from_ratio = light_exposure / exposure, True
        dark = bias + np.float32(factor) * (dark - bias)
    image = calibrate.calibrate_light(light, dark, flat)
    image = calibrate.correct_hot_pixels(image, hot)
    np.save(calibrated, image)
    return stars.resolved(stars.detect(image)), factor, from_ratio


def _warp_one(job, stack_path: str, flags_path: str, shape, keep_calibrated: bool = False):
    index, calibrated, transform, hot_path = job
    stack = np.load(stack_path, mmap_mode="r+")
    disk.reserve_frame(stack, index)
    stack[index] = register.warp(np.load(calibrated), transform, shape)
    stack.flush()
    flags = (np.load(_saturated_path(calibrated)) * np.uint8(combine.SATURATED_BIT)
             | np.load(hot_path) * np.uint8(combine.REPAIRED_BIT))
    warped = np.load(flags_path, mmap_mode="r+")
    disk.reserve_frame(warped, index)
    warped[index] = register.warp_nearest(flags, transform, shape)
    warped.flush()
    if not keep_calibrated:  # drizzle reads the frame's own pixels later
        os.remove(calibrated)
    os.remove(_saturated_path(calibrated))


def _find_trails(job, stack_path: str, median_path: str, reference_path: str, sky: float, count_path: str,
                 fwhm: float, flag_sigma: float):
    """The trails of one registered frame, it levelled to the others against their median; and, with ``flag_sigma``,
    what else stands above them."""
    index, scale, offset, sky_sigma, gain = job
    values = scale * np.load(stack_path, mmap_mode="r")[index] + offset
    values -= stars.mesh_background(values) - np.load(reference_path, mmap_mode="r")
    median = np.load(median_path, mmap_mode="r")
    residual = trails.residual(values, median, sky, sky_sigma, gain)
    found = trails.find(residual)
    if not flag_sigma:
        return found, []
    residual = np.where(np.load(count_path, mmap_mode="r") >= _MIN_FRAMES, residual, np.nan)  # enough to compare with
    return found, outliers.find(residual, values - median, fwhm, flag_sigma)


def _search_trails(stack_path, temporary, scales, offsets, sigmas, gain, pool, fwhm, flag_sigma):
    """Each frame's trails and detections; ``sigmas`` are the frames' sky noises and ``gain`` the electrons per unit, both unscaled."""
    stack = np.load(stack_path, mmap_mode="r")
    meshes, reference = combine.sky_meshes(stack, scales, offsets)
    median_path, reference_path = temporary / "median.npy", temporary / "sky.npy"
    median = combine.levelled_median(stack, scales, offsets, meshes, reference)
    np.save(median_path, median)
    bright = compact = None
    if flag_sigma:
        saturated = np.zeros(median.shape, bool)
        for flags in np.load(temporary / "flags.npy", mmap_mode="r"):
            saturated |= flags & combine.SATURATED_BIT > 0
        sky_sigma = float(np.median(np.asarray(sigmas) * np.asarray(scales)))
        bright = outliers.bright_places(median, reference, saturated, sky_sigma, fwhm)
        compact = outliers.compact_sources(median, fwhm)
    # the field's own stars: what moves or flashes is not in the median
    static = stars.detect(np.where(np.isfinite(median), median, 0)) if flag_sigma else None
    del median
    np.save(reference_path, reference)
    count_path = temporary / "count.npy"
    np.save(count_path, sum(np.isfinite(frame).astype(np.uint16) for frame in stack))
    jobs = [(i, np.float32(scale), np.float32(offset), sigma * scale, gain / scale)
            for i, (scale, offset, sigma) in enumerate(zip(scales, offsets, sigmas))]
    found = list(pool.map(partial(_find_trails, stack_path=str(stack_path), median_path=str(median_path),
                                  reference_path=str(reference_path), sky=float(np.median(reference[::4, ::4])),
                                  count_path=str(count_path), fwhm=fwhm, flag_sigma=flag_sigma), jobs))
    median_path.unlink()
    reference_path.unlink()
    count_path.unlink()
    return ([t for t, _ in found], [d for _, d in found], static, (bright, compact),
            (meshes, reference))  # the sky as it was before any masking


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


def _richest(found, order, temporary: Path, pool) -> str:
    """The filter whose frames show the most stars, judged from a few frames spread over each."""
    jobs, names = [], []
    for k, (name, members) in enumerate(found.lights.items()):
        for i in sorted({int(n) for n in np.linspace(0, len(members) - 1, _PROBES)}):
            jobs.append(_job(found, order, name, members[i], temporary / f"probe_{k}_{i}.npy"))
            names.append(name)
    best = {}
    for job, name, (detected, *_) in zip(jobs, names,
                                         pool.map(partial(_calibrate_one, masters_dir=str(temporary)), jobs)):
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
    dark_of: dict         # light path -> the exposure of the dark it takes
    scaled: set           # paths of the lights whose dark is scaled
    dark_temperature: dict  # exposure -> sensor temperature of those darks, or None
    tolerance: float
    excluded: list        # lights left out, with the reason
    flat_warnings: dict   # filter -> the nights without flats of their own
    checked: list         # headers the calibration frames were matched to the lights on
    not_checked: list     # headers no frame carries
    all_lights: list      # every light asked for, those left out too
    flat_frames: list     # every flat of the lights' filters
    set_of: dict          # flat path -> the set it belongs to
    calibration_dates: dict = field(default_factory=dict)
    temperature_left_out: dict | None = None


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
        could = _scaling_could(_temperature_left_out(science, darks, excluded, bool(bias)))
        raise StackError(f"no light is within {tolerance:g} C of the darks' temperature, {reference:.1f} C; {could}")
    return kept, excluded


def _temperature_left_out(science, darks, excluded, bias: bool) -> dict:
    """Of the lights left out for their temperature, how many are near enough the darks' for dark scaling to try."""
    reference = float(np.median([float(f.header["CCD-TEMP"]) for f in darks if "CCD-TEMP" in f.header]))
    left_out = {e["file"] for e in excluded}
    near = sum(str(f.path) in left_out and abs(float(f.header["CCD-TEMP"]) - reference) <= _MOST_APART
               for f in science)
    return {"lights": len(left_out), "scale_darks_could_try": int(near), "bias": bias}


def _scaling_could(warm: dict) -> str:
    given = "bias frames given" if warm["bias"] else "it needs --bias, which was not given"
    return (f"{warm['lights']} lights are left out for their temperature; --scale-darks could try "
            f"{warm['scale_darks_could_try']} of them ({given}). Scaling across temperatures has been tested only on "
            "simulated darks.")


def _scaled_darks(science, offered: dict, tolerance):
    """For ``--scale-darks``: the lights that can be calibrated, the dark each takes, those whose dark is scaled, the
    darks' temperatures, and the lights left out. ``offered`` holds every dark frame by its exposure."""
    # darks of other camera settings are not candidates; with none left, all stay, for the camera check to refuse
    settings_of = {key: {_value(f.header, key) for f in science} for key in _CAMERA_KEYS}
    usable = {e: matching for e, members in offered.items()
              if (matching := [f for f in members
                               if all(_value(f.header, key) in values for key, values in settings_of.items())])}
    temperature = {}
    for exposure, members in (usable or offered).items():
        found = [_temperature(f) for f in members if _temperature(f) is not None]
        temperature[exposure] = float(np.median(found)) if found else None
    kept, dark_of, scaled, excluded = [], {}, set(), []
    for frame in science:
        own, at = float(frame.header["EXPOSURE"]), _temperature(frame)
        source = choose_dark(own, at, temperature, tolerance)
        apart = _apart(at, temperature[source])
        if apart > _MOST_APART:
            excluded.append({"file": str(frame.path),
                             "reason": f"sensor at {at:.1f} C, darks at {temperature[source]:.1f} C: more than "
                                       f"{_MOST_APART:g} C apart"})
            continue
        kept.append(frame)
        dark_of[frame.path] = source
        if source != own or apart > tolerance:
            scaled.add(frame.path)
    if not kept:
        raise StackError(f"no light is within {_MOST_APART:g} C of a dark's temperature")
    used = {e: (usable or offered)[e] for e in sorted(set(dark_of.values()))}
    for exposure, members in used.items():
        found = [_temperature(f) for f in members if _temperature(f) is not None]
        if found and max(_apart(t, temperature[exposure]) for t in found) > tolerance:
            raise StackError(f"the {exposure:g} s darks are not all at one temperature")
    return kept, dark_of, scaled, {e: temperature[e] for e in used}, excluded, used


def _raw_or_master(raw: list, built: list, what: str) -> list:
    """The raw frames of one calibration set, or the one master given in their place."""
    if raw and built:
        raise StackError(f"both raw {what} and a master of them: give one or the other")
    if len(built) > 1:
        raise StackError(f"several master {what}: give one")
    return raw or built


def _inputs(lights, obj, flats, darks, bias, temperature_tolerance, nightly_flats=False, scale_darks=False,
            flats_for=()) -> _Inputs:
    science = frames.scan(lights, imagetyp="LIGHT", obj=obj)
    if not science:
        raise StackError(f"no lights of {obj!r}")
    _exposures(science)
    all_lights = science
    wanted = {float(f.header["EXPOSURE"]) for f in science}
    all_darks, dark_masters = frames.scan(darks, imagetyp="DARK"), frames.scan(darks, imagetyp="MASTER DARK")
    _exposures([*all_darks, *dark_masters])
    offered = {}
    for frame in (*all_darks, *dark_masters):
        offered.setdefault(float(frame.header["EXPOSURE"]), []).append(frame)

    def darks_of(exposure, members):
        """The raw darks of one exposure among ``members``, or their master."""
        of = {f.path for f in members}
        raw, built = ([f for f in found if f.path in of] for found in (all_darks, dark_masters))
        return _raw_or_master(raw, built, f"{exposure:g} s darks")

    missing = sorted(wanted - set(offered))
    if not offered or (missing and not scale_darks):
        advice = " (--scale-darks takes them from darks of another exposure)" if offered else ""
        raise StackError(f"no darks of {', '.join(f'{e:g} s' for e in missing)}{advice}")
    if scale_darks:
        science, dark_of, scaled, dark_temperature, excluded, used_darks = _scaled_darks(science, offered,
                                                                                         temperature_tolerance)
        groups = {e: darks_of(e, members) for e, members in used_darks.items()}
    else:
        groups = {e: darks_of(e, offered[e]) for e in sorted(wanted)}
    dark_frames = [f for members in groups.values() for f in members]
    bias_frames = _raw_or_master(frames.scan(bias, imagetyp="BIAS"), frames.scan(bias, imagetyp="MASTER BIAS"), "bias")
    colour = next((f for f in science if "BAYERPAT" in f.header), None)
    if colour:
        raise StackError(f"{colour.path} is from a colour camera (BAYERPAT); only monochrome frames are stacked")
    if scale_darks and scaled and not bias_frames:
        raise StackError("--scale-darks needs the bias: give --bias")
    checked, not_checked = _check_camera(science, dark_frames, bias_frames)
    warm = None
    all_filters = sorted({f.filter_name for f in science})
    every_temperature = all("CCD-TEMP" in f.header for f in science)
    if scale_darks:
        compared = all(t is not None for t in dark_temperature.values())
        within = _MOST_APART
        warmth = [_temperature(f) for f in bias_frames if _temperature(f) is not None]
        if warmth and compared:
            middle = float(np.median(warmth))
            if min(_apart(middle, t) for t in dark_temperature.values()) > temperature_tolerance:
                raise StackError(f"the bias frames are not at the darks' temperature: {middle:.1f} C")
    else:
        offered_lights = science
        science, excluded = _check_temperature(science, dark_frames, bias_frames, temperature_tolerance)
        if excluded:
            warm = _temperature_left_out(offered_lights, dark_frames, excluded, bool(bias_frames))
        compared = excluded is not None
        within = temperature_tolerance
        dark_of, scaled = {f.path: float(f.header["EXPOSURE"]) for f in science}, set()
        dark_temperature = {}
    (checked if compared and every_temperature else not_checked).append("CCD-TEMP")
    lost = [name for name in all_filters if not any(f.filter_name == name for f in science)]
    if lost:
        could = f"; {_scaling_could(warm)}" if warm else ""
        raise StackError(f"no {', '.join(lost)} light is within {within:g} C of the darks' temperature{could}")
    by_filter = {name: [f for f in science if f.filter_name == name]
                 for name in sorted({f.filter_name for f in science})}
    for name, found in by_filter.items():
        exposures = sorted({float(f.header["EXPOSURE"]) for f in found})
        if len(exposures) != 1:
            raise StackError(f"the {name} lights have several exposure times: {exposures}")
    for name, found in by_filter.items():
        if len(found) < _MIN_FRAMES:
            raise StackError(f"{name}: only {len(found)} lights; a filter needs {_MIN_FRAMES}")
    names = [master_name(obj, name) for name in by_filter]
    if len(set(names)) != len(names):
        raise StackError(f"two filter names give the same file name: {', '.join(by_filter)}")
    flat_frames = frames.scan(flats, imagetyp="FLAT")
    built_flats = frames.scan(flats, imagetyp="MASTER FLAT")
    for name in by_filter:
        if any(f.filter_name == name for f in built_flats) and any(f.filter_name == name for f in flat_frames):
            raise StackError(f"both raw {name} flats and a master of them: give one or the other")
    if not bias_frames and any(f.filter_name in by_filter for f in flat_frames):
        raise StackError("no bias frames: raw flats need them, or a master bias")
    flat_frames = [*flat_frames, *built_flats]
    flats_of_filter = {name: [f for f in flat_frames if f.filter_name == name] for name in by_filter}
    missing = [name for name, found in flats_of_filter.items() if not found]
    if missing:
        raise StackError(f"no flats for {', '.join(missing)}; {_sets_found(flat_frames)}")
    used = [*science, *dark_frames, *bias_frames, *(f for f in flat_frames if f.filter_name in by_filter)]
    _check_size(used)
    for frame in used:
        if int(frame.header.get("BITPIX", 16)) < 0 and not frames.is_master(frame.header):
            raise StackError(f"{frame.path} has floating point pixels, not a camera's raw counts")
    flat_frames = [f for f in flat_frames if f.filter_name in by_filter]
    set_of = flatsets.ids(flat_frames)
    named = _named_flats(flats_for, by_filter, flats_of_filter, set_of)
    flats_by_filter, flat_of, flat_warnings = {}, {}, {}
    for name, members in by_filter.items():
        taken = {frame.path: nights.night(frame.header) for frame in flats_of_filter[name]}
        by_night = {n: [p for p, at in taken.items() if at == n] for n in sorted({at for at in taken.values() if at})}
        lit = {f.path: nights.night(f.header) for f in members}
        undated = sum(at is None for at in taken.values())  # without every flat's time they cannot be told apart
        chosen = nights.match(set(lit.values()), {} if undated or not nightly_flats else by_night)
        said_for = {night: sets for (of, night), sets in named.items() if of == name}
        for night, sets in said_for.items():
            chosen[night] = "+".join(sets)
            by_night[chosen[night]] = [p for p in taken if set_of[p] in sets]
        flat_of.update({path: chosen[night] for path, night in lit.items()})
        flats_by_filter[name] = {n: by_night[n] for n in sorted({n for n in chosen.values() if n})}
        if None in chosen.values():
            flats_by_filter[name][None] = list(taken)
        built = {f.path for f in built_flats if f.filter_name == name}
        if built and any(len(paths) > 1 for paths in flats_by_filter[name].values()):
            raise StackError(f"several master {name} flats: give one, each night's with --nightly-flats, or "
                             "say which with --flats-for")
        without = sorted(str(night or "unknown") for night, flats_of in chosen.items() if flats_of is None)
        if nightly_flats and without:
            said = []
            dated = [night for night in without if night != "unknown"]
            if dated:
                why = f"{undated} flats have no readable time" if undated else "no flats of their own"
                said.append(f"the lights of {', '.join(dated)} take the combined flat of every night ({why})")
            if "unknown" in without:
                said.append("lights with no readable time take the combined flat")
            flat_warnings[name] = "; ".join(said)
    darks_by_exposure = {e: [f.path for f in members] for e, members in groups.items()}
    return _Inputs(by_filter, flats_by_filter, flat_of, darks_by_exposure, [f.path for f in bias_frames],
                   dark_of, scaled, dark_temperature, temperature_tolerance, excluded or [], flat_warnings, checked,
                   not_checked, all_lights, flat_frames, set_of,
                   _calibration_dates(science, dark_frames, bias_frames, flats_by_filter, flat_frames), warm)


def _sets_found(flats) -> str:
    """The flat sets there are, each with its filters; none is offered in another's place."""
    if not flats:
        return "no flats were found"
    set_of = flatsets.ids(flats)
    sets: dict = {}
    for frame in flats:
        sets.setdefault(set_of[frame.path], set()).add(frame.filter_name)
    return "the flat sets found are " + ", ".join(f"{name} ({', '.join(sorted(of))})" for name, of in sorted(sets.items()))


def _dates(found: list, lit: tuple | None = None) -> dict:
    """When the frames ``found`` were taken, by the evening their night began, and how many days that is from the
    lights of ``lit`` at its nearest and farthest."""
    taken = [nights.night(f.header) for f in found]
    dated = sorted(t for t in taken if t)
    out = {"frames": len(found), "first": dated[0] if dated else None, "last": dated[-1] if dated else None}
    if len(dated) < len(found):
        out["undated"] = len(found) - len(dated)
    if any(frames.is_master(f.header) for f in found):
        out["from_master"] = True
    if dated and lit:
        apart = [abs((date.fromisoformat(t) - date.fromisoformat(n)).days) for t in set(dated) for n in set(lit)]
        out["days_from_lights"] = [min(apart), max(apart)]
    return out


def _calibration_dates(science, darks, bias, flats_by_filter, flat_frames) -> dict:
    """The dates of the lights and of each kind of calibration frame taken for them."""
    of_lights = sorted({n for f in science if (n := nights.night(f.header))})
    lit = of_lights or None
    by_path = {f.path: f for f in flat_frames}
    return {"lights": {"first": lit and lit[0], "last": lit and lit[-1]},
            **({"bias": _dates(bias, lit)} if bias else {}),
            "darks": _dates(darks, lit),
            "flats": {name: _dates([by_path[p] for p in dict.fromkeys(p for v in by_night.values() for p in v)], lit)
                      for name, by_night in flats_by_filter.items()}}


def _named_flats(flats_for, by_filter, flats_of_filter, set_of) -> dict:
    """(filter, night) -> the sets of flats ``flats_for`` names for those lights; a filter's own entry wins."""
    out = {}
    entries = sorted((FLATS_FOR.match(pair) for pair in flats_for), key=lambda m: m["filter"] is not None)
    for entry in entries:
        pair, only, night, sets = entry[0], entry["filter"], entry["night"], entry["sets"].split("+")
        if only is not None and only not in by_filter:
            raise StackError(f"flats_for {pair}: no lights in the filter {only!r}: there are {', '.join(by_filter)}")
        unknown = sorted(set(sets) - set(set_of.values()))
        if unknown:
            raise StackError(f"flats_for {pair}: no set of flats {', '.join(unknown)}; there are "
                             f"{', '.join(sorted(set(set_of.values())))}")
        of = [name for name in ([only] if only else by_filter)
              if any((nights.night(f.header) or "undated") == night for f in by_filter[name])]
        if not of:
            raise StackError(f"flats_for {pair}: no lights of {night}")
        for name in of:
            have = {set_of[f.path] for f in flats_of_filter[name]}
            lacking = ", ".join(sorted(set(sets) - have))
            if lacking:
                advice = f"; name that filter's own with {name}:{night}=SET" if only is None and have else ""
                raise StackError(f"flats_for {pair}: no {name} flats in {lacking}{advice}")
            out[name, None if night == "undated" else night] = sets
    return out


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


def _leftovers(out: Path) -> list:
    """The temporary folders in ``out`` that are still there."""
    return sorted(p for p in out.glob(".stack-*") if p.is_dir())


def _copied_kinds(settings) -> list:
    """The endings of the masters that may have an XISF copy."""
    return ["", *(["_autocrop"] if settings.autocrop else []), *(["_drizzle"] if settings.drizzle != "off" else [])]


def _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep, xisf_copies=False) -> _Prepared:
    """Every check that needs no pixels. Writes nothing."""
    out = Path(out)
    for folder in (out, *([Path(keep)] if keep is not None else [])):
        _check_writable(folder)
    found = _inputs(lights, obj, flats, darks, bias, settings.temperature_tolerance, settings.nightly_flats,
                    settings.scale_darks, settings.flats_for)
    for name, warning in found.flat_warnings.items():
        print(f"{COMMAND}: warning: {name}: {warning}", file=sys.stderr, flush=True)
    by_filter = found.lights
    if warm := found.temperature_left_out:
        print(f"{COMMAND}: warning: {_scaling_could(warm)}", file=sys.stderr, flush=True)
    for folder in _leftovers(out):
        print(f"{COMMAND}: warning: {folder} was left by an earlier run that was killed; delete it to free its "
              "space, unless that run is still going", file=sys.stderr, flush=True)
    for frame in (f for members in by_filter.values() for f in members):
        _need([frame], *_LIGHT_NUMBERS, "DATE-OBS")
        try:
            _minutes(frame.header)
        except ValueError:
            raise HeaderError(f"{frame.path}: DATE-OBS {frame.header['DATE-OBS']!r} is not a FITS date and time") from None
        for key in _LIGHT_NUMBERS:
            _number(frame, key)
    unknown = sorted({pair.rpartition("=")[0] for pair in settings.filter_sharpness} - set(by_filter))
    if unknown:
        raise StackError(f"filter_sharpness names no lights: {', '.join(unknown)}; there are {', '.join(by_filter)}")
    if settings.reference_filter is not None and settings.reference_filter not in by_filter:
        raise StackError(f"no lights in the reference filter {settings.reference_filter!r}: "
                         f"there are {', '.join(by_filter)}")
    report_file = report_path(out, obj)
    kinds = [kind for kind, _, _ in OUTPUTS] + (["_autocrop"] if settings.autocrop else [])
    kinds += ["_drizzle", "_drizzle_weight"] if settings.drizzle != "off" else []
    targets = [out / master_name(obj, name, kind) for name in by_filter for kind in kinds]
    if xisf_copies:
        targets += [(out / master_name(obj, name, kind)).with_suffix(".xisf")
                    for name in by_filter for kind in _copied_kinds(settings)]
    if settings.flag_outliers:
        targets.append(outliers_path(out, obj))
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
    """For each night of one filter's lights, which flat it takes; empty when all take the combined flat unasked."""
    if name not in found.flat_warnings and list(found.flats[name]) == [None]:
        return {}
    out = {}
    for frame in found.lights[name]:
        flats_of = found.flat_of[frame.path]
        entry = out.setdefault(nights.night(frame.header) or "unknown",
                               {"flats_of": flats_of or "combined", "flats": len(found.flats[name][flats_of]),
                                "lights": 0})
        entry["lights"] += 1
    return out


def _light_ranges(found: _Inputs, name: str, stacked=None) -> list:
    """For each night of one filter's lights: the files, how they were taken, and the files of the flats they take."""
    by_night: dict = {}
    for frame in found.lights[name]:
        if stacked is None or str(frame.path) in stacked:  # a run speaks of what it stacked, not of what it was given
            by_night.setdefault(nights.night(frame.header) or "undated", []).append(frame)
    asked = [f for f in found.all_lights if f.filter_name == name]
    of_filter = [f for f in found.flat_frames if f.filter_name == name]
    out = []
    for night, members in sorted(by_night.items()):
        taken = set(found.flats[name][found.flat_of[members[0].path]])
        sets: dict = {}
        for flat in of_filter:
            if flat.path in taken:
                sets.setdefault(found.set_of[flat.path], []).append(flat)
        out.append({"night": night, **flatsets.span(members, asked, found.all_lights), **flatsets.camera(members),
                    "flats": [{"set": of, **flatsets.span(sets[of], of_filter, found.flat_frames)} for of in sorted(sets)]})
    return out


def _size(found: _Inputs) -> tuple:
    header = next(iter(found.lights.values()))[0].header
    return int(header["NAXIS1"]), int(header["NAXIS2"])


def _finer(settings: Settings) -> float | None:
    """The drizzle scale a run may take; 0 for none."""
    return {"off": 0.0, "auto": 2.0}.get(settings.drizzle) if settings.drizzle in ("off", "auto") else float(settings.drizzle)


def _temporary_bytes(found: _Inputs, settings: Settings, xisf_copies: bool) -> int:
    """The most temporary disk a run takes."""
    width, height = _size(found)
    calibration = max(len(found.bias), *(len(v) for v in found.darks.values()),
                      *(len(v) for by_night in found.flats.values() for v in by_night.values()))
    counts = [len(members) for members in found.lights.values()]
    finer = _finer(settings)
    # the calibrated lights, each with its saturation mask, the registered frames of the filter with the most, and the
    # flats. One filter is calibrated at a time, unless star sizes are matched, which needs them all first
    calibrated = sum(counts) if settings.match_star_sizes else max(counts)
    frames_on_disk = 1.25 * calibrated + max(counts) + sum(len(v) for v in found.flats.values())
    if finer:  # its calibrated frames stay for the drizzle, and each filter's finer master
        frames_on_disk += max(counts) + 2 * finer ** 2 * len(counts)
    if settings.flag_outliers:  # the count of frames at each pixel, and what rejection is to leave in
        frames_on_disk += max(counts) * 0.25 + 0.5
    if finer or settings.flag_outliers:  # what rejection took from each frame
        frames_on_disk += max(counts) * 0.25
    # each finished filter's master, variance, coverage and mask wait there until the end; cropped, one more copy
    frames_on_disk += (3.75 if settings.autocrop else 2.75) * len(counts)
    if xisf_copies:
        frames_on_disk += (1 + settings.autocrop + (finer or 0) ** 2) * len(counts)
    # before the lights, the raw frames of one calibration set, with the masters made so far
    frames_on_disk = max(frames_on_disk, 0.5 * calibration + sum(len(v) for v in found.flats.values()))
    return int(frames_on_disk * width * height * 4)


def _short_of_disk(needed: int, free: int, out) -> str | None:
    if free >= needed:
        return None
    return (f"the run may need {needed / 1e9:.1f} GB of temporary disk and {free / 1e9:.1f} GB is free in {out}; "
            "it starts all the same, and stops if the disk fills")


def plan(*, lights, obj: str, flats, darks, bias, catalogue, out, settings: Settings = Settings(), keep=None,
         xisf_copies: bool = False) -> dict:
    """What ``run`` would do with the same inputs, after the same checks, without doing or writing any of it."""
    prepared = _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep, xisf_copies)
    found = prepared.found
    exposures = {name: float(members[0].header["EXPOSURE"]) for name, members in found.lights.items()}
    width, height = _size(found)
    frame_bytes = width * height * 4
    calibration = max(len(found.bias), *(len(v) for v in found.darks.values()),
                      *(len(v) for by_night in found.flats.values() for v in by_night.values()))
    counts = [len(members) for members in found.lights.values()]
    finer = _finer(settings)
    needed = _temporary_bytes(found, settings, xisf_copies)
    free = disk.free_bytes(out)
    if warning := _short_of_disk(needed, free, out):
        print(f"{COMMAND}: warning: {warning}", file=sys.stderr, flush=True)
    return {"object": obj,
            "filters": {name: {"lights": len(members), "exposure_s": exposures[name],
                               "flats": len({p for v in found.flats[name].values() for p in v}),
                               "darks": sum(len(found.darks[e]) for e in {found.dark_of[f.path] for f in members}),
                               **({"dark_exposures_s": sorted({found.dark_of[f.path] for f in members}),
                                   "scaled_lights": sum(f.path in found.scaled for f in members)}
                                  if settings.scale_darks else {}),
                               "flat_nights": _flat_nights(found, name),
                               "light_ranges": _light_ranges(found, name),
                               **({"flat_warning": found.flat_warnings[name]} if name in found.flat_warnings else {})}
                        for name, members in found.lights.items()},
            "flat_sets": flatsets.describe(found.flat_frames, found.set_of),
            "calibration_dates": found.calibration_dates,
            **({"temperature_left_out": found.temperature_left_out} if found.temperature_left_out else {}),
            "bias": len(found.bias),
            "excluded": found.excluded,
            "calibration_match": {"checked": found.checked, "not_checked": found.not_checked},
            "outputs": [str(p) for p in (*prepared.targets, prepared.report_file)],
            "temporary_disk_bytes": needed,
            "free_disk_bytes": free,
            **({"disk_warning": warning} if warning else {}),
            **({"leftover_temporary": [str(p) for p in left]} if (left := _leftovers(prepared.out)) else {}),
            "peak_memory_bytes": memory.peak_bytes(width, height, lights=max(counts), calibration=calibration,
                                                   rejection=settings.rejection, drizzle=finer)}


def run(*, lights, obj: str, flats, darks, bias, catalogue, out, settings: Settings = Settings(), keep=None,
        xisf_copies: bool = False) -> dict:
    """Stack every filter of ``obj`` into ``out`` and return the report. ``keep`` is a folder of calibration masters:
    those in it that still fit their frames are used, and those built are added to it. With ``xisf_copies`` each master
    is also written as XISF."""
    prepared = _prepare(lights, obj, flats, darks, bias, catalogue, out, settings, keep, xisf_copies)
    out, found, table = prepared.out, prepared.found, prepared.table
    report_file, targets = prepared.report_file, prepared.targets
    by_filter, flats_by_filter, dark_paths, bias_paths = found.lights, found.flats, found.darks, found.bias
    out.mkdir(parents=True, exist_ok=True)
    needed = _temporary_bytes(found, settings, xisf_copies)
    if warning := _short_of_disk(needed, disk.free_bytes(out), out):
        print(f"{COMMAND}: warning: {warning}", file=sys.stderr, flush=True)

    with tempfile.TemporaryDirectory(dir=out, prefix=".stack-") as temporary, disk.told(out, needed), \
            ProcessPoolExecutor(_WORKERS, mp_context=multiprocessing.get_context(_start_method())) as pool:
        temporary = Path(temporary)
        kept = cache.Cache(keep)
        bias_key = cache.fingerprint(bias_paths)
        bias_master = (kept.master("bias", bias_key, partial(calibrate.master, bias_paths, scratch=temporary))
                       if bias_paths else None)
        for exposure, paths in dark_paths.items():
            dark = kept.master(f"dark {exposure:g} s", cache.fingerprint(paths), partial(calibrate.master, paths, scratch=temporary))
            np.save(temporary / f"dark_{exposure:g}.npy", dark)
            np.save(temporary / f"hot_{exposure:g}.npy", calibrate.hot_pixels(dark, settings.hot_sigma))
        if found.scaled:
            np.save(temporary / "bias.npy", bias_master)
        order = {name: i for i, name in enumerate(by_filter)}
        for name, by_night in flats_by_filter.items():
            for flat_night, paths in by_night.items():
                label = f"flat {_safe(name)}" + (f" {_safe(flat_night)}" if flat_night else "")
                flat = kept.master(label, cache.fingerprint(paths, bias_key),
                                   partial(calibrate.master_flat, paths, bias_master, scratch=temporary))
                np.save(temporary / _flat_file(order[name], flat_night), flat)
        shape = dark.shape
        del bias_master, dark, flat

        excluded = list(found.excluded)

        def calibrated_frames(name):
            jobs = [_job(found, order, name, f, temporary / f"{order[name]}_{i}.npy")
                    for i, f in enumerate(by_filter[name])]
            detected = pool.map(partial(_calibrate_one, masters_dir=str(temporary)), jobs)
            return [_Frame(raw, Path(job[2]), measured, job[3], factor, from_ratio)
                    for raw, job, (measured, factor, from_ratio) in zip(by_filter[name], jobs, detected)]

        reference_filter = settings.reference_filter or _richest(found, order, temporary, pool)
        print(f"reference filter {reference_filter or '(none)'}", flush=True)
        first = calibrated_frames(reference_filter)
        reference = _best(first)
        if table is None:
            table = astrometry.read_table(catalogue, near=astrometry.search_region(reference.raw.header, shape))
        solution = astrometry.solve(reference.stars, table, reference.raw.header, shape,
                                    date_obs=str(reference.raw.header["DATE-OBS"]))
        if solution.warning:
            print(f"{COMMAND}: warning: {solution.warning}", file=sys.stderr, flush=True)
        protect = combine.protection_mask(reference.stars, shape, settings.protect_peak_sigma,
                                          settings.protect_radius_fwhm)

        report = {
            "object": obj,
            "settings": asdict(settings),
            "inputs": {"lights": {n: [str(f.path) for f in v] for n, v in by_filter.items()},
                       "flats": [str(p) for by_night in flats_by_filter.values()
                                 for p in dict.fromkeys(p for v in by_night.values() for p in v)],
                       "darks": [str(p) for v in dark_paths.values() for p in v], "bias": [str(p) for p in bias_paths],
                       "flats_taken": {name: {nights.night(f.header) or "undated":
                                              [str(p) for p in found.flats[name][found.flat_of[f.path]]]
                                              for f in members} for name, members in by_filter.items()},
                       "catalogue": str(catalogue),
                       "catalogue_version": astrometry.catalogue_version(catalogue)},
            "reference_filter": reference_filter,
            "reference_frame": str(reference.raw.path),
            "astrometry": {"n_matched": solution.n_matched,
                           "median_residual_arcsec": solution.median_residual_arcsec,
                           "warning": solution.warning},
            "excluded": excluded,
            "calibration_match": {"checked": found.checked, "not_checked": found.not_checked},
            "calibration_dates": found.calibration_dates,
            **({"temperature_left_out": found.temperature_left_out} if found.temperature_left_out else {}),
            "filters": {},
        }
        if keep is not None:
            report["calibration_cache"] = {"built": kept.built, "reused": kept.reused}

        keep_rectangle = np.ones(shape, bool)
        flagged, set_aside, not_found, untried = [], dict.fromkeys(outliers.CATEGORIES, 0), [], 0
        long_streaks = []
        scale = float(reference.raw.header["SCALE"])
        print(f"min_trail_length {settings.min_trail_length:g} arcsec = {settings.min_trail_length / scale:.0f} px",
              flush=True)
        for identifier in (*settings.keep_outliers, *settings.remove_outliers):
            parts = outliers.named(identifier)
            if parts is None or parts[0] not in by_filter:
                not_found.append(identifier)
        own = {pair.rpartition("=")[0]: float(pair.rpartition("=")[2]) for pair in settings.filter_sharpness}

        dark_warnings = {}

        def prepare(name):
            """One filter's frames calibrated, registered and held to the limits."""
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
            if warning := _dark_warning([frame for frame, _ in registered], found.dark_temperature):
                dark_warnings[name] = warning
                print(f"{COMMAND}: warning: {name}: {warning}", file=sys.stderr, flush=True)
            first_factor = own.get(name, 0.0 if settings.match_star_sizes else settings.sharpness)
            return (len(members), *_within_limits(registered, reference, name,
                                                  replace(settings, sharpness=first_factor)))

        def figures(measured):
            return [n["relative_snr"] for n in measured.numbers], [n["fwhm_px"] for n in measured.numbers]

        # the reference filter first: its calibrated frames are on disk already
        names = sorted(by_filter, key=lambda n: n != reference_filter)
        if settings.match_star_sizes:  # the factors rest on every filter's frames: all are prepared before any is stacked
            prepared_filters = {name: prepare(name) for name in names}
            frames_of = {name: figures(measured) for name, (_, _, measured, _) in prepared_filters.items()}
            factors = starsize.match(frames_of, {n: f for n, f in own.items() if n in frames_of})
            for name, (n_members, registered, measured, dropped) in prepared_filters.items():
                if factors[name] and name not in own:  # the weight limit again, on the weights that will be used
                    registered, measured, more = _within_limits(registered, reference, name,
                                                                replace(settings, sharpness=factors[name]))
                    prepared_filters[name] = (n_members, registered, measured, dropped + more)
            each = iter(prepared_filters.items())
        else:  # one filter at a time, so that only its calibrated frames are on disk
            factors = {name: own.get(name, settings.sharpness) for name in names}
            each = ((name, prepare(name)) for name in names)

        dropped_by_limits = []  # listed after every frame that did not register
        for name, (n_members, registered, measured, dropped) in each:
            frames_of_it = figures(measured)
            (result, mask, header, trail_records, trail_checks, numbers, half_covered, registered,
             advice, finer, listed, normalised) = _stack_filter(
                 registered, measured, reference, name, temporary, shape, protect, pool,
                 replace(settings, sharpness=factors[name]), {f.path: i for i, f in enumerate(by_filter[name])})
            dropped_by_limits.extend(dropped)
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
                **({"flat_nights": _flat_nights(found, name), "flat_warning": found.flat_warnings[name]}
                   if name in found.flat_warnings else {}),
                **({"dark_warning": dark_warnings[name]} if name in dark_warnings else {}),
                "light_ranges": _light_ranges(found, name, {str(frame.raw.path) for frame, _ in registered}),
                "median_noise": float(np.sqrt(np.nanmedian(result.variance))), "frames": [
                {"file": str(frame.raw.path), "weight": float(w), **number, "flat_night": found.flat_of[frame.raw.path],
                 **({"dark_exposure_s": frame.dark_exposure,
                     "dark_factor": 1.0 if frame.dark_factor is None else round(frame.dark_factor, 4),
                     "dark_factor_from": _factor_from(frame)}
                    if settings.scale_darks else {}),
                 "transform": transform.matrix.tolist(), "residual_px": round(transform.rms, 3),
                 "rejected_fraction": float(r), "trails": found_here}
                for (frame, transform), w, number, r, found_here in zip(registered, result.weights, numbers, result.rejected,
                                                              trail_records)],
                **({"local_normalization": normalised} if normalised else {}),
                "trail_check": trail_checks,
                "trail_pixels_without_data": int(np.count_nonzero((mask & combine.TRAIL_BIT > 0) & (result.coverage == 0)))}
            on_master = stars.detect(np.nan_to_num(result.image, nan=float(np.nanmedian(result.image))))
            report["filters"][name]["star_size"] = {
                "sharpness": factors[name],
                "predicted_fwhm_px_unweighted": round(starsize.predicted(*frames_of_it, 0.0), 3),
                "predicted_fwhm_px": round(starsize.predicted(*frames_of_it, factors[name]), 3),
                "fwhm_px": round(float(np.median(on_master.fwhm)), 3) if len(on_master.fwhm) else None,
                "noise_cost": round(starsize.noise_cost(*frames_of_it, factors[name]), 3)}
            if listed:
                items = _outlier_items(name, listed, registered, solution.wcs)
                flagged.extend(items)
                long_streaks.extend(listed.streaks(name))
                not_found.extend(listed.not_found)
                untried += max(sum(not t["near_star"] for t in items) - outliers.LINKED, 0)
                counts = {c: sum(d.category == c for found_on in listed.frames for d in found_on)
                          for c in outliers.CATEGORIES}
                set_aside = {c: set_aside[c] + counts[c] for c in set_aside}
                report["filters"][name]["outliers"] = {"flagged": len(items),
                                                       "near_star": sum(t["near_star"] for t in items),
                                                       "set_aside": counts}
                print(f"{name}: {len(items)} outliers flagged "
                      f"({report['filters'][name]['outliers']['near_star']} near stars)", flush=True)
            if finer is not None:
                finer_scale, pixfrac, image, weight = finer
                big = drizzle.scaled_header(header, finer_scale)
                big["DRZSCALE"] = (finer_scale, "output pixels per input pixel, each way")
                big["DRZPIXF"] = (pixfrac, "drizzle drop size")
                big["BUNIT"] = OUTPUTS[0][2]
                fits.writeto(temporary / master_name(obj, name, "_drizzle"), image, big)
                del big["BUNIT"]
                fits.writeto(temporary / master_name(obj, name, "_drizzle_weight"), weight, big)
                report["filters"][name]["drizzle"] = {"scale": finer_scale, "pixfrac": pixfrac,
                                                     "master": str(out / master_name(obj, name, "_drizzle"))}
                if warning := drizzle.uneven(weight):
                    print(f"{COMMAND}: warning: {name} drizzle: {warning}", file=sys.stderr, flush=True)
                    report["filters"][name]["drizzle"]["warning"] = warning
            print(f"{name}: {len(registered)} of {n_members} frames, "
                  f"{100 * float(result.rejected.mean()):.2f}% of pixels rejected", flush=True)
            if trail_checks:
                passed = sum(c["passes"] is True for c in trail_checks)
                print(f"{name}: {len(trail_checks)} trail{'s' * (len(trail_checks) > 1)} found, "
                      f"{'masked' if settings.mask_trails else 'not masked'}; "
                      f"{passed} of {len(trail_checks)} pass the check on the master", flush=True)
        sizes = [found_here["star_size"]["fwhm_px"] for found_here in report["filters"].values()]
        report["star_size_ratio"] = round(max(sizes) / min(sizes), 3) if all(sizes) else None
        excluded.extend(dropped_by_limits)
        if settings.flag_outliers:
            flagged.sort(key=lambda t: -t["significance"])
            for identifier in not_found:
                print(f"{COMMAND}: warning: no listed item {identifier}", file=sys.stderr, flush=True)
            listing = {"object": obj, "flag_sigma": settings.flag_sigma,
                       "min_trail_length_arcsec": settings.min_trail_length,
                       "min_trail_length_px": round(settings.min_trail_length / scale, 1),
                       "total": len(flagged), "near_star": sum(t["near_star"] for t in flagged),
                       "removed": sum(bool(t["removed"]) for t in flagged),
                       "set_aside": set_aside, "not_found": not_found, "lineup_limit": outliers.LINKED,
                       "not_tried_for_lineup": untried, "items": flagged, "long_streaks": long_streaks}
            (temporary / outliers_path(out, obj).name).write_text(json.dumps(listing, indent=1) + "\n")
            report["outliers"] = {"file": str(outliers_path(out, obj)), "strongest": flagged[:5],
                                  **{k: listing[k] for k in ("total", "near_star", "removed", "set_aside", "not_found")},
                                  "long_streaks": long_streaks}
        if settings.autocrop:
            try:
                report["autocrop"] = _write_cropped(temporary, obj, by_filter, keep_rectangle)
                for name, found_here in report["filters"].items():
                    found_here["autocrop"] = str(out / master_name(obj, name, "_autocrop"))
            except ValueError as error:
                raise StackError(f"autocrop: {error}") from error
        if xisf_copies:
            for name, found_here in report["filters"].items():
                made = [temporary / master_name(obj, name, kind) for kind in _copied_kinds(settings)]
                found_here["xisf"] = [str(out / xisf.write_copy(path).name) for path in made if path.exists()]
        # everything succeeded: only now do the outputs appear, so a failed run can simply be run again
        (temporary / report_file.name).write_text(json.dumps(report, indent=2) + "\n")
        publish_all((temporary / target.name, target) for target in (*targets, report_file)
                    # auto drizzle writes none where it advises against it
                    if "_drizzle" not in target.name or (temporary / target.name).exists())
    return report


def _remove_flagged(stack, detections, spare, chosen: dict, keep_flagged: bool) -> list:
    """Take each frame's listed items out of its registered frame: those away from stars unless all are to be kept, and
    those named for removal. A long streak that the trail search does not have goes the same way. Named items to keep,
    and all with ``keep_flagged``, are spared from rejection instead. Removal takes no pixel's last frame, and where it
    leaves two frames or fewer rejection leaves them in. Returns ``(frame, item, ys, xs)`` for what was taken out."""
    shape = stack.shape[1:]
    left = sum(np.isfinite(frame).astype(np.uint16) for frame in stack)
    out = []

    def spared(i, mask):
        if isinstance(spare, np.memmap):
            disk.reserve_frame(spare, i, mask.any(axis=1))
        spare[i][mask] = True

    for i, items in enumerate(detections):
        kept = np.zeros(shape, bool)  # what the caller named to keep, out of a neighbour's reach
        for item in items:
            if (i, item) in chosen["keep"] and (i, item) not in chosen["remove"]:
                kept[item.pixels(shape)] = True
        left_in = kept.copy()
        for item in (d for d in items if d.category is None or d.by_length):
            named = (i, item) in chosen["remove"]
            if not named and ((i, item) in chosen["keep"] or keep_flagged):
                if item.category is None:
                    left_in[item.pixels(shape)] = True
            elif named or not item.near_star:
                ys, xs = item.pixels(shape)
                take = np.isfinite(stack[i][ys, xs]) & (left[ys, xs] > 1) & ~kept[ys, xs]
                ys, xs = ys[take], xs[take]
                stack[i][ys, xs] = np.nan
                left[ys, xs] -= 1
                if ys.size:
                    out.append((i, item, ys, xs))
        spared(i, left_in)
    crowded = np.zeros(shape, bool)
    for _, _, ys, xs in out:
        few = left[ys, xs] <= 2
        crowded[ys[few], xs[few]] = True
    if crowded.any():
        for i in range(len(spare)):
            spared(i, crowded)
    return out


@dataclass
class _Listed:
    """One filter's detections, for the list of outliers."""
    frames: list        # of each registered frame, its detections
    groups: list        # those that line up
    numbers: list       # of each registered frame, its place among the filter's lights
    fwhm: float
    in_stack: dict = field(default_factory=dict)
    not_found: list = field(default_factory=list)
    removed: set = field(default_factory=set)

    def streaks(self, name: str) -> list:
        """The streaks set aside as satellites by their length alone: no list item, but noted, with an identifier that
        ``keep_outliers`` takes."""
        return [{"id": f"{name}-{self.numbers[i]}-{round(d.x)}-{round(d.y)}", "removed": id(d) in self.removed}
                for i, items in enumerate(self.frames) for d in items if d.by_length]

    def chosen(self, name: str, settings) -> dict:
        """The detections that ``keep_outliers`` and ``remove_outliers`` name, and the identifiers of this filter that
        name none."""
        out = {"keep": set(), "remove": set(), "not_found": []}
        for what, identifiers in (("keep", settings.keep_outliers), ("remove", settings.remove_outliers)):
            for identifier in identifiers:
                parts = outliers.named(identifier)
                if parts is None or parts[0] != name:
                    continue
                _, number, x, y = parts
                near = [(np.hypot(d.x - x, d.y - y), i, d) for i, items in enumerate(self.frames)
                        if self.numbers[i] == number for d in items if d.category is None or d.by_length]
                best = min(near, key=lambda t: t[0], default=None)
                if best and best[0] <= 3:
                    out[what].add((best[1], best[2]))
                else:
                    out["not_found"].append(identifier)
        return out


def _outlier_items(name: str, listed: _Listed, registered, wcs) -> list:
    """What the list says of each flagged detection of one filter."""
    arcsec = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600
    lineups = {}
    for number, members in enumerate(listed.groups, 1):
        times = np.array([_minutes(registered[i][0].raw.header) for i, _ in members])
        vx, vy = (np.polyfit(times, [getattr(d, axis) for _, d in members], 1)[0] for axis in ("x", "y"))
        ends = wcs.pixel_to_world([members[0][1].x, members[0][1].x + vx], [members[0][1].y, members[0][1].y + vy])
        group = {"group": f"{name}-{number}", "frames": len(members),
                 "arcsec_per_min": round(float(np.hypot(vx, vy)) * arcsec, 3),
                 "position_angle_deg": round(float(ends[0].position_angle(ends[1]).deg), 1)}
        lineups.update({id(d): group for _, d in members})
    items = []
    for i, ((frame, transform), found) in enumerate(zip(registered, listed.frames)):
        middle = Time(_minutes(frame.raw.header) * 60, format="unix").isot
        for d in (d for d in found if d.category is None):
            sky = wcs.pixel_to_world(d.x, d.y)
            fx, fy = transform.apply(d.x, d.y)
            line = lineups.get(id(d))
            short = outliers.streak(d, listed.fwhm) and not (d.near_star or d.touches_edge)
            reason = ("a short streak" if short else "lines up across frames" if line else
                      "near a bright star" if d.near_star else "differs from the other frames")
            items.append({
                "id": f"{name}-{listed.numbers[i]}-{round(d.x)}-{round(d.y)}", "filter": name,
                "frame": str(frame.raw.path), "time_utc": middle,
                "x": round(d.x, 1), "y": round(d.y, 1), "frame_x": round(float(fx), 1), "frame_y": round(float(fy), 1),
                "ra_deg": round(float(sky.ra.deg), 6), "dec_deg": round(float(sky.dec.deg), 6), "pixels": int(d.ys.size),
                "length_arcsec": round(d.length * arcsec, 1), "elongation": round(d.elongation, 2),
                "angle_deg": round(d.angle, 1), "flux": round(d.flux, 6), "peak": round(d.peak, 6),
                "significance": round(d.significance, 1),
                "star_likeness": round(float(min(d.sharpness / 2, 2 / max(d.sharpness, 1e-6)) / max(d.elongation, 1)), 2),
                "nearest_star_px": None if d.nearest_star is None else round(d.nearest_star, 1),
                "near_star": d.near_star, "touches_edge": d.touches_edge, "lineup": line,
                "removed": id(d) in listed.removed, "in_stack": listed.in_stack[id(d)], "reason": reason})
    return items


def outliers_path(out, obj: str) -> Path:
    return Path(out) / f"{_safe(obj)}_outliers.json"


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


def _spare_the_heaviest(measured: "_Grades", name: str) -> None:
    """A stack needs ``_MIN_FRAMES`` frames: where the weight limit alone would leave fewer, the heaviest of the frames it
    leaves out stay, with a warning."""
    kept = sum(reason is None for reason in measured.reasons)
    only_light = [i for i, reason in enumerate(measured.reasons)
                  if reason and reason.startswith("weight ") and ";" not in reason]
    for i in sorted(only_light, key=lambda i: -measured.numbers[i]["relative_snr"])[:max(_MIN_FRAMES - kept, 0)]:
        measured.reasons[i] = None
        print(f"{COMMAND}: warning: {name}: a frame below min_weight stays, or fewer than {_MIN_FRAMES} would be left",
              file=sys.stderr, flush=True)


def _half_covered(stack) -> np.ndarray:
    """Where at least half of the registered frames have data."""
    rows_per_strip = memory.strip_rows(len(stack), stack.shape[2])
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


def _minutes(header) -> float:
    """The middle of a frame's exposure, in minutes."""
    return (Time(str(header["DATE-OBS"])).unix + float(header["EXPOSURE"]) / 2) / 60


def _within_limits(registered, reference, name, settings):
    """One filter's frames that the limits leave in, their figures, and those left out."""
    measured = _grade(registered, reference, settings)
    _spare_the_heaviest(measured, name)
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
    return registered, measured, dropped


def _stack_filter(registered, measured, reference, name, temporary, shape, protect, pool, settings, order):
    """Normalise one filter's registered frames to its best frame, then reject and combine them."""
    anchor_frame, scales = measured.anchor, measured.scales
    numbers = [{**number, "flux_scale": float(scale)} for number, scale in zip(measured.numbers, scales)]
    offsets = [anchor_frame.stars.sky - scale * frame.stars.sky for (frame, _), scale in zip(registered, scales)]
    relative = [n["relative_fwhm"] for n in numbers]

    stack_path = temporary / "stack.npy"
    np.lib.format.open_memmap(stack_path, "w+", np.float32, (len(registered), *shape)).flush()
    jobs = [(i, str(frame.calibrated), transform, _hot_file(temporary, frame))
            for i, (frame, transform) in enumerate(registered)]
    flags_path = temporary / "flags.npy"
    np.lib.format.open_memmap(flags_path, "w+", np.uint8, (len(registered), *shape)).flush()
    list(pool.map(partial(_warp_one, stack_path=str(stack_path), flags_path=str(flags_path),
                          shape=shape,
                          keep_calibrated=settings.drizzle != "off"), jobs))
    half_covered = _half_covered(np.load(stack_path, mmap_mode="r"))  # before anything is masked
    normalised = None
    if settings.local_normalization != "off":
        stack = np.load(stack_path, mmap_mode="r+")
        normalised = localnorm.normalise(stack, scales, offsets, [nights.night(f.raw.header) for f, _ in registered],
                                         [frame.stars.sigma for frame, _ in registered],
                                         method=settings.local_normalization, protect=protect)
        stack.flush()
        del stack

    egain = float(anchor_frame.raw.header["EGAIN"])
    sigmas, gain = [frame.stars.sigma for frame, _ in registered], egain * frames.FULL_SCALE
    fwhm = float(np.median([n["fwhm_px"] for n in numbers]))
    found, detections, static, (bright, compact), sky = _search_trails(stack_path, temporary, scales, offsets, sigmas, gain, pool, fwhm,
                                            settings.flag_sigma if settings.flag_outliers else 0)
    min_length = settings.min_trail_length / float(anchor_frame.raw.header["SCALE"])
    found = [[t for t in frame_trails if t.length >= min_length] for frame_trails in found]
    listed, spare, spare_path = None, None, temporary / "spare.npy"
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

    if settings.flag_outliers:
        flags = np.load(flags_path, mmap_mode="r")
        for i, ((frame, _), items) in enumerate(zip(registered, detections)):
            outliers.classify(items, long_trails=found[i], repaired=flags[i] & combine.REPAIRED_BIT > 0, fwhm=fwhm,
                              min_length=min_length, shape=shape, bright=bright, compact=compact, stars_x=np.concatenate([static.x, static.saturated_x]),
                              stars_y=np.concatenate([static.y, static.saturated_y]))
        del flags
        groups = outliers.line_up(detections, [_minutes(f.raw.header) for f, _ in registered], fwhm)
        listed = _Listed(detections, groups, [order[f.raw.path] for f, _ in registered], fwhm)
        chosen = listed.chosen(name, settings)
        spare = np.lib.format.open_memmap(spare_path, "w+", bool, (len(registered), *shape))
        stack = np.load(stack_path, mmap_mode="r+")
        removed = _remove_flagged(stack, detections, spare, chosen, settings.keep_flagged)
        listed.removed = {id(item) for _, item, _, _ in removed}
        stack.flush()
        del stack
        listed.not_found = chosen["not_found"]
    rejected_path = temporary / "rejected.npy"
    rejected = None
    if settings.drizzle != "off" or listed:
        rejected = np.lib.format.open_memmap(rejected_path, "w+", bool, (len(registered), *shape))
        for i in range(len(registered)):  # the combine writes every frame's part of it
            disk.reserve_frame(rejected, i)
    result = combine.combine(np.load(stack_path, mmap_mode="r"), rejected_out=rejected, scales=scales, offsets=offsets,
                             sigmas=sigmas,
                             gain=gain, sky=sky, protect=protect, rejection=settings.rejection,
                             reject_sigma=settings.reject_sigma, signal_term=settings.signal_term,
                             widths=[number["fwhm_px"] for number in numbers],
                             sharpness=settings.sharpness, spare=spare)
    if listed:
        for i, _, ys, xs in removed:  # out of the drizzle as well
            rejected[i][ys, xs] = True
        stack = np.load(stack_path, mmap_mode="r")
        for i, items in enumerate(detections):
            for item in items:
                stays = np.isfinite(stack[i][item.ys, item.xs]) & ~rejected[i][item.ys, item.xs]
                part = float(stays.mean())
                listed.in_stack[id(item)] = "yes" if part >= 0.8 else "no" if part <= 0.2 else "partly"
        del stack, spare
        spare_path.unlink()
        if settings.drizzle == "off":
            del rejected
            rejected_path.unlink()
    mask = combine.pixel_mask(np.load(flags_path, mmap_mode="r"), np.load(stack_path, mmap_mode="r"), result.coverage)
    moves = [transform for _, transform in registered]
    advice = drizzle.advise(fwhm, moves, shape, result.weights)
    dropped_on = None
    if settings.drizzle != "off":
        scale = advice["scale"] if settings.drizzle == "auto" else float(settings.drizzle)
        if settings.drizzle != "auto" or scale > 1:
            pixfrac = settings.drizzle_pixfrac
            if not pixfrac:
                pixfrac = drizzle.choose_pixfrac(scale, moves, shape, result.weights)[0]
            if settings.mask_trails:
                for kept_out, flagged_as in zip(rejected, np.load(flags_path, mmap_mode="r")):  # a frame at a time
                    kept_out |= flagged_as & combine.TRAIL_BIT > 0
                del kept_out, flagged_as  # views of the mapped files, which are removed below

            def own_pixels():
                for i, ((frame, move), factor, offset) in enumerate(zip(registered, scales, offsets)):
                    image = np.float32(factor) * np.load(frame.calibrated) + np.float32(offset)
                    out = register.Transform(np.linalg.inv(move.matrix), 0, 0.0)
                    bad = register.warp_nearest(rejected[i].view(np.uint8), out, image.shape).astype(bool)
                    if normalised:
                        for y in range(0, image.shape[0], 256):
                            yy, xx = np.mgrid[y:min(y + 256, image.shape[0]), 0:image.shape[1]].astype(np.float64)
                            image[y:y + yy.shape[0]] -= localnorm.surface(normalised.coefficients[i], *out.apply(xx, yy),
                                                                          shape)
                    yield image, ~(bad | np.load(_hot_file(temporary, frame)))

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
    header["SWCREATE"] = f"{COMMAND} {__version__}"
    header["SHARPWT"] = (settings.sharpness, "sharpness factor of the frame weights")
    scaled = [f for f, _ in registered if f.dark_factor is not None]
    if scaled:
        header["DARKSCL"] = (float(np.median([f.dark_factor or 1.0 for f, _ in registered])),
                             "median factor on the dark's current")
        header["DARKSRC"] = (statistics.mode(f.dark_exposure for f in scaled), "[s] exposure of most darks scaled")
        how = {_factor_from(f) for f in scaled}
        header["DARKHOW"] = (how.pop() if len(how) == 1 else "both", "where the factor came from")
    records = [[_trail_record(t, transform) for t in frame_trails]
               for (_, transform), frame_trails in zip(registered, found)]
    checks = [{"file": str(frame.raw.path), "trail": k, **trails.check(result.image, trail, protect)}
              for (frame, _), frame_trails in zip(registered, found) for k, trail in enumerate(frame_trails)]
    if normalised:
        header["LOCNORM"] = (settings.local_normalization, "local normalization surface")
        numbers = [{**number, "background": [float(c) for c in found_on]}
                   for number, found_on in zip(numbers, normalised.coefficients)]
        normalised = {"method": settings.local_normalization,
                      "reference_frames": [str(registered[i][0].raw.path) for i in normalised.reference]}
    return (result, mask, header, records, checks, numbers, half_covered, registered, advice, dropped_on, listed,
            normalised)
