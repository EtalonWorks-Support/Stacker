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

"""subexpert-region: a piece of a frame or master as a picture and statistics that an agent can read.

The statistics come in two blocks of the same fields: ``region``, of the extracted pixels only, and ``whole_image``, of
the whole image they were cut from. All are of the unstretched pixels."""

import argparse
import json
import struct
import sys
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

from . import frames, history, register, stars, stopping
from .names import COMMAND, REGION

SIZE, SIZE_MIN, SIZE_MAX = 64, 16, 1024
_PICTURE_PX = 512       # a region smaller than this is enlarged to it, by whole pixels
_PANEL_PX = 192
_GAP = 4                # white px between the panels of a comparison
_MARGIN = 24            # px around a region in which a star at its edge is still measured
_LISTED = 10            # sources in the printed result; all are in the file
_MIN_STARS = 3          # fewer give no point spread function
_FEW_STARS = 10         # fewer, or widths that disagree by a tenth, and the result carries a caution
_ALL_STARS = 10 ** 7    # no cap on the stars measured
_MASTER = "adu/65535"   # the BUNIT of a subexpert master
_ANGLE = "angle_deg is of the long axis, from +x towards +y of the image array (clockwise as the picture shows it)"
_NOTES = {"scatter": "std and robust_sigma include stars and structure: they are noise only over blank sky; "
                    "noise_from_variance, where there is a variance file, is the noise the stack predicts",
          "psf": "every detection counts as a star; a galaxy's core or a knot among few stars can widen the result"}
_SAMPLE = 200_000       # pixels a background plane is fitted to, at most
_PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
_EXITS = {"ok": (0, "done"), "internal": (1, "anything unforeseen"), "usage": (2, "the command line cannot be read"),
          "inputs": (3, "a file, position or item cannot be used, or an output exists"),
          "settings": (5, "an option's value or combination cannot be used"), "io": (7, "a file cannot be read or written")}
_SCOPES = {"region": "of the extracted region only",
           "whole_image": "of the whole image the region was cut from, for comparison; not of the region"}


class _Refused(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _png(path: Path, grey: np.ndarray) -> None:
    """``grey``, rows of ``uint8``, as a PNG file."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = np.zeros((grey.shape[0], grey.shape[1] + 1), np.uint8)  # each row starts with its filter: none
    rows[:, 1:] = grey
    header = struct.pack(">IIBBBBB", grey.shape[1], grey.shape[0], 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
                     + chunk(b"IEND", b""))


def _stretch(data: np.ndarray) -> dict:
    """An asinh stretch for ``data``: black a little under its median, white at its bright end."""
    finite = data[np.isfinite(data)]
    if not finite.size:
        return {"type": "asinh", "black": 0.0, "white": 1.0, "softening": 1.0}
    middle = float(np.median(finite))
    sigma = max(float(1.4826 * np.median(np.abs(finite - middle))), 1e-9)
    black = middle - 2 * sigma
    white = max(float(np.percentile(finite, 99.8)), middle + 10 * sigma)
    return {"type": "asinh", "black": black, "white": white, "softening": 3 * sigma / (white - black)}


def _grey(data: np.ndarray, stretch: dict, factor: int) -> np.ndarray:
    """``data`` as 8-bit grey under ``stretch``, each pixel ``factor`` px wide; black where there is no data."""
    part = np.clip((np.nan_to_num(data, nan=stretch["black"]) - stretch["black"])
                   / (stretch["white"] - stretch["black"]), 0, 1)
    soft = stretch["softening"]
    grey = np.round(255 * np.arcsinh(part / soft) / np.arcsinh(1 / soft)).astype(np.uint8)
    return np.repeat(np.repeat(grey, factor, 0), factor, 1)


@dataclass
class _Image:
    data: np.ndarray        # float32, NaN where there is no data; frames and masters in units of full scale
    header: fits.Header
    wcs: object             # or None
    units: str
    times: float            # what turns a value of ``data`` into ``units``
    state: str
    starry: bool = True     # whether stars can be looked for: the values are light
    level: float | None = None          # the value of ``data`` from which a pixel is saturated; None: unknown
    marked: np.ndarray | None = None    # or the pixels the master's mask file marks as saturated
    variance: np.ndarray | None = None  # of a master, from its variance file


def _beside(path: Path, kind: str, shape):
    """The data of the file a master has beside it, or None."""
    other = path.with_name(f"{path.stem}_{kind}.fits")
    if not other.is_file():
        return None
    with fits.open(other) as hdul:
        data, header = hdul[0].data, hdul[0].header
        if data is None or data.shape != shape:
            return None
        return np.array(data), header.copy()


def _open(path) -> _Image:
    path = Path(path)
    try:
        with fits.open(path) as hdul:
            header, data = hdul[0].header.copy(), hdul[0].data
            if data is None or data.ndim != 2:
                raise _Refused("inputs", f"{path} holds no two-dimensional image")
            integer = data.dtype.kind in "iu"
            data = np.array(data, np.float32)
            data[~np.isfinite(data)] = np.nan
        unit = str(header.get("BUNIT", "")).strip()
        mask = _beside(path, "mask", data.shape) if unit == _MASTER else None
        variance = _beside(path, "variance", data.shape) if unit == _MASTER else None
    except OSError as error:
        raise _Refused("io", f"cannot read {path}: {error}") from error
    with warnings.catch_warnings():  # astropy says so of every header it fills in a date for
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header)
    wcs = wcs if wcs.has_celestial else None
    if unit == _MASTER:
        marked = None
        if mask is not None and "MASKSAT" in mask[1]:
            marked = mask[0] & int(mask[1]["MASKSAT"]) > 0
        return _Image(data, header, wcs, "ADU/65535", 1.0, "stacked master (calibrated and registered)",
                      level=stars.SATURATED, marked=marked, variance=None if variance is None else variance[0])
    if unit == "frames" or "**2" in unit:  # a master's coverage or variance
        return _Image(data, header, wcs, unit, 1.0, "image in its header's units, not a picture of light", starry=False)
    if integer and str(header.get("IMAGETYP", "")).strip():
        return _Image(data / np.float32(frames.FULL_SCALE), header, wcs, "ADU", frames.FULL_SCALE,
                      "raw frame (not calibrated)", level=stars.SATURATED)
    if integer:
        return _Image(data, header, wcs, "as stored", 1.0, "integer image that does not say it is a frame", starry=False)
    top = float(np.nanmax(data)) if np.isfinite(data).any() else 0.0
    scale = 2.0 * top if top > 0 else 1.0  # below the level taken for saturation, whatever the units are
    return _Image(data / np.float32(scale), header, wcs, "as stored", scale, "image of unknown units")


def _background(data: np.ndarray, times: float) -> dict:
    """A plane fitted to the sky: the pixels left after clipping what stands above it."""
    step = max(1, int(np.ceil(np.sqrt(data.size / _SAMPLE))))
    yy, xx = np.mgrid[0:data.shape[0]:step, 0:data.shape[1]:step]
    values = data[::step, ::step]
    keep = np.isfinite(values)
    if keep.sum() < 3:
        return {"level": None, "gradient_x_per_px": None, "gradient_y_per_px": None}
    design = np.stack([np.ones(values.shape), xx - (data.shape[1] - 1) / 2, yy - (data.shape[0] - 1) / 2], -1)
    for _ in range(5):
        plane = np.linalg.lstsq(design[keep], values[keep].astype(np.float64), rcond=None)[0]
        off = values - design @ plane
        spread = 1.4826 * np.median(np.abs(off[keep] - np.median(off[keep])))
        clipped = np.isfinite(values) & (np.abs(off - np.median(off[keep])) <= 3 * max(spread, 1e-9))
        if clipped.sum() < 3 or np.array_equal(clipped, keep):
            break
        keep = clipped
    return {"level": float(plane[0]) * times, "gradient_x_per_px": float(plane[1]) * times,
            "gradient_y_per_px": float(plane[2]) * times}


def _psf(found: list, arcsec: float | None) -> dict:
    """The width and shape of the unsaturated stars of ``found``: medians, with their standard errors."""
    used = [s for s in found if not s["saturated"]]
    empty = dict.fromkeys(("fwhm_px", "fwhm_arcsec", "fwhm_uncertainty_px", "eccentricity",
                           "eccentricity_uncertainty", "angle_deg", "angle_uncertainty_deg"))
    if len(used) < _MIN_STARS:
        return {**empty, "n_stars": len(used),
                "reason": f"{len(used)} unsaturated stars measured here; {_MIN_STARS} are needed", "caution": None}
    def middle(name):
        values = np.array([s[name] for s in used if s[name] is not None], float)
        if not values.size:
            return None, None
        return (float(np.median(values)),
                float(1.2533 * values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else None)

    width, width_error = middle("fwhm_px")
    ecc, ecc_error = middle("eccentricity")
    angle = angle_error = None
    shaped = [s for s in used if s["angle_deg"] is not None]
    if shaped:  # the mean direction of an axis: on doubled angles, the longer stars counting for more
        doubled = np.radians([2 * s["angle_deg"] for s in shaped])
        weight = np.array([s["eccentricity"] ** 2 for s in shaped])
        mean = (weight * np.exp(1j * doubled)).sum() / max(weight.sum(), 1e-12)
        length = min(float(np.abs(mean)), 1.0)
        angle = float(np.degrees(np.angle(mean)) / 2 % 180)
        angle_error = float(np.degrees(np.sqrt(-2 * np.log(max(length, 1e-6)) / len(shaped))) / 2)
    return {"fwhm_px": width, "fwhm_arcsec": width * arcsec if arcsec else None, "fwhm_uncertainty_px": width_error,
            "eccentricity": ecc, "eccentricity_uncertainty": ecc_error, "angle_deg": angle,
            "angle_uncertainty_deg": angle_error, "n_stars": len(used), "reason": None,
            "caution": "few stars, or they disagree: treat the width and shape as uncertain"
            if len(used) < _FEW_STARS or (width_error or 0) > 0.1 * width else None}


def _sources(image: _Image, box: tuple) -> list:
    """The stars whose centres lie in ``box`` (``x0, y0, width, height``), brightest first, in image pixels."""
    x0, y0, width, height = box
    left, top = max(x0 - _MARGIN, 0), max(y0 - _MARGIN, 0)
    around = image.data[top:y0 + height + _MARGIN, left:x0 + width + _MARGIN]
    if not image.starry or not np.isfinite(around).any():
        return []
    found = stars.resolved(stars.detect(around, _ALL_STARS))

    def inside(x, y):
        return x0 - 0.5 <= x < x0 + width - 0.5 and y0 - 0.5 <= y < y0 + height - 0.5

    def one(x, y, saturated, **measured):
        sky = image.wcs.pixel_to_world_values(x, y) if image.wcs is not None else (None, None)
        entry = {"x": round(x, 2), "y": round(y, 2), "region_x": round(x - x0, 2), "region_y": round(y - y0, 2),
                 "ra_deg": None if sky[0] is None else round(float(sky[0]), 6),
                 "dec_deg": None if sky[1] is None else round(float(sky[1]), 6), "saturated": saturated}
        for name in ("flux", "peak", "fwhm_px", "eccentricity", "angle_deg"):
            value = measured.get(name)
            entry[name] = None if value is None or not np.isfinite(value) else float(value)
        return entry

    def clipped(x, y):  # a star whose middle the master's mask marks
        return image.marked is not None and bool(image.marked[int(round(y)), int(round(x))])

    out = [one(float(x) + left, float(y) + top, clipped(x + left, y + top), flux=flux * image.times,
               peak=peak * image.times, fwhm_px=fwhm, eccentricity=ecc, angle_deg=angle)
           for x, y, flux, peak, fwhm, ecc, angle in zip(found.x, found.y, found.flux, found.peak, found.fwhm,
                                                         found.ecc, found.angle) if inside(x + left, y + top)]
    return [one(float(x) + left, float(y) + top, True) for x, y in zip(found.saturated_x, found.saturated_y)
            if inside(x + left, y + top)] + out


def _statistics(image: _Image, box: tuple, scope: str, arcsec: float | None = None) -> dict:
    """Every statistic of the pixels of ``image`` in ``box``; ``arcsec``, the size of a pixel where its header is not to
    say."""
    x0, y0, width, height = box
    here = (slice(y0, y0 + height), slice(x0, x0 + width))
    data = image.data[here]
    finite = data[np.isfinite(data)].astype(np.float64) * image.times
    if arcsec is None and image.wcs is not None:
        arcsec = float(np.mean(np.abs(image.wcs.proj_plane_pixel_scales()[0].to_value("arcsec"))))
    if arcsec is None and image.header.get("SCALE"):
        arcsec = float(image.header["SCALE"])
    saturated = None
    if image.marked is not None:
        saturated, how = int(image.marked[here].sum()), "the master's mask file"
    elif image.level is not None:
        saturated = int((data >= image.level).sum())
        how = f"values from {image.level * image.times:g} {image.units} up"
    else:
        how = "unknown: the image says nothing of its range"
    noise = None
    if image.variance is not None:
        variance = image.variance[here]
        if np.isfinite(variance).any():
            noise = float(np.sqrt(np.nanmedian(variance)))
    middle = float(np.median(finite)) if finite.size else None
    if image.starry:
        found = _sources(image, box)
        measured = {"count": len(found), "saturated": sum(s["saturated"] for s in found),
                    "psf": {"scope": scope, **_psf(found, arcsec)}, "sources": found}
    else:
        measured = {"count": None, "saturated": None, "sources": [],
                    "psf": {"scope": scope, **_psf([], arcsec), "n_stars": 0, "caution": None,
                            "reason": f"stars are not looked for in units of {image.units}"}}
    return {"units": image.units, "state": image.state,
            "pixels": {"count": int(data.size), "finite": int(finite.size), "no_data": int(data.size - finite.size),
                       "saturated": saturated, "saturation_from": how},
            **{name: float(function(finite)) if finite.size else None
               for name, function in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))},
            "median": middle,
            "robust_sigma": float(1.4826 * np.median(np.abs(finite - middle))) if finite.size else None,
            "noise_from_variance": noise,
            "percentiles": dict(zip(map(str, _PERCENTILES), np.percentile(finite, _PERCENTILES).tolist()))
            if finite.size else None,
            "background": {"scope": scope, **_background(data, image.times)},
            "stars": measured}


def _box(x: float, y: float, size: int, shape) -> tuple:
    """The ``size`` square around ``(x, y)``, cut at the image's edges."""
    if not (-0.5 <= x < shape[1] - 0.5 and -0.5 <= y < shape[0] - 0.5):
        raise _Refused("inputs", f"the position x={x:.1f}, y={y:.1f} is outside the image of "
                                 f"{shape[1]} x {shape[0]} pixels")
    x0, y0 = int(round(x)) - size // 2, int(round(y)) - size // 2
    left, top = max(x0, 0), max(y0, 0)
    return left, top, min(x0 + size, shape[1]) - left, min(y0 + size, shape[0]) - top


def _from_report(args) -> tuple:
    """The report, the filter and the listed item that ``--report`` speaks of."""
    path = Path(args.report)
    try:
        report = json.loads(path.read_text())
        filters = report["filters"]
    except (OSError, ValueError, KeyError) as error:
        raise _Refused("inputs", f"{path} is not a {COMMAND} report: {error}") from error
    item, name = None, args.filter
    if args.item:
        listed = path.parent / Path(report.get("outliers", {}).get("file", "")).name
        try:
            items = json.loads(listed.read_text())["items"]
        except (OSError, ValueError, KeyError) as error:
            raise _Refused("inputs", f"no list of outliers beside {path}: {error}") from error
        item = next((entry for entry in items if entry["id"] == args.item), None)
        if item is None:
            raise _Refused("inputs", f"{listed} lists no item {args.item}")
        name = item["filter"]
    if name is None and len(filters) == 1:
        name = next(iter(filters))
    if name not in filters:
        raise _Refused("settings", f"--filter must name one of {', '.join(filters)}")
    master = Path(filters[name]["master"])
    if not master.exists():
        master = path.parent / master.name
    return report, name, item, master


def _compare(master: _Image, box: tuple, frame_list: list, root: Path) -> tuple[np.ndarray, dict]:
    """The region of the master and the same sky from every frame, on one grid and one stretch."""
    x0, y0, width, height = box
    panels = [master.data[y0:y0 + height, x0:x0 + width]]
    said = [{"panel": "master"}]
    shift = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
    middle = np.nanmedian(panels[0]) if np.isfinite(panels[0]).any() else 0.0
    panels[0] = panels[0] - middle
    arcsec = None
    if master.wcs is not None:  # the frames are resampled to the master's pixels: theirs is its scale
        arcsec = float(np.mean(np.abs(master.wcs.proj_plane_pixel_scales()[0].to_value("arcsec"))))
    for entry in frame_list:
        if "transform" not in entry:
            raise _Refused("inputs", f"the report holds no frame transforms; it was written by an older {COMMAND}")
        where = Path(entry["file"])  # a relative path is as the run was given it: tried beside the report too
        where = next((p for p in (where, root / where, root.parent / where) if p.is_file()), None)
        if where is None:
            raise _Refused("inputs", f"the frame {entry['file']} is not there; run from the folder the stack was run in")
        raw = _open(where)
        warped = register.warp(raw.data, register.Transform(np.array(entry["transform"]) @ shift, 0, 0.0), (height, width))
        image = _Image(warped, raw.header, None, raw.units, raw.times,
                       "raw frame (not calibrated), registered to the master's grid by resampling", level=raw.level)
        found = _statistics(image, (0, 0, width, height), "frame_region", arcsec)
        del found["stars"]["sources"]
        said.append({"panel": entry["file"], "flux_scale": entry.get("flux_scale"), "frame_region": found})
        own = np.nanmedian(warped) if np.isfinite(warped).any() else 0.0
        panels.append((warped - own) * np.float32(entry.get("flux_scale") or 1.0))
    stretch = _stretch(np.stack(panels))  # from all of them: by the master's noise alone the frames would clip
    factor = max(1, int(np.ceil(_PANEL_PX / max(width, height))))
    columns = int(np.ceil(np.sqrt(len(panels))))
    tall, wide = height * factor, width * factor
    sheet = np.full((int(np.ceil(len(panels) / columns)) * (tall + _GAP) - _GAP, columns * (wide + _GAP) - _GAP),
                    255, np.uint8)
    for i, panel in enumerate(panels):
        row, column = divmod(i, columns)
        sheet[row * (tall + _GAP):row * (tall + _GAP) + tall,
              column * (wide + _GAP):column * (wide + _GAP) + wide] = _grey(panel, stretch, factor)
    layout = {"columns": columns, "panel_px": wide, "panel_height_px": tall, "gap_px": _GAP, "enlarged": factor,
              "order": "left to right, then top to bottom, as listed in panels", "panels": said,
              "stretch": {**stretch, "units": "ADU/65535",
                          "of": "each panel minus its own median, frames times their flux scale"}}
    return sheet, layout


def extract(args) -> dict:
    """Write the picture, the statistics and what else was asked for; the result."""
    report = name = item = None
    if args.report:
        report, name, item, path = _from_report(args)
    else:
        path = Path(args.image)
        for option in ("item", "compare", "filter"):
            if getattr(args, option):
                raise _Refused("settings", f"--{option} needs --report, the report of a {COMMAND} run")
    if not SIZE_MIN <= args.size <= SIZE_MAX:
        raise _Refused("settings", f"--size must be {SIZE_MIN} to {SIZE_MAX} pixels, not {args.size}")
    if sum(value is not None for value in (args.pixel, args.radec, args.item)) != 1:
        raise _Refused("settings", "give one of --pixel, --radec and --item")
    image = _open(path)
    if item is not None:
        x, y = item["x"], item["y"]
    elif args.pixel is not None:
        x, y = args.pixel
    else:
        if image.wcs is None:
            raise _Refused("inputs", f"{path} has no sky coordinates; give --pixel")
        x, y = (float(v) for v in image.wcs.world_to_pixel_values(*args.radec))
    box = _box(x, y, args.size, image.data.shape)
    x0, y0, width, height = box
    out = Path(args.out)
    stem = f"{path.stem.replace(' ', '_')}_x{x0}_y{y0}_{width}x{height}"
    files = {"picture": out / f"{stem}.png", "file": out / f"{stem}.json"}
    if args.compare:
        files["comparison"] = out / f"{stem}_compare.png"
    if args.cutout:
        files["cutout"] = out / f"{stem}_cutout.fits"
    for target in files.values():
        if target.exists():
            raise _Refused("inputs", f"{target} exists; nothing is overwritten")

    cut = image.data[y0:y0 + height, x0:x0 + width]
    stretch = _stretch(cut)
    factor = max(1, int(np.ceil(_PICTURE_PX / max(width, height))))
    result = {"status": "ok", "image": str(path), "bounds": {"x0": x0, "y0": y0, "width": width, "height": height},
              "position": {"x": round(float(x), 2), "y": round(float(y), 2)},
              "picture": {"file": str(files["picture"]), "enlarged": factor,
                          "rows": "the first row of the picture is image row y0 (array order; north may not be up)"},
              "stretch": {**stretch, "black": stretch["black"] * image.times, "white": stretch["white"] * image.times,
                          "units": image.units},
              "angle_convention": _ANGLE, "notes": _NOTES,
              "region": {"scope": _SCOPES["region"], **_statistics(image, box, "region")},
              "whole_image": {"scope": _SCOPES["whole_image"],
                              **_statistics(image, (0, 0, image.data.shape[1], image.data.shape[0]), "whole_image")},
              "file": str(files["file"])}
    if item is not None:
        result["item"] = item
    sheet = None  # everything that can fail is done before the first file is written
    if args.compare:
        sheet, layout = _compare(image, box, report["filters"][name]["frames"], Path(args.report).parent)
        result["comparison"] = {"file": str(files["comparison"]), **layout}
    out.mkdir(parents=True, exist_ok=True)
    _png(files["picture"], _grey(cut, stretch, factor))
    if sheet is not None:
        _png(files["comparison"], sheet)
    if args.cutout:
        header = image.header.copy()
        if image.wcs is not None:
            header.update(image.wcs.slice((slice(y0, y0 + height), slice(x0, x0 + width))).to_header(relax=True))
        with fits.open(path) as hdul:
            fits.writeto(files["cutout"], hdul[0].data[y0:y0 + height, x0:x0 + width], header)
        result["cutout"] = str(files["cutout"])
    files["file"].write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for scope in ("region", "whole_image"):  # the printed result stays short; the file has every source
        found = result[scope]["stars"]
        result[scope]["stars"] = {**found, "sources_printed": min(len(found["sources"]), _LISTED),
                                  "sources": found["sources"][:_LISTED]}
    return result


def _description() -> dict:
    return {"command": f"{REGION}",
            "purpose": "a piece of a frame or master as a PNG picture with statistics of the region and of the image",
            "inputs": {"--image": "a FITS frame or master", "--report": f"or a {COMMAND} report: the filter's master",
                       "--filter": "with --report, which filter",
                       "--pixel": "X Y, image pixels from 0", "--radec": "RA DEC in degrees (needs sky coordinates)",
                       "--item": "with --report, the id of a listed outlier",
                       "--size": f"side of the square, {SIZE_MIN} to {SIZE_MAX} px (default {SIZE}); cut at edges",
                       "--compare": "with --report: the same sky from every frame beside the master",
                       "--cutout": "also write the pixels as FITS", "--out": "folder; nothing is overwritten"},
            "outputs": ["{stem}.png", "{stem}.json", "{stem}_compare.png (--compare)", "{stem}_cutout.fits (--cutout)"],
            "statistics": {"region": _SCOPES["region"], "whole_image": _SCOPES["whole_image"],
                           "fields": ["units", "state", "pixels", "min", "max", "mean", "std", "median",
                                      "robust_sigma", "noise_from_variance", "percentiles", "background", "stars"],
                           "note": "of the unstretched pixels; the picture's stretch changes none of them",
                           **_NOTES, "angle": _ANGLE},
            "exit_statuses": {str(status): meaning for status, meaning in _EXITS.values()}}


class _Describe(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps(_description(), indent=2))
        parser.exit()


def _summary(result: dict) -> str:
    lines = [f"picture: {result['picture']['file']}", f"statistics: {result['file']}"]
    for scope in ("region", "whole_image"):
        found = result[scope]
        if found["median"] is None:
            lines.append(f"{scope}: no data")
            continue
        psf = found["stars"]["psf"]
        width = f"FWHM {psf['fwhm_px']:.2f} px of {psf['n_stars']} stars" if psf["fwhm_px"] else psf["reason"]
        lines.append(f"{scope}: median {found['median']:.6g} {found['units']}, scatter {found['robust_sigma']:.3g}, "
                     f"{width}{' (uncertain)' if psf['caution'] else ''}")
    lines += [f"{key}: {result[key]['file']}" for key in ("comparison",) if key in result]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f"{REGION}", description=__doc__.split(": ", 1)[1].split("\n")[0])
    parser.add_argument("--describe", action=_Describe, nargs=0, help="print the interface as JSON and stop")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="a FITS frame or master")
    source.add_argument("--report", help=f"the report of a {COMMAND} run")
    parser.add_argument("--filter", help="with --report: which filter's master")
    parser.add_argument("--pixel", nargs=2, type=float, metavar=("X", "Y"), help="the middle, in image pixels from 0")
    parser.add_argument("--radec", nargs=2, type=float, metavar=("RA", "DEC"), help="the middle, in degrees")
    parser.add_argument("--item", help="the middle: a listed outlier of the report")
    parser.add_argument("--size", type=int, default=SIZE, help=f"side of the square in pixels, {SIZE_MIN} to {SIZE_MAX} (default {SIZE})")
    parser.add_argument("--compare", action="store_true", help="the same sky from every frame beside the master")
    parser.add_argument("--cutout", action="store_true", help="also write the pixels as FITS with their coordinates")
    parser.add_argument("--out", required=True, help="folder for the outputs")
    parser.add_argument("--json", action="store_true", help="print the result as one JSON object")
    parser.add_argument("--project", help="the project folder whose history this goes in (default: the nearest "
                                          "history in the output folder or above it, else a new one there)")
    parser.add_argument("--note", action="append", metavar="TEXT", help="why this was done so, kept in the history")
    args = parser.parse_args(argv)
    args.record = {}
    with history.recorded(history.locate(args.out, args.project), REGION,
                          sys.argv[1:] if argv is None else argv, args.note) as record:
        args.record = record
        record["settings"] = {k: v for k, v in vars(args).items() if k not in ("record", "describe")}
        record["exit"] = _run(args)
    return record["exit"]


def _run(args) -> int:
    try:
        with stopping.tidily():
            result = extract(args)
    except _Refused as error:
        return _fail(args, error.code, str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json answers with its one object whatever goes wrong
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    args.record.update(inputs={"image": result.get("image")}, outputs=[found["file"] if isinstance(found, dict) else found
                       for key, found in result.items() if key in ("picture", "comparison", "cutout", "file")])
    print(json.dumps(result, allow_nan=False) if args.json else _summary(result))
    return 0


def _fail(args, code: str, message: str) -> int:
    args.record["error"] = {"code": code, "message": message}
    print(f"{REGION}: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _EXITS[code][0]


if __name__ == "__main__":
    sys.exit(main())
