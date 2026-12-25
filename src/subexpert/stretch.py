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

"""``subexpert-stretch``: a nonlinear (stretched) copy of linear masters, with settings worked out from the image. The
linear files are not changed."""

import argparse
import contextlib
import json
import math
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from astropy.io import fits

from . import __version__, frames, history, stars, stopping, xisf
from .names import COMMAND, STRETCH
from .publishing import publish_all

CURVES = ("mtf", "asinh")
_DEFAULTS = {"curve": "mtf", "target": 0.25, "shadows": 2.8, "link": False}
_HELP = {"curve": "mtf: shows faint signal most; asinh: keeps bright cores and star shapes better",
         "target": "the grey of the sky in the result, between 0 and 1",
         "shadows": "how many noise levels black lies below the darkest sky",
         "link": "one curve for all the files given, keeping their relative brightness"}
_CELL = 64          # px: the sky is read from the medians of cells this size
_LAG = 8            # px apart: the noise is read from differences of pixels this far apart
_STRIP = 256        # rows worked at a time
_BRIGHT = 0.9
_WIDTH_FROM = (4200, 6300)  # rows and columns star widths are read from
_MARKS = {"black_clipped": 0.005, "saturated": 0.0001, "sky_on_target": 0.005}
_EXITS = {"ok": (0, "done; a failed check is a warning, and the files are written"), "internal": (1, "anything unforeseen"),
          "usage": (2, "the command line cannot be read"),
          "inputs": (3, "an image cannot be used, or an output exists"),
          "settings": (5, "an option's value or combination cannot be used"), "io": (7, "a file cannot be read or written")}


class _Refused(ValueError):
    def __init__(self, message: str, code: str = "inputs"):
        super().__init__(message)
        self.code = code


def _mtf(x, m):
    return (m - 1) * x / ((2 * m - 1) * x - m)


def apply(solved: dict, x: np.ndarray) -> np.ndarray:
    """The curve ``solved`` describes, on values from 0 (black) to 1 (white)."""
    if solved["curve"] == "mtf":
        return _mtf(x, x.dtype.type(solved["midtones"]))
    if solved["curve"] == "asinh":
        a = solved["softening"]
        return np.arcsinh(x / x.dtype.type(a)) / x.dtype.type(math.asinh(1 / a))
    return x


def solve(curve: str, x0: float, target: float) -> dict:
    """The curve of one kind that takes ``x0`` to ``target``; a straight line where ``x0`` is there already."""
    if not 0 < x0 < target:  # a sky at black cannot be lifted by either curve
        return {"curve": "linear"}
    if curve == "mtf":
        return {"curve": "mtf", "midtones": _mtf(x0, target)}
    low, high = -12.0, 6.0  # log10 of the softening; the output of x0 falls as it grows
    for _ in range(80):
        middle = (low + high) / 2
        a = 10 ** middle
        if math.asinh(x0 / a) / math.asinh(1 / a) > target:
            low = middle
        else:
            high = middle
    return {"curve": "asinh", "softening": 10 ** ((low + high) / 2)}


def _checked(values: dict) -> dict:
    unknown = sorted(set(values) - set(_DEFAULTS))
    if unknown:
        raise _Refused(f"unknown setting {', '.join(unknown)}; the settings are {', '.join(_DEFAULTS)}", "settings")
    out = {**_DEFAULTS, **values}
    number = {k: isinstance(out[k], (int, float)) and not isinstance(out[k], bool) and math.isfinite(out[k])
              for k in ("target", "shadows")}
    if out["curve"] not in CURVES:
        raise _Refused(f"curve must be one of {', '.join(CURVES)}, not {out['curve']!r}", "settings")
    if not number["target"] or not 0 < out["target"] < 1:
        raise _Refused(f"target must be between 0 and 1, not {out['target']!r}", "settings")
    if not number["shadows"] or out["shadows"] < 0:
        raise _Refused(f"shadows must be a number zero or more, not {out['shadows']!r}", "settings")
    if not isinstance(out["link"], bool):
        raise _Refused(f"link must be true or false, not {out['link']!r}", "settings")
    return out


def _strips(data):
    for top in range(0, data.shape[0], _STRIP):
        yield top, np.array(data[top:top + _STRIP], np.float32)


@contextlib.contextmanager
def _image(path: Path):
    """``(header, pixels)`` of a FITS or XISF image."""
    if frames.is_xisf(path):
        data, header = xisf.read(path)
        if data.dtype.kind == "f":
            data[data == 0] = np.nan  # XISF has no mark for a pixel without data: 0 is the custom
        yield header, data
    else:
        with fits.open(path, memmap=True) as hdul:
            yield hdul[0].header, hdul[0].data


def _measure(path: Path) -> dict:
    """The sky, darkest sky, noise and brightest value of one image, and where frames cover it."""
    with _image(path) as (header, data):
        if "STRETCH" in header:
            raise _Refused(f"{path} is already stretched")
        if data is None or data.ndim != 2 or data.dtype.kind != "f":
            raise _Refused(f"{path} is not a linear image of floating point pixels")
        ny, nx = data.shape
        covered = None
        beside = path.with_name(path.stem + "_coverage.fits")
        if beside.exists():
            coverage = fits.getdata(beside)
            if coverage.shape == data.shape:
                covered = coverage >= 0.5 * np.nanmax(coverage)
        cells, differences, white = [], [], -math.inf
        for top, strip in _strips(data):
            finite = np.isfinite(strip)
            if finite.any():
                white = max(white, float(strip[finite].max()))
            if covered is not None:
                strip[~covered[top:top + _STRIP]] = np.nan
            for y in range(0, strip.shape[0], _CELL):
                for x in range(0, nx, _CELL):
                    cell = strip[y:y + _CELL, x:x + _CELL]
                    found = cell[np.isfinite(cell)]
                    if found.size * 4 >= cell.size:
                        cells.append(float(np.median(found)))
            for pairs in (strip[::4, _LAG:] - strip[::4, :-_LAG], strip[_LAG:, ::4] - strip[:-_LAG, ::4]):
                differences.append(pairs[np.isfinite(pairs)])
        header = header.copy()
    if not cells:
        raise _Refused(f"{path} has no pixel to measure")
    spread = np.concatenate(differences)
    noise = float(1.4826 * np.median(np.abs(spread - np.median(spread))) / math.sqrt(2)) if spread.size else 0.0
    if not noise > 0:
        raise _Refused(f"{path} has no noise to set black by")
    return {"header": header, "covered": covered, "low": float(np.percentile(cells, 2)),
            "sky": float(np.percentile(cells, 25)), "noise": noise, "max": white, "shape": (ny, nx)}


def _levels(found: list, paths: list, chosen: dict) -> tuple[list, list]:
    """The black and white of each image, in its own units, and where its sky falls between them."""
    if not chosen["link"]:
        levels = [(m["low"] - chosen["shadows"] * m["noise"], m["max"]) for m in found]
    else:
        exposure = []
        for m, path in zip(found, paths):
            if not float(m["header"].get("EXPOSURE", 0)) > 0:
                raise _Refused(f"{path} has no EXPOSURE, which linking needs")
            exposure.append(float(m["header"]["EXPOSURE"]))
        black = -chosen["shadows"] * max(m["noise"] / e for m, e in zip(found, exposure))
        white = max((m["max"] - m["low"]) / e for m, e in zip(found, exposure))
        levels = [(m["low"] + black * e, m["low"] + white * e) for m, e in zip(found, exposure)]
    for (black, white), path in zip(levels, paths):
        if not white > black:
            raise _Refused(f"{path} has nothing brighter than its black")
    skies = [(m["sky"] - black) / (white - black) for m, (black, white) in zip(found, levels)]
    if chosen["link"]:
        skies = [float(np.median(skies))] * len(skies)
    return levels, skies


def _chunk(out, kind: bytes, data: bytes) -> None:
    out.write(struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data)))


def _write(path: Path, m: dict, black: float, white: float, solved: dict, fits_out: Path, png_out: Path, keys) -> dict:
    """Write the stretched FITS and 16-bit PNG a strip at a time; the numbers the checks rest on."""
    ny, nx = m["shape"]
    header = m["header"]
    for key in ("BUNIT", "BSCALE", "BZERO", "BLANK", "DATAMIN", "DATAMAX"):
        header.remove(key, ignore_missing=True)
    header["BITPIX"] = -32
    for key, value, comment in keys:
        header[key] = (value, comment)
    head = fits.PrimaryHDU(header=header).header  # the cards in the order FITS wants
    head["BITPIX"], head["NAXIS"] = -32, 2
    head.set("NAXIS1", nx, after="NAXIS")
    head.set("NAXIS2", ny, after="NAXIS1")
    clipped = saturated = bright = covered_count = finite_count = missing = outside = 0
    sample = []
    packer = zlib.compressobj(6)
    stream = fits.StreamingHDU(fits_out, head)
    try:
        with _image(path) as (_, data), png_out.open("wb") as png:
            png.write(b"\x89PNG\r\n\x1a\n")
            _chunk(png, b"IHDR", struct.pack(">IIBBBBB", nx, ny, 16, 0, 0, 0, 0))
            for top, strip in _strips(data):
                finite = np.isfinite(strip)
                x = np.clip((strip.astype(float) - black) / (white - black), 0, 1)  # in double, so no order is lost
                result = apply(solved, np.where(finite, x, 0.0))
                outside += int(np.count_nonzero(~((result >= 0) & (result <= 1 + 1e-9))))  # NaN too
                result = np.clip(result, 0, 1).astype(np.float32)
                covered = finite if m["covered"] is None else finite & m["covered"][top:top + _STRIP]
                clipped += int(np.count_nonzero(covered & (strip <= black)))
                saturated += int(np.count_nonzero(finite & (result >= 1) & (strip < m["max"])))
                bright += int(np.count_nonzero(result > _BRIGHT))
                covered_count += int(covered.sum())
                finite_count += int(finite.sum())
                missing += int(strip.size - finite.sum())
                sample.append(strip[::4, ::4][covered[::4, ::4]])
                stream.write(result.astype(">f4"))
                rows = np.zeros((strip.shape[0], 1 + 2 * nx), np.uint8)  # each row starts with its filter: none
                rows[:, 1:] = np.rint(result * 65535).astype(">u2").view(np.uint8)
                if packed := packer.compress(rows.tobytes()):
                    _chunk(png, b"IDAT", packed)
            _chunk(png, b"IDAT", packer.flush())
            _chunk(png, b"IEND", b"")
    finally:
        stream.close()
    values = np.concatenate(sample)
    faint, high = (float(v) - m["sky"] for v in np.percentile(values, [99.9, 99.99]))
    return {"black_clipped_fraction": clipped / covered_count, "saturated_fraction": saturated / finite_count,
            "bright_fraction": bright / finite_count, "bright_tail": round(high / faint, 2) if faint > 0 else None,
            "pixels_without_data": missing, "pixels_out_of_range": outside}


def _star_width(path: Path) -> float | None:
    """The median star width, from the middle of a large image: the whole of a drizzled one would not fit the memory."""
    with _image(path) as (_, pixels):
        ny, nx = pixels.shape
        top, left = max(ny - _WIDTH_FROM[0], 0) // 2, max(nx - _WIDTH_FROM[1], 0) // 2
        data = np.array(pixels[top:top + _WIDTH_FROM[0], left:left + _WIDTH_FROM[1]], np.float32)
    found = stars.detect(np.nan_to_num(data, nan=float(np.nanmedian(data[::4, ::4]))))
    return round(float(np.median(found.fwhm)), 3) if len(found.fwhm) else None


def run(*, images, out, chosen: dict) -> dict:
    """Write a stretched copy of each of ``images`` into ``out``; returns the report of each."""
    paths, out = [Path(p) for p in images], Path(out)
    stems = [p.stem for p in paths]
    if len(set(stems)) != len(stems):
        raise _Refused("two images have the same file name")
    targets = [[out / f"{stem}_stretched{kind}" for kind in (".fits", ".png", ".json")] for stem in stems]
    taken = [t for group in targets for t in group if t.exists()]
    if taken:
        raise _Refused(f"{taken[0]} exists; nothing is overwritten")
    found = [_measure(p) for p in paths]
    levels, skies = _levels(found, paths, chosen)
    curves = [solve(chosen["curve"], x0, chosen["target"]) for x0 in skies]
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    with tempfile.TemporaryDirectory(dir=out, prefix=".stretch-") as temporary:
        temporary = Path(temporary)
        for path, m, (black, white), x0, solved, final in zip(paths, found, levels, skies, curves, targets):
            partial = [temporary / t.name for t in final]
            parameter = solved.get("midtones", solved.get("softening", 1.0))
            keys = [("STRETCH", solved["curve"], "nonlinear: not for measurement"), ("STBLACK", black, "input at 0"),
                    ("STWHITE", white, "input at 1"), ("STPARAM", parameter, "midtones or softening"),
                    ("STTARGET", chosen["target"], "grey of the sky"), ("STSHADOW", chosen["shadows"], "noise levels"),
                    ("STLINK", chosen["link"], "one curve for all files")]
            numbers = _write(path, m, black, white, solved, partial[0], partial[1], keys)
            linear = solved["curve"] == "linear"
            off = abs(float(apply(solved, np.array([x0]))[0]) - chosen["target"])
            checks = {"black_clipped": numbers["black_clipped_fraction"] <= _MARKS["black_clipped"],
                      "saturated": numbers["saturated_fraction"] <= _MARKS["saturated"],
                      "sky_on_target": None if linear else off <= _MARKS["sky_on_target"],
                      "range": numbers["pixels_out_of_range"] == 0}
            report = {"image": str(path), "files": [str(t) for t in final], "solved": solved, "black": black,
                      "white": white, "sky": m["sky"], "low": m["low"], "noise": m["noise"], **numbers,
                      "star_width_px": {"before": _star_width(path), "after": _star_width(partial[0])},
                      "checks": {k: "not applied" if v is None else "pass" if v else "fail" for k, v in checks.items()}}
            partial[2].write_text(json.dumps({"command": STRETCH, "version": __version__, "settings": chosen,
                                              "images": [report]}, indent=2, allow_nan=False) + "\n")
            reports.append(report)
        publish_all((temporary / t.name, t) for group in targets for t in group)
    return {"settings": chosen, "images": reports}


def _description() -> dict:
    return {"command": STRETCH, "version": __version__,
            "purpose": "nonlinear copies of linear masters; the linear files are not changed",
            "inputs": {"--image": f"linear images written by {COMMAND} (FITS or XISF): master, autocrop, drizzle or matched",
                       "--out": "folder for the outputs", "--config": "JSON file of the settings; a flag wins"},
            "settings": {name: {"default": _DEFAULTS[name], "help": _HELP[name]} for name in _DEFAULTS},
            "outputs": ["{name}_stretched.fits (32-bit, 0 to 1)", "{name}_stretched.png (16-bit grey, first row is "
                        "image row 0)", "{name}_stretched.json (settings, values and checks)"],
            "checks": _MARKS, "exit_statuses": [{"code": c, "status": s, "meaning": m} for s, (c, m) in _EXITS.items()]}


class _Describe(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps(_description(), indent=2))
        parser.exit()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=STRETCH, description=__doc__.split(": ", 1)[1].split("\n")[0])
    parser.add_argument("--describe", action=_Describe, nargs=0, help="print the interface as JSON and stop")
    parser.add_argument("--image", required=True, nargs="+", help="one or more linear FITS or XISF images")
    parser.add_argument("--out", required=True, help="folder for the outputs; nothing is overwritten")
    parser.add_argument("--curve", choices=CURVES, help=f"{_HELP['curve']} (default {_DEFAULTS['curve']})")
    parser.add_argument("--target", type=float, help=f"{_HELP['target']} (default {_DEFAULTS['target']})")
    parser.add_argument("--shadows", type=float, help=f"{_HELP['shadows']} (default {_DEFAULTS['shadows']})")
    parser.add_argument("--link", action="store_true", default=None, help=f"{_HELP['link']} (default off)")
    parser.add_argument("--config", help="JSON file of the settings above; a flag wins over the file")
    parser.add_argument("--json", action="store_true", help="print the report as one JSON object")
    parser.add_argument("--project", help="the project folder whose history this goes in (default: the nearest "
                                          "history in the output folder or above it, else a new one there)")
    parser.add_argument("--note", action="append", metavar="TEXT", help="why this was done so, kept in the history")
    args = parser.parse_args(argv)
    args.record = {}
    with history.recorded(history.locate(args.out, args.project), STRETCH,
                          sys.argv[1:] if argv is None else argv, args.note) as record:
        args.record = record
        record["exit"] = _run(args)
    return record["exit"]


def _run(args) -> int:
    try:
        values = {}
        if args.config is not None:
            try:
                values = json.loads(Path(args.config).read_text())
            except (OSError, ValueError) as error:
                raise _Refused(f"cannot read the JSON config {args.config}: {error}", "settings") from error
            if not isinstance(values, dict):
                raise _Refused(f"{args.config}: the config must be a JSON object", "settings")
        flags = {name: getattr(args, name) for name in _DEFAULTS if getattr(args, name) is not None}
        chosen = _checked({**values, **flags})
        for name, value in chosen.items():
            print(f"  {name:<8} {value}  (default {_DEFAULTS[name]})", file=sys.stderr)
        args.record["settings"] = chosen
        with stopping.tidily():
            result = run(images=args.image, out=args.out, chosen=chosen)
    except _Refused as error:
        return _fail(args, error.code, str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json answers with its one object whatever goes wrong
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    warnings = [f"{Path(r['image']).name}: the check {name} failed" for r in result["images"]
                for name, verdict in r["checks"].items() if verdict == "fail"]
    for warning in warnings:
        print(f"{STRETCH}: warning: {warning}", file=sys.stderr)
    args.record.update(inputs={"images": [str(p) for p in args.image]}, warnings=warnings,
                       outputs=[f for r in result["images"] for f in r["files"]])
    if args.json:
        print(json.dumps({"status": "ok", **result}, allow_nan=False))
    else:
        for r in result["images"]:
            failed = [name for name, verdict in r["checks"].items() if verdict == "fail"]
            print(f"{Path(r['files'][1])}: {r['solved']['curve']}, checks {'failed: ' + ', '.join(failed) if failed else 'passed'}")
    return 0


def _fail(args, code: str, message: str) -> int:
    args.record["error"] = {"code": code, "message": message}
    print(f"{STRETCH}: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _EXITS[code][0]


if __name__ == "__main__":
    sys.exit(main())
