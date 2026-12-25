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

"""subexpert-masters: build master bias, darks and flats from raw calibration frames, to stack with later."""

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from astropy.io import fits

from . import __version__, calibrate, disk, frames, history, nights, pipeline, stopping, xisf
from .names import COMMAND, MASTERS
from .publishing import publish_all

_STATUS = {"inputs": 3, "header": 6, "io": 7, "internal": 1}  # as subexpert's
_TOLERANCE = pipeline.Settings().temperature_tolerance
_COPIED = ("GAIN", "OFFSET", "XBINNING", "YBINNING", "READOUTM", "EGAIN", "DATE-OBS", "DATE-LOC")


def _header(found: list, kind: str) -> fits.Header:
    """What a later run checks a master on, taken from the frames it was made of."""
    first, header = found[0].header, fits.Header()
    header["IMAGETYP"] = f"Master {kind.title()}"
    for key in _COPIED:
        if key in first:
            header[key] = first[key]
    if kind != "bias":
        header["EXPOSURE"] = float(first["EXPOSURE"])
    temperatures = [float(f.header["CCD-TEMP"]) for f in found if "CCD-TEMP" in f.header]
    if temperatures:
        header["CCD-TEMP"] = float(np.median(temperatures))
    if kind == "flat" and found[0].filter_name:
        header["FILTER"] = found[0].filter_name
    header["NCOMBINE"] = (len(found), "frames combined")
    header["SWCREATE"] = f"{COMMAND} {__version__}"
    if kind != "flat":
        header["BUNIT"] = "adu/65535"
    return header


def _alike(found: list, what: str, temperature: bool) -> None:
    """Refuse a set that was not taken with one camera setting, size and, where it matters, temperature."""
    for key in (*pipeline._CAMERA_KEYS, "NAXIS1", "NAXIS2"):
        values = {pipeline._value(f.header, key) for f in found}
        if len(values) > 1:
            raise pipeline.StackError(f"the {what} differ in {key}: {', '.join(sorted(map(str, values)))}")
    temperatures = [float(f.header["CCD-TEMP"]) for f in found if "CCD-TEMP" in f.header]
    if temperature and temperatures and max(temperatures) - min(temperatures) > _TOLERANCE:
        raise pipeline.StackError(f"the {what} are not all at one temperature: {min(temperatures):.1f} to "
                                  f"{max(temperatures):.1f} C")


def _sets(bias, darks, flats, nightly: bool) -> dict:
    """File name -> (kind, frames) of every master asked for."""
    out = {}
    if bias:
        found = frames.scan(bias, imagetyp="BIAS")
        if not found:
            raise pipeline.StackError("no bias frames")
        out["master_bias.fits"] = ("bias", found)
    if darks:
        found = frames.scan(darks, imagetyp="DARK")
        if not found:
            raise pipeline.StackError("no dark frames")
        pipeline._exposures(found)
        for exposure in sorted({float(f.header["EXPOSURE"]) for f in found}):
            out[f"master_dark_{exposure:g}s.fits"] = ("dark", [f for f in found
                                                              if float(f.header["EXPOSURE"]) == exposure])
    if flats:
        found = frames.scan(flats, imagetyp="FLAT")
        if not found:
            raise pipeline.StackError("no flat frames")
        pipeline._exposures(found)
        for frame in found:
            night = nights.night(frame.header) if nightly else None
            if nightly and night is None:
                raise pipeline.HeaderError(f"{frame.path}: no readable DATE-OBS to tell its night")
            parts = ["master_flat", pipeline._safe(frame.filter_name), night]
            out.setdefault("_".join(p for p in parts if p) + ".fits", ("flat", []))[1].append(frame)
    for name, (kind, members) in out.items():
        _alike(members, f"frames of {name}", temperature=kind != "flat")
    return out


def build(*, bias=None, darks=None, flats=None, out, nightly_flats: bool = False, xisf_copies: bool = False) -> dict:
    """Write the masters of the calibration frames in the folders given into ``out``; returns what was written."""
    out = Path(out)
    if not (bias or darks or flats):
        raise pipeline.StackError("nothing to build: give --bias, --darks or --flats")
    if flats and not bias:
        raise pipeline.StackError("flats need the bias: give --bias")
    sets = _sets(bias, darks, flats, nightly_flats)
    for target in (out / name for name in sets):
        for path in (target, *([target.with_suffix(".xisf")] if xisf_copies else [])):
            if path.exists():
                raise pipeline.StackError(f"{path} exists; nothing is overwritten")
    bias_frames = frames.scan(bias, imagetyp="BIAS") or frames.scan(bias, imagetyp="MASTER BIAS") if bias else []
    if flats and not bias_frames:
        raise pipeline.StackError("flats need the bias: no bias frames or master bias")
    pipeline._check_writable(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    # the raw frames of the largest set, at 2 bytes a pixel, and every master, at 4
    pixels = max(int(m[0].header["NAXIS1"]) * int(m[0].header["NAXIS2"]) for _, m in sets.values())
    needed = pixels * (2 * max(len(m) for _, m in sets.values()) + 4 * len(sets))
    with tempfile.TemporaryDirectory(dir=out, prefix=".masters-") as temporary, disk.told(out, needed):
        temporary = Path(temporary)
        offset = calibrate.master([f.path for f in bias_frames], scratch=temporary) if flats else None
        for name, (kind, members) in sets.items():
            paths = [f.path for f in members]
            data = (calibrate.master_flat(paths, offset, scratch=temporary) if kind == "flat"
                    else offset if kind == "bias" and offset is not None
                    else calibrate.master(paths, scratch=temporary))
            fits.writeto(temporary / name, data, _header(members, kind))
            print(f"{MASTERS}: {name} from {len(members)} frames", file=sys.stderr, flush=True)
            written.append({"file": str(out / name), "kind": kind, "frames": len(members),
                            **({"filter": members[0].filter_name} if kind == "flat" else {}),
                            **({"exposure_s": float(members[0].header["EXPOSURE"])} if kind == "dark" else {})})
            if xisf_copies:
                written[-1]["xisf"] = str(out / xisf.write_copy(temporary / name).name)
        publish_all((temporary / Path(path).name, Path(path)) for m in written for path in _files(m))
    return {"masters": written}


def _files(master: dict) -> list:
    return [master["file"], *([master["xisf"]] if "xisf" in master else [])]


class _Describe(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps({"command": MASTERS, "version": __version__,
                          "inputs": {a.option_strings[0]: a.help for a in parser._actions
                                     if a.dest not in ("help", "describe")},
                          "outputs": ["master_bias.fits", "master_dark_{exposure}s.fits",
                                      "master_flat_{filter}.fits", "master_flat_{filter}_{night}.fits",
                                      "with --xisf: each also as .xisf"],
                          "exit_statuses": {"ok": 0, "usage": 2, **_STATUS}}, indent=2))
        parser.exit()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=MASTERS, description=__doc__.split(": ", 1)[1])
    parser.add_argument("--describe", action=_Describe, nargs=0, help="print the interface as JSON and stop")
    parser.add_argument("--bias", help="folder of bias frames; needed for flats (there, a master bias will do)")
    parser.add_argument("--darks", help="folder of dark frames; one master for each exposure")
    parser.add_argument("--flats", nargs="+", help="folders or files of flat frames; one master for each filter")
    parser.add_argument("--nightly-flats", action="store_true", help="one flat for each filter and night")
    parser.add_argument("--out", required=True, help="folder for the masters")
    parser.add_argument("--xisf", action="store_true", help="also write each master as XISF, beside the FITS file")
    parser.add_argument("--json", action="store_true", help="print one JSON object on standard output")
    parser.add_argument("--project", help="the project folder whose history this goes in (default: the nearest "
                                          "history in the output folder or above it, else a new one there)")
    parser.add_argument("--note", action="append", metavar="TEXT", help="why this was done so, kept in the history")
    args = parser.parse_args(argv)
    args.record = {}
    with history.recorded(history.locate(args.out, args.project), MASTERS,
                          sys.argv[1:] if argv is None else argv, args.note) as record:
        args.record = record
        record["settings"] = {k: v for k, v in vars(args).items() if k not in ("record", "describe")}
        record["exit"] = _run(args)
    return record["exit"]


def _run(args) -> int:
    try:
        with stopping.tidily():
            result = build(bias=[args.bias] if args.bias else None, darks=[args.darks] if args.darks else None,
                           flats=args.flats, out=args.out, nightly_flats=args.nightly_flats, xisf_copies=args.xisf)
    except pipeline.HeaderError as error:
        return _fail(args, "header", str(error))
    except (pipeline.StackError, frames.PixelError) as error:
        return _fail(args, "inputs", str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json still answers with its one object
        traceback.print_exc()
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    args.record.update(inputs={kind: [str(f.path) for f in frames.scan(source, imagetyp=kind.upper())]
                               for kind, source in (("bias", [args.bias] if args.bias else []),
                                                    ("dark", [args.darks] if args.darks else []),
                                                    ("flat", args.flats or []))},
                       masters=result["masters"], outputs=[path for m in result["masters"] for path in _files(m)])
    if args.json:
        print(json.dumps({"status": "ok", **result}))
    return 0


def _fail(args, code: str, message: str) -> int:
    args.record["error"] = {"code": code, "message": message}
    print(f"{MASTERS}: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _STATUS[code]
