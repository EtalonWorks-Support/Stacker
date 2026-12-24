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

"""``psf-stack``: calibrate and stack one target's raw frames into one linear master per filter."""

import argparse
import contextlib
import json
import sys
import traceback

from . import astrometry, combine, pipeline, settings


_NUMBERS = {
    "reject_sigma": "rejection threshold in standard deviations",
    "signal_term": "noise-model: tolerated change of bright signal, as a fraction of it",
    "protect_peak_sigma": "noise-model: stars this many sky sigma high are never clipped",
    "protect_radius_fwhm": "noise-model: radius protected around such a star, in FWHM",
    "hot_sigma": "master dark pixels this far above the median are replaced",
    "temperature_tolerance": "degrees C a light or the bias may differ from the darks",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="psf-stack", description=__doc__.split(": ", 1)[1])
    parser.add_argument("--lights", nargs="+", required=True, help="folders or files of light frames")
    parser.add_argument("--object", required=True, help="the OBJECT header of the lights to stack")
    parser.add_argument("--flats", nargs="+", required=True, help="folders or files of flat frames")
    parser.add_argument("--darks", required=True, help="folder of dark frames")
    parser.add_argument("--bias", required=True, help="folder of bias frames")
    parser.add_argument("--catalogue", required=True, help="star table of the field: 2MASS (ra, dec, j_m), or UCAC4 or Gaia DR3 columns")
    parser.add_argument("--out", required=True, help="folder for the masters and the report")
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object on standard output; progress goes to standard error")
    parser.add_argument("--dry-run", action="store_true",
                        help="make the checks a run makes and say what it would do; write nothing")
    tuning = parser.add_argument_group("tuning", "each also a key of the --config file; a flag wins over the file")
    tuning.add_argument("--config", help="JSON file of tuning inputs")
    tuning.add_argument("--rejection", choices=combine.METHODS, help="rejection method (default noise-model)")
    tuning.add_argument("--mask-trails", action="store_true", default=None,
                        help="leave the satellite trails found in each frame out of the combine (default off)")
    tuning.add_argument("--reference-filter",
                        help="filter whose sharpest frame everything registers to (default: the one with most stars)")
    for name, help_text in _NUMBERS.items():
        tuning.add_argument("--" + name.replace("_", "-"), type=float,
                            help=f"{help_text} (default {getattr(settings.Settings(), name):g})")
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            chosen = settings.load(args.config, {name: getattr(args, name) for name in settings.NAMES})
            print(settings.describe(chosen), flush=True)
            inputs = dict(lights=args.lights, obj=args.object, flats=args.flats, darks=[args.darks], bias=[args.bias],
                          catalogue=args.catalogue, out=args.out, settings=chosen)
            result = pipeline.plan(**inputs) if args.dry_run else pipeline.run(**inputs)
    except (pipeline.StackError, astrometry.AstrometryError, settings.SettingsError, OSError) as error:
        return _fail(args, _code(error), str(error))
    except KeyError as error:
        return _fail(args, "header", f"missing FITS header or catalogue column {error}")
    except Exception as error:  # noqa: BLE001 - whatever goes wrong, --json still answers with its one object
        traceback.print_exc()
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    if args.dry_run:
        print(json.dumps({"status": "ok", "dry_run": True, **result}) if args.json else _describe_plan(result))
    elif args.json:
        print(json.dumps(_summary(result, args.out)))
    return 0


def _code(error) -> str:
    for kind, code in ((pipeline.StackError, "inputs"), (astrometry.AstrometryError, "astrometry"),
                       (settings.SettingsError, "settings")):
        if isinstance(error, kind):
            return code
    return "io"


def _fail(args, code: str, message: str) -> int:
    print(f"psf-stack: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}, allow_nan=False))
    return 2


def _summary(report: dict, out) -> dict:
    """The report cut to what is needed to judge a run."""
    filters = {}
    for name, found in report["filters"].items():
        rejected = [frame["rejected_fraction"] for frame in found["frames"]]
        filters[name] = {"master": found["master"], "frames_used": len(rejected),
                         "rejected_fraction": sum(rejected) / len(rejected), "median_noise": found["median_noise"],
                         "trails": len(found["trail_check"]),
                         "trails_passing": sum(check["passes"] is True for check in found["trail_check"])}
    return {"status": "ok", "report": str(pipeline.report_path(out, report["object"])), "filters": filters,
            "astrometry": report["astrometry"], "excluded": report["excluded"]}


def _describe_plan(plan: dict) -> str:
    lines = [f"{name}: {f['lights']} lights of {f['exposure_s']:g} s, {f['flats']} flats, {f['darks']} darks"
             for name, f in plan["filters"].items()]
    lines.append(f"{plan['bias']} bias frames")
    lines += [f"left out: {e['file']}: {e['reason']}" for e in plan["excluded"]]
    lines.append(f"{len(plan['outputs'])} files would be written; about "
                 f"{plan['temporary_disk_bytes'] / 1e9:.1f} GB of temporary disk")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
