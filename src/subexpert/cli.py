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

"""``subexpert``: calibrate and stack one target's raw frames into one linear master per filter."""

import argparse
import contextlib
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from . import __version__, astrometry, combine, frames, history, localnorm, pipeline, settings, stopping
from .names import COMMAND, FETCH, HISTORY


_NUMBERS = {
    "reject_sigma": "rejection threshold in standard deviations",
    "signal_term": "noise-model: tolerated change of bright signal, as a fraction of it",
    "protect_peak_sigma": "noise-model: stars this many sky sigma high are never clipped",
    "protect_radius_fwhm": "noise-model: radius protected around such a star, in FWHM",
    "hot_sigma": "master dark pixels this far above the median are replaced",
    "temperature_tolerance": "degrees C a light or the bias may differ from the darks",
    "drizzle_pixfrac": "drizzle drop size, 0 to 1 (0: the smallest that covers the finer grid evenly)",
    "sharpness": "0 to 1: how much narrower stars raise a frame's weight (0: noise alone)",
    "min_weight": "leave out a frame whose weight is under this part of the best frame's in its filter",
    "max_fwhm": "leave out a frame whose stars are wider than this times its filter's median (0: no limit)",
    "max_eccentricity": "leave out a frame whose stars are longer than this eccentricity (0: no limit)",
    "flag_sigma": "how many sigma above the noise a difference between frames must stand to be listed",
    "min_trail_length": "arcsec from which a trail is a satellite's; a shorter one is listed as an item (0: every trail found is)",
}
_OTHERS = {
    "rejection": "rejection method",
    "local_normalization": "bring each frame's sky to the cleanest night's by a smooth surface fitted to the difference",
    "scale_darks": "where no dark has a light's exposure or temperature, scale another dark's current by the factor "
                   "measured on the sensor's hot pixels (needs the bias)",
    "mask_trails": "leave the satellite trails found in each frame out of the combine",
    "nightly_flats": "divide each light by its own night's flat (the combined flat for a night without its own), "
                     "not by one flat per filter from every night",
    "flats_for": "the flats a night's lights take, as NIGHT=SET[+SET] or FILTER:NIGHT=SET[+SET], with the sets a "
                 "dry run lists (give the flag again for more)",
    "drizzle": "also write a drizzled master: off, auto (as the report advises) or a scale from 1 to 3",
    "autocrop": "also write each master cut to the rectangle that half the frames of every filter cover",
    "filter_sharpness": "one filter's own sharpness factor, as NAME=factor (give the flag again for more)",
    "match_star_sizes": "choose each filter's sharpness factor to bring the masters' star sizes together",
    "flag_outliers": "list what differs from the other frames and is not clearly a satellite, sensor fault or cosmic ray",
    "keep_flagged": "leave every listed item in the stack (by default those away from stars are removed)",
    "keep_outliers": "keep a listed item in the stack (its id; give the flag again for more)",
    "remove_outliers": "leave a listed item out of the stack (its id; give the flag again for more)",
    "reference_filter": "filter whose sharpest frame everything registers to (default: the one with most stars)",
}
_FLAGS = {"flats_for": "--flats-for", "filter_sharpness": "--filter-sharpness", "flag_outliers": "--no-flag-outliers", "keep_outliers": "--keep-outlier", "remove_outliers": "--remove-outlier"}
# one exit status for each kind of failure, so a caller can act without reading the message
_EXITS = {
    "ok": (0, "done, or a dry run that found nothing in the way"),
    "internal": (1, "anything unforeseen, such as running out of memory or a frame cut short; a traceback is on "
                    "standard error"),
    "usage": (2, "the command line cannot be read; usage is printed, never JSON"),
    "inputs": (3, "the frames cannot be stacked: missing or mismatched calibration frames, too few usable lights, "
                  "or an output that exists already"),
    "astrometry": (4, "the star table cannot be used, or no plate solution is firmly supported"),
    "settings": (5, "a tuning input or the --config file cannot be used"),
    "header": (6, "a FITS header that is needed is missing"),
    "io": (7, "a file or folder cannot be read or written, or is not a FITS or XISF file"),
}


def _description(parser) -> dict:
    """What a caller needs to drive the tool, as data."""
    described = []
    for name in settings.NAMES:
        default = getattr(settings.Settings(), name)
        entry = {"name": name, "flag": _FLAGS.get(name, "--" + name.replace("_", "-")), "default": default,
                 "help": {**_NUMBERS, **_OTHERS}[name]}
        if name in _NUMBERS:
            entry["type"] = "number"
            entry["minimum" if name in settings.MAY_BE_ZERO else "exclusive_minimum"] = 0
            if name in settings.AT_MOST:
                entry["maximum"] = settings.AT_MOST[name]
        else:
            entry["type"] = ("boolean" if isinstance(default, bool) else
                             "array" if isinstance(default, tuple) else "string")
        if name == "rejection":
            entry["choices"] = list(combine.METHODS)
        if name == "local_normalization":
            entry["choices"] = list(localnorm.METHODS)
        described.append(entry)
    return {"version": __version__,
            "inputs": [{"flag": a.option_strings[0], "help": a.help} for a in parser._actions if a.required or a.dest == "bias"],
            "options": [{"flag": a.option_strings[0], "help": a.help} for a in parser._actions
                        if not a.required and a.dest not in ("bias",) and a.dest not in settings.NAMES + ("help",)],
            "settings": described,
            "outputs": [{"file": f"{{object}}_{{filter}}{suffix}.fits", "holds": holds, "unit": unit}
                        for suffix, holds, unit in pipeline.OUTPUTS]
                       + [{"file": "{object}_{filter}_autocrop.fits", "unit": pipeline.OUTPUTS[0][2],
                           "holds": "with --autocrop: the master cut to the covered rectangle, the same for every filter"},
                          {"file": "{object}_{filter}_drizzle.fits", "unit": pipeline.OUTPUTS[0][2],
                           "holds": "with --drizzle: the master on a finer grid (auto: only where advised)"},
                          {"file": "{object}_{filter}.xisf", "unit": pipeline.OUTPUTS[0][2],
                           "holds": "with --xisf: a copy of the master, and of _autocrop and _drizzle where written, "
                                    "with 0 where no frame covers"},
                          {"file": "{object}_{filter}_drizzle_weight.fits", "unit": None,
                           "holds": "with --drizzle: the weight of each of its pixels (auto: only where advised)"},
                          {"file": "{object}_outliers.json", "unit": None,
                           "holds": "unless --no-flag-outliers: every listed item, strongest first, with its id, place, "
                                    "shape, brightness, line-up across frames, whether it was removed (by default: away from stars) "
                                    "and whether it is in the stack; counts of "
                                    "what was set aside as satellite trail, sensor fault or cosmic ray; long_streaks: those set aside by length "
                                    "alone, with the id that keeps one"},
                          {"file": "{object}_report.json", "holds": "inputs, settings, astrometry and each frame's part",
                           "unit": None},
                          {"file": history.NAME, "unit": None,
                           "holds": f"every command of the project, added to and never rewritten; read it with {HISTORY}. "
                                    "In the output folder unless a history is found above it or --project is given"}],
            "output_names": "in {object} and {filter}, each run of characters other than letters, digits, '.', '+' "
                            "and '-' becomes '_'; a frame with no filter name gives NoFilter",
            "mask_bits": [{"bit": bit, "header_key": key, "meaning": meaning.removeprefix("bit: ")}
                          for bit, key, meaning in pipeline.MASK_KEYS],
            "exit_statuses": [{"code": code, "status": status, "meaning": meaning}
                              for code, (status, meaning) in _EXITS.items()]}


class _Describe(argparse.Action):
    """``--describe``: print the interface as JSON and stop, as ``--help`` does, with no other argument needed."""

    def __call__(self, parser, namespace, values, option_string=None):
        print(json.dumps(_description(parser), indent=2))
        parser.exit()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f"{COMMAND}", description=__doc__.split(": ", 1)[1])
    parser.add_argument("--describe", action=_Describe, nargs=0,
                        help="print the inputs, settings, outputs and exit statuses as JSON and stop")
    parser.add_argument("--lights", nargs="+", required=True, help="folders or files of light frames (FITS or XISF, as the other frames)")
    parser.add_argument("--object", required=True, help="the OBJECT header of the lights to stack")
    parser.add_argument("--flats", nargs="+", required=True, help="folders or files of flat frames")
    parser.add_argument("--darks", required=True, help="folder of dark frames")
    parser.add_argument("--bias", help="folder of bias frames, or of their master; raw flats need it")
    parser.add_argument("--catalogue", required=True, help=f"star table: a folder of all-sky bands (see {FETCH}), or a table of the field with 2MASS (ra, dec, j_m), UCAC4 or Gaia DR3 columns")
    parser.add_argument("--out", required=True, help="folder for the masters and the report")
    parser.add_argument("--cache", help="folder that keeps the calibration masters, so a later run need not build them")
    parser.add_argument("--xisf", action="store_true", help="also write each master as XISF, beside the FITS file")
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object on standard output; progress goes to standard error")
    parser.add_argument("--dry-run", action="store_true",
                        help="make the checks a run makes and say what it would do; write nothing")
    parser.add_argument("--project", help="the project folder whose history this goes in (default: the nearest "
                                          "history in the output folder or above it, else a new one there)")
    parser.add_argument("--note", action="append", metavar="TEXT", help="why this was done so, kept in the history")
    tuning = parser.add_argument_group("tuning", "each also a key of the --config file; a flag wins over the file")
    tuning.add_argument("--config", help="JSON file of tuning inputs")
    tuning.add_argument("--rejection", choices=combine.METHODS, help=f"{_OTHERS['rejection']} (default noise-model)")
    tuning.add_argument("--local-normalization", choices=localnorm.METHODS,
                        help=f"{_OTHERS['local_normalization']} (default off)")
    tuning.add_argument("--scale-darks", action="store_true", default=None,
                        help=f"{_OTHERS['scale_darks']} (default off)")
    tuning.add_argument("--mask-trails", action="store_true", default=None,
                        help=f"{_OTHERS['mask_trails']} (default off)")
    tuning.add_argument("--nightly-flats", action="store_true", default=None,
                        help=f"{_OTHERS['nightly_flats']} (default off)")
    tuning.add_argument("--flats-for", action="append", metavar="NIGHT=SET", help=_OTHERS["flats_for"])
    tuning.add_argument("--drizzle", help=f"{_OTHERS['drizzle']} (default off)")
    tuning.add_argument("--autocrop", action="store_true", default=None, help=f"{_OTHERS['autocrop']} (default off)")
    tuning.add_argument("--no-flag-outliers", dest="flag_outliers", action="store_false", default=None,
                        help="do not list what differs between frames (listing is on by default)")
    tuning.add_argument("--keep-flagged", action="store_true", default=None,
                        help=f"{_OTHERS['keep_flagged']} (default off)")
    for name in ("keep_outliers", "remove_outliers"):
        tuning.add_argument(_FLAGS[name], dest=name, action="append", metavar="ID", help=_OTHERS[name])
    tuning.add_argument("--filter-sharpness", action="append", metavar="NAME=F", help=_OTHERS["filter_sharpness"])
    tuning.add_argument("--match-star-sizes", action="store_true", default=None,
                        help=f"{_OTHERS['match_star_sizes']} (default off)")
    tuning.add_argument("--reference-filter", help=_OTHERS["reference_filter"])
    for name, help_text in _NUMBERS.items():
        tuning.add_argument("--" + name.replace("_", "-"), type=float,
                            help=f"{help_text} (default {getattr(settings.Settings(), name):g})")
    args = parser.parse_args(argv)
    args.record = {}
    if args.dry_run:  # it changes nothing, and writes nothing
        return _run(args)
    with history.recorded(history.locate(args.out, args.project), COMMAND,
                          sys.argv[1:] if argv is None else argv, args.note) as record:
        args.record = record
        record["exit"] = _run(args)
    return record["exit"]


def _run(args) -> int:
    try:
        with stopping.tidily(), contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            chosen = settings.load(args.config, {name: getattr(args, name) for name in settings.NAMES})
            print(settings.describe(chosen), flush=True)
            inputs = dict(lights=args.lights, obj=args.object, flats=args.flats, darks=[args.darks], bias=[args.bias] if args.bias else [],
                          catalogue=args.catalogue, out=args.out, settings=chosen, keep=args.cache, xisf_copies=args.xisf)
            args.record.update(_asked(chosen))
            result = pipeline.plan(**inputs) if args.dry_run else pipeline.run(**inputs)
            if not args.dry_run:
                args.record.update(_done(result, args.out))
    except (pipeline.StackError, astrometry.AstrometryError, settings.SettingsError, frames.PixelError,
            OSError) as error:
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
    for kind, code in ((pipeline.HeaderError, "header"), (pipeline.StackError, "inputs"), (frames.PixelError, "inputs"), (astrometry.AstrometryError, "astrometry"),
                       (settings.SettingsError, "settings")):
        if isinstance(error, kind):
            return code
    return "io"


def _asked(chosen) -> dict:
    """The settings of a run for its history: every one, and those that are not the default."""
    every, usual = asdict(chosen), asdict(settings.Settings())
    return {"settings": every, "changed_settings": {k: v for k, v in every.items() if v != usual[k]}}


def _done(report: dict, out) -> dict:
    """What a finished run used and wrote, from its report, for the history."""
    filters = report["filters"]
    warnings = [f"{name}: {found[key]}" for name, found in filters.items()
                for key in ("flat_warning", "dark_warning") if key in found]
    if report["astrometry"].get("warning"):
        warnings.append(f"astrometry: {report['astrometry']['warning']}")
    if report["calibration_match"]["not_checked"]:
        warnings.append(f"not checked, no header: {', '.join(report['calibration_match']['not_checked'])}")
    used = report["inputs"]
    lights = {name: [frame["file"] for frame in found["frames"]] for name, found in filters.items()}
    written = [str(path) for found in filters.values() for stem in [Path(found["master"]).stem]
               for kind in ("", "_variance", "_coverage", "_mask", "_autocrop", "_drizzle", "_drizzle_weight")
               if (path := Path(out) / f"{stem}{kind}.fits").is_file()]
    written += [path for found in filters.values() for path in found.get("xisf", [])]
    if (listed := pipeline.outliers_path(out, report["object"])).is_file():
        written.append(str(listed))
    return {"inputs": {**{k: v for k, v in used.items() if k != "flats_taken"}, "lights": lights},
            "flats": used["flats_taken"],
            "excluded": report["excluded"], "warnings": warnings,
            "calibration_dates": report["calibration_dates"],
            "reference_frame": report["reference_frame"],
            **({"calibration_cache": report["calibration_cache"]} if "calibration_cache" in report else {}),
            "outputs": [*written, str(pipeline.report_path(out, report["object"]))]}


def _fail(args, code: str, message: str) -> int:
    args.record["error"] = {"code": code, "message": message}
    print(f"{COMMAND}: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}, allow_nan=False))
    return _EXITS[code][0]


def _factors(frames_of_it: list) -> dict:
    """The range of the factors on the darks' current, where darks could be scaled."""
    found = sorted(frame["dark_factor"] for frame in frames_of_it if "dark_factor" in frame)
    if not found:
        return {}
    return {"dark_factor": {"min": found[0], "median": found[len(found) // 2], "max": found[-1]}}


def _summary(report: dict, out) -> dict:
    """The report cut to what is needed to judge a run."""
    filters = {}
    for name, found in report["filters"].items():
        rejected = [frame["rejected_fraction"] for frame in found["frames"]]
        filters[name] = {"master": found["master"], "frames_used": len(rejected),
                         "rejected_fraction": sum(rejected) / len(rejected), "median_noise": found["median_noise"],
                         "trails": len(found["trail_check"]),
                         "trails_passing": sum(check["passes"] is True for check in found["trail_check"]),
                         "drizzle_advice": found["drizzle_advice"],
                         "star_size": found["star_size"],
                         **_factors(found["frames"]),
                         **{key: found[key] for key in ("xisf", "autocrop", "drizzle", "flat_nights", "flat_warning", "dark_warning") if key in found}}
    brief = ("id", "significance", "length_arcsec", "near_star", "removed", "in_stack", "lineup")
    listed = report.get("outliers")
    outliers = {"outliers": {**{k: listed[k] for k in ("file", "total", "near_star", "removed", "set_aside", "not_found", "long_streaks")},
                             "strongest": [{k: item[k] for k in brief} for item in listed["strongest"]]}} if listed else {}
    return {**outliers, "status": "ok", "report": str(pipeline.report_path(out, report["object"])), "filters": filters,
            "astrometry": report["astrometry"], "excluded": report["excluded"],
            "star_size_ratio": report["star_size_ratio"],
            **({key: report[key] for key in ("autocrop", "calibration_cache") if key in report})}


def _gaps(found: dict) -> str:
    """What a range of files from a first to a last does not hold."""
    said = [f"{what}: {', '.join(map(str, found[key]))}"
            for key, what in (("not_taken", "not taken"), ("missing_numbers", "no file numbered")) if key in found]
    return f" ({'; '.join(said)})" if said else ""


def _dated(dates: dict) -> list:
    """The dates of the calibration frames, a line for each kind."""
    kinds = [(kind, dates[kind]) for kind in ("bias", "darks") if kind in dates]
    kinds += [(f"flats {name}", found) for name, found in dates["flats"].items()]
    lines = []
    for kind, found in kinds:
        if found["first"] is None:
            when = "date unknown"
        else:
            when = found["first"] if found["first"] == found["last"] else f"{found['first']} to {found['last']}"
            if "days_from_lights" in found:
                near, far = found["days_from_lights"]
                when += f", {near if near == far else f'{near} to {far}'} days from the lights"
            if "undated" in found:
                when += f", {found['undated']} with date unknown"
        master = " (a master carries the date of one of its frames)" if found.get("from_master") else ""
        lines.append(f"  {kind}: {found['frames']} frames, {when}{master}")
    return ["calibration dates:", *lines]


def _describe_plan(plan: dict) -> str:
    lines = []
    for name, f in plan["filters"].items():
        lines.append(f"{name}: {f['lights']} lights of {f['exposure_s']:g} s, {f['flats']} flats, {f['darks']} darks")
        if f.get("scaled_lights"):
            sources = ", ".join(f"{e:g} s" for e in f["dark_exposures_s"])
            lines.append(f"  {f['scaled_lights']} lights take darks of {sources}, scaled")
        lines += [f"  lights of {night}: {n['lights']}, flats of {n['flats_of']} ({n['flats']})"
                  for night, n in f["flat_nights"].items()]
        for r in f["light_ranges"]:
            lines.append(f"  files of {r['night']}: {r['first']} to {r['last']}{_gaps(r)}")
            lines += [f"    with flats {s['set']}: {s['first']} to {s['last']}{_gaps(s)}" for s in r["flats"]]
    lines.append(f"{plan['bias']} bias frames")
    lines += _dated(plan["calibration_dates"])
    lines += [f"left out: {e['file']}: {e['reason']}" for e in plan["excluded"]]
    lines.append(f"{len(plan['outputs'])} files would be written; about "
                 f"{plan['temporary_disk_bytes'] / 1e9:.1f} GB of temporary disk "
                 f"({plan['free_disk_bytes'] / 1e9:.1f} GB free) and "
                 f"{plan['peak_memory_bytes'] / 1e9:.1f} GB of memory")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
