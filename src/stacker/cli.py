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
import sys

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
        chosen = settings.load(args.config, {name: getattr(args, name) for name in settings.NAMES})
        print(settings.describe(chosen), flush=True)
        pipeline.run(lights=args.lights, obj=args.object, flats=args.flats, darks=[args.darks], bias=[args.bias],
                     catalogue=args.catalogue, out=args.out, settings=chosen)
    except (pipeline.StackError, astrometry.AstrometryError, settings.SettingsError, OSError) as error:
        print(f"psf-stack: {error}", file=sys.stderr)
        return 2
    except KeyError as error:
        print(f"psf-stack: missing FITS header or catalogue column {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
