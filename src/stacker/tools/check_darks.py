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

"""Do the old darks still fit the lights?

Usage: uv run python -m stacker.tools.check_darks --lights <dithered lights of one filter> --object "My target"
       --flats <flats of that filter> --darks <dir> --bias <dir>

Reads only and prints the result. Each light is dark subtracted and flat fielded, without cosmetic correction.
"""
import argparse
import json
import sys

import numpy as np
from scipy.ndimage import median_filter

from stacker import calibrate, frames, stars

_HOT_LIMIT_SIGMA = 1.0
_NEW_SIGMA = 10.0
_NEW_FRACTION_LIMIT = 1e-4


def check(images, hot: np.ndarray) -> dict:
    """(a) the median over frames of the hot pixels' residual against their neighbours, in sky sigmas; (b) the
    fraction of other pixels standing more than 10 sigma above their neighbours in over half the frames."""
    residuals = []
    above = np.zeros(hot.shape, np.uint16)
    count = 0
    for image in images:
        sigma = stars.sky_level(image)[1]
        excess = (image - median_filter(image, 3)) / sigma
        residuals.append(excess[hot])
        above += excess > _NEW_SIGMA
        count += 1
    hot_residual = float(np.median(np.stack(residuals))) if hot.any() else 0.0
    new_fraction = float(np.mean((above > count / 2) & ~hot))
    return {"frames": count, "n_hot": int(hot.sum()), "hot_residual_sigma": hot_residual,
            "new_defect_fraction": new_fraction,
            "passes": abs(hot_residual) <= _HOT_LIMIT_SIGMA and new_fraction <= _NEW_FRACTION_LIMIT}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--lights", "--flats", "--darks", "--bias"):
        parser.add_argument(name, required=True, nargs="+")
    parser.add_argument("--object", required=True)
    parser.add_argument("--filter", default="Lum")
    args = parser.parse_args(argv)
    lights = [f for f in frames.scan(args.lights, imagetyp="LIGHT", obj=args.object) if f.filter_name == args.filter]
    flats = [f.path for f in frames.scan(args.flats, imagetyp="FLAT") if f.filter_name == args.filter]
    exposure = float(lights[0].header["EXPOSURE"])
    dark = calibrate.master([f.path for f in frames.scan(args.darks, imagetyp="DARK")
                             if float(f.header["EXPOSURE"]) == exposure])
    bias = calibrate.master([f.path for f in frames.scan(args.bias, imagetyp="BIAS")])
    flat = calibrate.master_flat(flats, bias)
    images = (calibrate.calibrate_light(frames.read_data(f.path), dark, flat) for f in lights)
    print(json.dumps(check(images, calibrate.hot_pixels(dark)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
