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

"""The tuning inputs of a run: the defaults, a JSON config file over them, command-line flags over that."""

import json
import math
import re
from dataclasses import dataclass, fields, replace
from pathlib import Path

from . import calibrate, combine, localnorm


class SettingsError(ValueError):
    """A setting that cannot be used."""


FLATS_FOR = re.compile(r"^(?:(?P<filter>[^=]+?):)?(?P<night>\d{4}-\d\d-\d\d|undated)=(?P<sets>.+)$")

@dataclass(frozen=True)
class Settings:
    rejection: str = combine.METHODS[0]
    reject_sigma: float = combine.REJECT_SIGMA
    signal_term: float = combine.SIGNAL_TERM
    protect_peak_sigma: float = combine.PROTECT_PEAK_SIGMA
    protect_radius_fwhm: float = combine.PROTECT_RADIUS_FWHM
    hot_sigma: float = calibrate.HOT_SIGMA
    temperature_tolerance: float = calibrate.TEMPERATURE_TOLERANCE
    scale_darks: bool = False    # True: a light with no dark of its exposure or temperature takes another, scaled
    local_normalization: str = localnorm.METHODS[0]
    mask_trails: bool = False
    reference_filter: str | None = None  # None: the filter that shows the most stars
    sharpness: float = combine.SHARPNESS
    autocrop: bool = False
    filter_sharpness: tuple = ()     # "NAME=factor": one filter's own factor
    match_star_sizes: bool = False   # choose each filter's factor to bring the star sizes together
    drizzle: str = "off"         # "off", "auto" (as advised) or a scale from 1 to 3
    drizzle_pixfrac: float = 0.0  # 0: the smallest that covers the grid evenly
    nightly_flats: bool = False  # True: each light takes its own night's flats, the combined flat where it has none
    flats_for: tuple = ()        # "[FILTER:]NIGHT=SET[+SET]": the flats that night's lights take
    min_weight: float = 0.05     # of the best frame's weight in its filter
    max_fwhm: float = 0.0        # times the filter's median star width; 0: no limit
    max_eccentricity: float = 0.0  # 0: no limit
    flag_outliers: bool = True   # list what differs from the other frames
    flag_sigma: float = 5.0      # how far above the noise a detection stands to be listed
    min_trail_length: float = 90.0  # arcsec from which a trail is a satellite's; 0: every trail found is
    keep_flagged: bool = False   # leave every listed item in; by default those away from stars are removed
    keep_outliers: tuple = ()    # identifiers of listed items that rejection leaves in the stack
    remove_outliers: tuple = ()  # identifiers of listed items left out of the combine


NAMES = tuple(f.name for f in fields(Settings))
MAY_BE_ZERO = ("signal_term", "protect_peak_sigma", "protect_radius_fwhm", "temperature_tolerance", "sharpness",
               "min_weight", "max_fwhm", "max_eccentricity",
               "drizzle_pixfrac", "min_trail_length")
AT_MOST = {"sharpness": 1, "min_weight": 1, "max_eccentricity": 1, "drizzle_pixfrac": 1}


def _checked(name: str, value):
    if name == "rejection":
        if value not in combine.METHODS:
            raise SettingsError(f"rejection must be one of {', '.join(combine.METHODS)}, not {value!r}")
        return value
    if name == "local_normalization":
        if value not in localnorm.METHODS:
            raise SettingsError(f"local_normalization must be one of {', '.join(localnorm.METHODS)}, not {value!r}")
        return value
    if name == "filter_sharpness":
        pairs = [f"{k}={v}" for k, v in value.items()] if isinstance(value, dict) else value
        out = []
        for pair in pairs if isinstance(pairs, (list, tuple)) else [pairs]:
            filter_name, _, factor = str(pair).rpartition("=")
            try:
                number = float(factor)
            except ValueError:
                number = math.nan
            if not filter_name or not 0 <= number <= 1:
                raise SettingsError(f"filter_sharpness must be NAME=factor with a factor from 0 to 1, not {pair!r}")
            out.append(f"{filter_name}={number:g}")
        return tuple(out)
    if name == "flats_for":
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and FLATS_FOR.match(v) for v in value):
            raise SettingsError(f"flats_for must be a list of [FILTER:]NIGHT=SET[+SET], where NIGHT is the evening's "
                                f"date (or undated) and SET a set of flats a dry run lists, not {value!r}")
        return tuple(value)
    if name in ("keep_outliers", "remove_outliers"):
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise SettingsError(f"{name} must be a list of identifiers, not {value!r}")
        return tuple(value)
    if name in ("mask_trails", "scale_darks", "autocrop", "nightly_flats", "flag_outliers", "match_star_sizes", "keep_flagged"):
        if not isinstance(value, bool):
            raise SettingsError(f"{name} must be true or false, not {value!r}")
        return value
    if name == "reference_filter":
        if value is not None and not isinstance(value, str):
            raise SettingsError(f"reference_filter must be a filter name, not {value!r}")
        return value
    if name == "drizzle":
        if value in ("off", "auto"):
            return value
        try:
            scale = float(value)
        except (TypeError, ValueError):
            scale = math.nan
        if isinstance(value, bool) or not 1 <= scale <= 3:
            raise SettingsError(f"drizzle must be off, auto or a scale from 1 to 3, not {value!r}")
        return f"{scale:g}"
    number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not number or value < 0 or (value == 0 and name not in MAY_BE_ZERO):
        kind = "zero or more" if name in MAY_BE_ZERO else "above zero"
        raise SettingsError(f"{name} must be a number {kind}, not {value!r}")
    if value > AT_MOST.get(name, math.inf):
        raise SettingsError(f"{name} must be at most {AT_MOST[name]}, not {value!r}")
    return float(value)


def load(config, flags: dict) -> Settings:
    """The settings from the JSON file ``config`` (or None), with every ``flags`` value that is not None over it."""
    values = {}
    if config is not None:
        try:
            values = json.loads(Path(config).read_text())
        except (OSError, ValueError) as error:
            raise SettingsError(f"cannot read the JSON config {config}: {error}") from error
        if not isinstance(values, dict):
            raise SettingsError(f"{config}: the config must be a JSON object")
        unknown = sorted(set(values) - set(NAMES))
        if unknown:
            raise SettingsError(f"{config}: unknown setting {', '.join(unknown)}; the settings are {', '.join(NAMES)}")
    values = {**values, **{name: value for name, value in flags.items() if value is not None}}
    out = replace(Settings(), **{name: _checked(name, value) for name, value in values.items()})
    if not out.flag_outliers and (out.keep_flagged or out.keep_outliers or out.remove_outliers):
        raise SettingsError("keep_flagged, keep_outliers and remove_outliers are about listed items: they need flag_outliers")
    return out


def _shown(value) -> str:
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, tuple):
        return ", ".join(value) or "none"
    return value if isinstance(value, str) else f"{value:g}"


def describe(chosen: Settings) -> str:
    """Each setting's current value and its default, as a run states them."""
    lines = [f"  {name:<20} {_shown(getattr(chosen, name)):<12} (default {_shown(getattr(Settings(), name))})"
             for name in NAMES]
    return "\n".join(["settings:", *lines])
