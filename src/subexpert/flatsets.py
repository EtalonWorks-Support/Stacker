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

"""The facts flats are matched to lights by: which flats belong together, and which files a range of frames holds."""

import re
from pathlib import PurePath

from subexpert import frames, nights

_NUMBER = re.compile(r"(\d+)(-\d+)?$")  # a frame's number at the end of its name, and what a copy of it was given
_EXPOSURE_OR_BINNING = re.compile(r"_?\d+(\.\d+)?sec|_\d+x\d+(?=_|$)")
_CAMERA = (("focus_position", "FOCPOS"), ("focus_temperature_c", "FOCTEMP"), ("temperature_c", "CCD-TEMP"),
           ("gain", "GAIN"), ("offset", "OFFSET"), ("binning", "XBINNING"), ("readout_mode", "READOUTM"))


def _series(frame) -> tuple:
    """A frame's file name apart from what changes from one frame to the next, and its number (None without one)."""
    stem = frame.path.stem
    if frames.is_master(frame.header):
        return "master", "", None
    found = _NUMBER.search(stem)
    number = int(found.group(1)) if found else None
    suffix = (found.group(2) or "") if found else ""
    name = _EXPOSURE_OR_BINNING.sub("", stem[:found.start()] if found else stem).rstrip("_ -")
    if frame.filter_name:
        name = re.sub(rf"(^|_+){re.escape(frame.filter_name)}(?=_|$)", "", name).strip("_ -")
    return name, suffix, number


def _order(frame) -> tuple:
    return str(frame.header.get("DATE-OBS", "")), frame.path.name


def ids(flats) -> dict:
    """The set each flat belongs to, by path. A night's flats are one set, named by its date, unless their names tell
    two sets of one filter apart: each is then named by the date and what its file names share."""
    by_night: dict = {}
    for frame in flats:
        by_night.setdefault(nights.night(frame.header) or "undated", {}).setdefault(_series(frame)[0], []).append(frame)
    out = {}
    for night, named in by_night.items():
        sets = []  # [name, filters, frames]; names with no filter in common are one set
        for name, members in sorted(named.items()):
            filters = {f.filter_name for f in members}
            into = next((s for s in sets if not s[1] & filters), None)
            if into:
                into[1] |= filters
                into[2] += members
            else:
                sets.append([name, filters, list(members)])
        for name, _, members in sets:
            out.update({f.path: night if len(sets) == 1 else f"{night}/{name}" for f in members})
    return out


def span(taken, among) -> dict:
    """The first and last file of ``taken`` by capture time, and what lies between them that is not in it: files of
    ``among`` it does not take, and frame numbers no file of ``among`` has."""
    taken = sorted(taken, key=_order)
    used = {f.path for f in taken}
    out = {"count": len(taken), "first": taken[0].path.name, "last": taken[-1].path.name}
    start, end = _order(taken[0]), _order(taken[-1])
    skipped = [f.path.name for f in sorted(among, key=_order) if f.path not in used and start < _order(f) < end]
    numbers: dict = {}
    for frame in taken:
        name, suffix, number = _series(frame)
        if number is not None:
            numbers.setdefault((name, suffix, nights.night(frame.header)), set()).add(number)
    there: dict = {}
    for frame in among:
        name, suffix, number = _series(frame)
        there.setdefault((name, suffix, nights.night(frame.header)), set()).add(number)
    missing = sorted({n for key, found in numbers.items() for n in range(min(found), max(found) + 1)
                      if n not in there.get(key, ())})
    if skipped:
        out["not_taken"] = skipped
    if missing:
        out["missing_numbers"] = missing
    return out


def _range(values: list) -> list:
    return [min(values), max(values)]


def camera(members) -> dict:
    """What the headers of ``members`` say about how they were taken; a fact no header gives is left out."""
    out = {}
    for key, header in _CAMERA:
        found = [f.header[header] for f in members if header in f.header]
        if not found:
            continue
        if isinstance(found[0], str):
            out[key] = found[0] if len(set(found)) == 1 else sorted(set(found))
        elif key in ("gain", "offset", "binning"):
            out[key] = found[0] if len(set(found)) == 1 else sorted(set(found))
        else:
            out[key] = _range(found)
    angles = sorted({round(float(f.header["ANGLE"]), 1) for f in members if "ANGLE" in f.header})
    if angles:
        out["angle_deg"] = angles
    return out


def describe(flats, set_of: dict) -> dict:
    """Every set of flats: its night, folders, what was taken in each filter and how."""
    out = {}
    for name in sorted(set(set_of[f.path] for f in flats)):
        members = [f for f in flats if set_of[f.path] == name]
        filters = {}
        for wanted in sorted({f.filter_name for f in members}):
            of_filter = [f for f in members if f.filter_name == wanted]
            filters[wanted] = {**span(of_filter, [f for f in flats if f.filter_name == wanted]),
                               **({"exposure_s": _range([float(f.header["EXPOSURE"]) for f in of_filter])}
                                  if all("EXPOSURE" in f.header for f in of_filter) else {})}
        out[name] = {"night": nights.night(members[0].header) or "undated",
                     "folders": sorted({str(PurePath(f.path).parent) for f in members}),
                     "filters": filters, **camera(members)}
    return out
