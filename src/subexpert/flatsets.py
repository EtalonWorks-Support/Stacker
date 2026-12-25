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
from pathlib import Path, PurePath

from subexpert import frames, nights

_NUMBER = re.compile(r"(?<!\d)(\d{1,5})(-\d+)?$")  # a frame's number at the end of its name, and what a copy was given
_PARTS = re.compile(r"[_ ](?=[^_ ])")
# a part of a name that changes from frame to frame or night to night: a date, a time, a length of exposure, a
# temperature or the binning. A whole number of fewer than six digits is kept: it may be a target's
_CHANGES = re.compile(r"[-+]?\d+(\.\d+)?(s|sec|C)|[-+]?\d+\.\d+|-\d+|\d{6,}([-T.]\d+)*|\d+([-:]\d+)+(T\d+([-:.]\d+)*)?|"
                      r"[Bb]in\d+|\d+x\d+")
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
    parts = []
    for part in (stem[:found.start()] if found else stem).split("_"):
        words = [w for w in part.split(" ") if w and not _CHANGES.fullmatch(w) and w != frame.filter_name]
        if words:
            parts.append(" ".join(words))
    return "_".join(parts).strip("_ -"), suffix, number


def _order(frame) -> tuple:
    return str(frame.header.get("DATE-OBS", "")), frame.path.name


def ids(flats) -> dict:
    """The set each flat belongs to, by path. A night's flats are one set, named by its date, unless their names tell
    two apart: each is then named by the date and what its file names share."""
    by_night: dict = {}
    for frame in flats:
        key = (_series(frame)[0], str(frame.path.parent))
        by_night.setdefault(nights.night(frame.header) or "undated", {}).setdefault(key, []).append(frame)
    out = {}
    for night, named in by_night.items():
        sets = []  # [name, filters, frames, parts of the name]
        # one session's flats are one set: no filter in common, and one name's parts all found in the other's
        for (name, folder), members in sorted(named.items(), key=lambda item: (-len(item[0][0].split("_")), item[0])):
            filters = {f.filter_name for f in members}
            parts = {p for p in name.split("_") if p}
            into = next((s for s in sets if not s[1] & filters and (parts <= s[3] or s[3] <= parts)), None)
            if into:
                into[1] |= filters
                into[2] += members
            else:
                sets.append([name or Path(folder).name, filters, list(members), parts])
        taken: dict = {}
        for name, _, members, _ in sorted(sets, key=lambda s: s[0]):
            taken[name] = taken.get(name, 0) + 1
            label = name if taken[name] == 1 else f"{name} #{taken[name]}"
            out.update({f.path: night if len(sets) == 1 else f"{night}/{label}" for f in members})
    return out


def span(taken, among, every=None) -> dict:
    """The first and last file of ``taken`` by capture time, and what lies between them that is not in it: files of
    ``among`` (those of the same filter) it does not take, and frame numbers no file has. ``every`` is the frames of
    all filters, for names whose counter runs on from one filter to the next."""
    taken = sorted(taken, key=_order)
    used = {f.path for f in taken}
    out = {"count": len(taken), "first": taken[0].path.name, "last": taken[-1].path.name}
    start, end = _order(taken[0]), _order(taken[-1])
    skipped = [f.path.name for f in sorted(among, key=_order) if f.path not in used and start < _order(f) < end]

    def numbered(found) -> dict:
        out: dict = {}
        for frame in found:
            name, suffix, number = _series(frame)
            if number is not None:
                out.setdefault((name, suffix, nights.night(frame.header)), {}).setdefault(frame.filter_name, set()).add(number)
        return out

    mine, there, shared = numbered(taken), numbered(among), numbered(every if every is not None else among)
    missing = set()
    for key, by_filter in mine.items():
        for name, numbers in by_filter.items():
            counters = shared.get(key, {}).values()
            # one counter for every filter: no number is held by two of them, and their ranges run into each other
            one = len(counters) > 1 and sum(map(len, counters)) == len(set().union(*counters)) and \
                all(any(min(a) < max(b) and min(b) < max(a) for b in counters if b is not a) for a in counters)
            known = set().union(*counters) if one else there.get(key, {}).get(name, set())
            missing |= set(range(min(numbers), max(numbers) + 1)) - known - numbers
    if skipped:
        out["not_taken"] = skipped
    if missing:
        out["missing_numbers"] = sorted(missing)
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
            filters[wanted] = {**span(of_filter, [f for f in flats if f.filter_name == wanted], flats),
                               **({"exposure_s": _range([float(f.header["EXPOSURE"]) for f in of_filter])}
                                  if all("EXPOSURE" in f.header for f in of_filter) else {})}
        out[name] = {"night": nights.night(members[0].header) or "undated",
                     "folders": sorted({str(PurePath(f.path).parent) for f in members}),
                     "filters": filters, **camera(members)}
    return out
