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

"""The history of a project: one line when a command starts and one when it ends, only ever added to."""

import argparse
import contextlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .names import COMMAND, HISTORY

NAME = f"{COMMAND}-history.jsonl"
_SCHEMA = 1


def locate(out, project=None) -> Path:
    """The history a command writing into ``out`` adds to: that of ``project`` if given; else the nearest there is, in
    ``out`` or a folder above it; else a new one in ``out``."""
    if project is not None:
        return Path(project) / NAME
    out = Path(out)
    # a history in the home folder or at the root speaks for that folder alone, not for all below it
    ends = {Path.home().absolute(), Path(out.absolute().anchor)}
    for folder in (out.absolute(), *out.absolute().parents):
        if folder != out.absolute() and folder in ends:
            break
        if (folder / NAME).is_file():
            return folder / NAME
    return out / NAME


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(path, line: dict) -> None:
    """Add one line. A history that cannot be written is said, and the work goes on."""
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as out:
            out.seek(0, 2)
            if out.tell():
                out.seek(-1, 2)
                if out.read(1) != b"\n":  # a line cut off as it was written stays a line of its own
                    out.write(b"\n")
            out.write((json.dumps(line, default=str) + "\n").encode())
    except OSError as error:
        print(f"{COMMAND}: warning: cannot write the history {path}: {error}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def recorded(path, command: str, argv, notes):
    """Record one command around the work done within. Yields a dict the work adds its facts to; one with ``error`` or
    a nonzero ``exit`` ended in an error."""
    ident = uuid.uuid4().hex[:12]
    append(path, {"event": "start", "schema": _SCHEMA, "id": ident, "time": _now(), "command": command,
                  "tool_version": __version__, "argv": list(argv), "cwd": str(Path.cwd()), "notes": list(notes or [])})
    facts: dict = {}
    status = "stopped"  # unless the work returns
    try:
        yield facts
        status = "error" if "error" in facts or facts.get("exit") else "ok"
    except BaseException as error:
        facts.setdefault("error", {"code": "stopped", "message": f"{type(error).__name__}: {error}"})
        raise
    finally:
        append(path, {"event": "end", "id": ident, "time": _now(), "status": status, **facts})


def read(path) -> list[dict]:
    """Every entry of a history, oldest first, each command's two lines as one."""
    entries: dict = {}
    for text in Path(path).read_text().splitlines():
        try:
            line = json.loads(text)
            event, ident = line.pop("event"), line["id"]
        except (ValueError, KeyError):
            continue  # a line cut off as it was written
        if event == "start":
            line["started"] = line.pop("time")
            entries[ident] = {**line, "status": "did not finish"}
        elif ident in entries:
            line["finished"] = line.pop("time")
            entries[ident].update(line)
    return list(entries.values())


def dated(dates: dict) -> list:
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


def _text(entry: dict) -> str:
    lines = [f"{entry['started']}  {entry['command']}  {entry['status']}  [{entry['id']}]"]
    if "error" in entry:
        lines.append(f"  error: {entry['error']['message']}")
    flats = entry.get("flats", {})
    for name, found in entry.get("inputs", {}).get("lights", {}).items():
        nights = ", ".join(f"{night} with {len(paths)} flats" for night, paths in flats.get(name, {}).items())
        lines.append(f"  {name}: {len(found)} lights" + (f"; {nights}" if nights else ""))
    lines += [f"  left out: {Path(e['file']).name}: {e['reason']}" for e in entry.get("excluded", [])]
    for name, frames in entry.get("alignment_residual_px", {}).items():
        others = [v for file, v in frames.items() if file != entry.get("reference_frame")]  # it fits itself exactly
        if others:
            lines.append(f"  {name} alignment residual: {min(others):.2f} to {max(others):.2f} px")
    if "calibration_dates" in entry:
        lines += dated(entry["calibration_dates"])
    changed = entry.get("changed_settings")
    if changed:
        lines.append("  settings changed: " + ", ".join(f"{k}={v}" for k, v in changed.items()))
    lines += [f"  warning: {w}" for w in entry.get("warnings", [])]
    if entry.get("outputs"):
        lines.append(f"  wrote {len(entry['outputs'])} files in {Path(entry['outputs'][0]).parent}")
    lines += [f"  note: {n}" for n in entry.get("notes", [])]
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog=HISTORY, description="what was done in a project, oldest first")
    parser.add_argument("project", help="the project folder, or a folder of outputs inside it")
    parser.add_argument("--json", action="store_true", help="print every entry, in full, as one JSON object")
    parser.add_argument("--show", metavar="ID", help="print one entry in full")
    parser.add_argument("--add-note", action="append", metavar="TEXT", help="add an entry that says why something was done")
    args = parser.parse_args(argv)
    path = locate(args.project)
    if not path.is_file():
        print(f"{HISTORY}: no history in {args.project} or above it", file=sys.stderr)
        return 3
    if args.add_note:
        with recorded(path, HISTORY, argv, args.add_note):
            pass
        return 0
    entries = read(path)
    if args.show:
        found = next((e for e in entries if e["id"] == args.show), None)
        if found is None:
            print(f"{HISTORY}: {path} has no entry {args.show}", file=sys.stderr)
            return 3
        print(json.dumps(found, indent=1))
    elif args.json:
        print(json.dumps({"status": "ok", "history": str(path), "entries": entries}))
    else:
        print(f"{path}\n" + "\n".join(map(_text, entries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
