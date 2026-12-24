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

"""``psf-stack-fetch``: download the parts of the all-sky star table that your sky needs.

The table comes in bands of declination (``catalogue.BANDS``). The published address is a list of them with their sizes
and checksums; its own SHA-256 is given or built in. This is the one part of the package that uses the network, and only
when run. A download is kept only if its SHA-256 matches."""

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import stopping
from .catalogue import BANDS, FORMAT
from .names import COMMAND, FETCH, PRODUCT

# the address and checksum of the published list of bands: the catalogue's own release, apart from Stacker's
URL: str | None = "https://github.com/EtalonWorks-Support/Stacker/releases/download/star-catalog-v1/bands.json"
SHA256: str | None = "82999c5c0456bb9adc6c4a576363e1b747bb6cdd7acfc5f79dc896a4bd62fb33"

MIN_ALTITUDE = 20.0  # degrees above the horizon a field must reach for its band to be worth having
_CHUNK = 1 << 20
_LIST_LIMIT = 1 << 20  # bytes; the list of bands is far smaller
_TIMEOUT = 60  # seconds without a byte
_STATUS = {"settings": 5, "io": 7, "internal": 1}  # as psf-stack's


class _Refused(Exception):
    """The address or checksum cannot be used."""


def _source(url, sha256) -> tuple[str, str]:
    """The address and checksum to use: those given, else the published ones."""
    if (url is None) != (sha256 is None):
        raise _Refused("--url and --sha256 go together")
    if url is None:
        url, sha256 = URL, SHA256
    if url is None:
        raise _Refused("no star table is published yet; give the address and checksum of one with --url and --sha256, "
                       f"or give {COMMAND} a table of the field instead")
    if not url.lower().startswith(("http://", "https://")):
        raise _Refused(f"the address must begin with http:// or https://, not {url!r}")
    try:
        parts = urllib.parse.urlsplit(url)
        usable = (url.isascii() and url.isprintable() and " " not in url and "@" not in parts.netloc
                  and bool(parts.hostname) and bool(parts.hostname.encode("idna"))
                  and (parts.port is None or parts.port > 0))
    except ValueError:  # an idna failure is one
        usable = False
    if not usable:
        raise _Refused(f"not an address that can be used: {url!r}")
    if not re.fullmatch("[0-9a-fA-F]{64}", sha256):
        raise _Refused(f"a SHA-256 is 64 hexadecimal digits, not {sha256!r}")
    return url, sha256.lower()


def bands_for(latitude: float, min_altitude: float = MIN_ALTITUDE) -> list[str]:
    """The bands that hold sky rising at least ``min_altitude`` degrees at ``latitude``."""
    if not -90 <= latitude <= 90:
        raise _Refused(f"a latitude is from -90 to 90 degrees, not {latitude:g}")
    if not 0 <= min_altitude < 90:
        raise _Refused(f"the lowest altitude is from 0 to under 90 degrees, not {min_altitude:g}")
    low, high = latitude - (90 - min_altitude), latitude + (90 - min_altitude)
    return [name for name, (south, north) in BANDS.items() if south < high and north > low]


def _request(url: str):
    return urllib.request.Request(url, headers={"User-Agent": f"{COMMAND}"})


def _read(url: str, limit: int) -> bytes:
    """A small file's bytes, at most ``limit`` of them."""
    try:
        with urllib.request.urlopen(_request(url), timeout=_TIMEOUT) as response:
            return response.read(limit)
    except urllib.error.URLError as error:
        raise OSError(f"cannot download {url}: {error}") from error
    except http.client.HTTPException as error:
        raise OSError(f"the download of {url} broke off: {error!r}") from error


def _listed(url: str, sha256: str) -> tuple[dict, dict]:
    """The bands the list at ``url`` offers: name to its file's address, size and checksum; and what the list says of
    the catalogue."""
    data = _read(url, _LIST_LIMIT)
    found = hashlib.sha256(data).hexdigest()
    if found != sha256:
        raise OSError(f"the list of bands has the SHA-256 {found}, not {sha256}; nothing was downloaded")
    try:
        listing = json.loads(data)
        if listing.get("format", FORMAT) != FORMAT:
            raise OSError(f"the catalogue at {url} is of format {listing['format']}; this {PRODUCT} reads format "
                          f"{FORMAT}: update {PRODUCT}; nothing was downloaded")
        about = {}
        if "version" in listing:
            about["catalog"] = {"name": str(listing.get("catalog", "")), "version": str(listing["version"]),
                                "format": FORMAT}
        if "credit" in listing:
            about["credit"] = str(listing["credit"])
        bands = {}
        for name, entry in listing["bands"].items():
            file = entry["file"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", file):
                raise ValueError(f"not a plain file name: {file!r}")
            bands[name] = {"file": file, "url": urllib.parse.urljoin(url, file), "bytes": int(entry["bytes"]),
                           "sha256": str(entry["sha256"]).lower()}
        if not bands:
            raise ValueError("it lists none")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise OSError(f"{url} is not a usable list of bands: {error!r}") from error
    return bands, about


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(out, url: str, sha256: str) -> bool:
    """Put the file at ``url`` in ``out``; False when ``out`` holds it already. ``out`` appears whole or not at all."""
    out = Path(out)
    if out.exists() and out.is_file() and _digest(out) == sha256:
        return False
    if out.exists() or out.is_symlink():  # a link to a disk that is away is not to be replaced either
        raise OSError(f"{out} exists and is not the table asked for; nothing is overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.part")
    digest, received = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(_request(url), timeout=_TIMEOUT) as response, open(partial, "wb") as file:
            total = int(response.headers.get("Content-Length") or 0)
            tenth = 0
            while chunk := response.read(_CHUNK):
                file.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                if total and 10 * received // total > tenth:
                    tenth = 10 * received // total
                    print(f"{received / 1e9:.2f} of {total / 1e9:.2f} GB", file=sys.stderr, flush=True)
        if total and received < total:
            raise OSError(f"the download stopped after {received} of {total} bytes")
        if digest.hexdigest() != sha256:
            raise OSError(f"the file's SHA-256 is {digest.hexdigest()}, not {sha256}; it was not kept")
        _publish(partial, out)
    except urllib.error.URLError as error:  # an HTTPError is one, and its text holds the status
        raise OSError(f"cannot download {url}: {error}") from error
    except http.client.HTTPException as error:
        raise OSError(f"the download of {url} broke off: {error!r}") from error
    finally:
        partial.unlink(missing_ok=True)
    return True


def _publish(partial: Path, out: Path) -> None:
    """Give the whole download its name, unless something took the name while it ran."""
    try:
        os.link(partial, out)  # fails, unlike a rename, when the name is taken
        return
    except FileExistsError:
        pass
    except OSError:  # a disk without hard links
        if not out.exists() and not out.is_symlink():
            os.replace(partial, out)
            return
    raise OSError(f"{out} exists now; nothing is overwritten")


def _get(args) -> dict:
    """Download the bands asked for; what the result says about each."""
    url, sha256 = _source(args.url, args.sha256)
    if args.min_altitude is not None and args.latitude is None:
        raise _Refused("--min-altitude goes with --latitude")
    wanted = None
    if args.latitude is not None:
        wanted = bands_for(args.latitude, MIN_ALTITUDE if args.min_altitude is None else args.min_altitude)
    listed, about = _listed(url, sha256)
    if wanted is None:
        wanted = [name for name in BANDS if args.all or name in args.bands]
    absent = [name for name in wanted if name not in listed]
    if absent:
        raise OSError(f"the list of bands at {url} has no {', '.join(absent)}")
    out = Path(args.out)
    total = sum(listed[name]["bytes"] for name in wanted)
    print(f"bands {' '.join(wanted)}: {total / 1e9:.2f} GB in all", file=sys.stderr, flush=True)
    done = []
    for name in wanted:
        entry = listed[name]
        path = out / entry["file"]
        try:
            downloaded = fetch(path, entry["url"], entry["sha256"])
        except OSError as error:
            if not done:
                raise
            kept = ", ".join(Path(band["path"]).name for band in done)
            raise OSError(f"{error}; checked and kept: {kept}; run again for the rest") from error
        done.append({"band": name, "path": str(path), "bytes": path.stat().st_size, "downloaded": downloaded})
    return {"status": "ok", "folder": str(out), "bytes": sum(band["bytes"] for band in done), "bands": done,
            **about}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f"{FETCH}", description=__doc__.split(": ", 1)[1].split("\n")[0],
                                     epilog="bands of declination: " + ", ".join(
                                         f"{name} {low} to {high}" for name, (low, high) in BANDS.items()))
    parser.add_argument("--out", required=True, help=f"folder for the bands; give it to {COMMAND} --catalogue")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--latitude", type=float, help="your latitude in degrees, south negative: the bands you can see")
    which.add_argument("--bands", nargs="+", choices=tuple(BANDS), help="these bands")
    which.add_argument("--all", action="store_true", help="the whole sky")
    parser.add_argument("--min-altitude", type=float,
                        help=f"with --latitude: the lowest altitude you image at, degrees (default {MIN_ALTITUDE:g})")
    parser.add_argument("--url", help="use the list of bands at this address instead of the published one; "
                                      "needs --sha256")
    parser.add_argument("--sha256", help="the checksum the list at --url must have")
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object on standard output; progress goes to standard error")
    args = parser.parse_args(argv)
    try:
        with stopping.tidily():
            result = _get(args)
    except _Refused as error:
        return _fail(args, "settings", str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json answers with its one object whatever goes wrong
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    if args.json:
        print(json.dumps(result))
    else:
        for band in result["bands"]:
            print(f"{band['path']}: {band['bytes'] / 1e9:.2f} GB, "
                  f"{'downloaded' if band['downloaded'] else 'already there'}, SHA-256 checked")
        if "catalog" in result:
            print(f"star catalogue {result['catalog']['name']} version {result['catalog']['version']}")
        if "credit" in result:
            print(result["credit"])
    return 0


def _fail(args, code: str, message: str) -> int:
    print(f"{FETCH}: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _STATUS[code]


if __name__ == "__main__":
    sys.exit(main())
