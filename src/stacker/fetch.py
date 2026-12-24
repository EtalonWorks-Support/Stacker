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

"""``psf-stack-fetch``: download the all-sky star table that ``psf-stack --catalogue`` reads.

The one part of the package that uses the network, and only when run. A download is kept only if its SHA-256 matches."""

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# the published table's address and checksum; None until a table is published
URL: str | None = None
SHA256: str | None = None

_CHUNK = 1 << 20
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
                       "or give psf-stack a table of the field instead")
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
        request = urllib.request.Request(url, headers={"User-Agent": "psf-stack"})
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response, open(partial, "wb") as file:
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


def _stopped(number, _frame):
    raise SystemExit(128 + number)  # unwinds, so that the part file is removed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="psf-stack-fetch", description=__doc__.split(": ", 1)[1].split("\n")[0])
    parser.add_argument("--out", required=True, help="the file to write, such as 2mass.fits")
    parser.add_argument("--url", help="download from this address instead of the published one; needs --sha256")
    parser.add_argument("--sha256", help="the checksum the file at --url must have")
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object on standard output; progress goes to standard error")
    args = parser.parse_args(argv)
    before = signal.signal(signal.SIGTERM, _stopped)
    try:
        url, sha256 = _source(args.url, args.sha256)
        downloaded = fetch(args.out, url, sha256)
    except _Refused as error:
        return _fail(args, "settings", str(error))
    except OSError as error:
        return _fail(args, "io", str(error))
    except Exception as error:  # noqa: BLE001 - --json answers with its one object whatever goes wrong
        return _fail(args, "internal", f"{type(error).__name__}: {error}")
    finally:
        signal.signal(signal.SIGTERM, before)
    size = Path(args.out).stat().st_size
    if args.json:
        print(json.dumps({"status": "ok", "path": str(args.out), "bytes": size, "sha256": sha256,
                          "downloaded": downloaded}))
    else:
        print(f"{args.out}: {size / 1e9:.2f} GB, {'downloaded' if downloaded else 'already there'}, SHA-256 checked")
    return 0


def _fail(args, code: str, message: str) -> int:
    print(f"psf-stack-fetch: {message}", file=sys.stderr)
    if args.json:
        print(json.dumps({"status": "error", "code": code, "message": message}))
    return _STATUS[code]


if __name__ == "__main__":
    sys.exit(main())
