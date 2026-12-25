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

"""Calibration masters kept from one run to the next, so that a run need not build them again."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import disk

from . import calibrate, frames, xisf

# a master is good only for the code that built it
_CODE_FILES = [Path(m.__file__) for m in (calibrate, frames, xisf)]
_CODE = hashlib.sha256(b"".join(path.read_bytes() for path in _CODE_FILES)).hexdigest()


def fingerprint(paths, *also) -> str:
    """What a master depends on: the code, each frame's path, size and time of change, and ``also``."""
    described = [[str(p), s.st_size, s.st_mtime_ns] for p, s in ((Path(p).resolve(), os.stat(p)) for p in paths)]
    return hashlib.sha256(json.dumps([_CODE, np.__version__, described, *also]).encode()).hexdigest()


class Cache:
    """The masters in one folder, or none when ``folder`` is None. ``built`` and ``reused`` name what happened."""

    def __init__(self, folder):
        self.folder = None if folder is None else Path(folder)
        self.built, self.reused = [], []

    def master(self, name: str, key: str, build) -> np.ndarray:
        """The master ``name`` with the fingerprint ``key``: read if it is kept, else built by ``build()`` and kept."""
        if self.folder is None:
            return build()
        path = self.folder / f"{name.replace(' ', '_')}_{key[:32]}.npy"
        try:
            kept = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError):  # not there, or damaged
            pass
        else:
            self.reused.append(name)
            return kept
        made = build()
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.stem}.{os.getpid()}.npy")  # appears whole or not at all
        try:
            with disk.told(self.folder):
                np.save(partial, made)
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)  # still there only when the write failed
        self.built.append(name)
        return made
