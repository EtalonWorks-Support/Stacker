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

"""Giving a finished output its name, without ever taking another file's."""

import os
from pathlib import Path


def publish(partial: Path, out: Path) -> None:
    """Give the whole of ``partial`` the name ``out``, unless something took the name while it was written."""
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


def publish_all(pairs) -> None:
    """Publish each ``(partial, out)``; where one cannot be, take back those already published."""
    done = []
    try:
        for partial, out in pairs:
            publish(partial, out)
            done.append(out)
    except BaseException:
        for out in done:
            out.unlink(missing_ok=True)
        raise
