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
"""Disk space: taken before a mapped file is written, and a full disk said in words."""

import errno
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class DiskFull(OSError):
    pass


def free_bytes(folder) -> int:
    """What is free where ``folder`` is, or would be made."""
    folder = Path(folder).absolute()
    return shutil.disk_usage(next(p for p in (folder, *folder.parents) if p.exists())).free


def reserve_frame(mapped, index: int, rows=None) -> None:
    """Take the disk for frame ``index`` of the memory-mapped stack ``mapped``, or for its ``rows`` (a mask), before
    it is written. Such a file is made without its blocks, and writing to one on a full disk kills the process; asked
    for first, a full disk is an ``OSError``."""
    frame = mapped[0].nbytes
    height = mapped.shape[1]
    row = frame // height
    if rows is None:
        spans = [(0, height)]
    else:  # each run of wanted rows
        edges = np.flatnonzero(np.diff(np.r_[False, rows, False].astype(np.int8)))
        spans = list(zip(edges[::2], edges[1::2]))
    if not spans:
        return
    with open(mapped.filename, "r+b") as file:
        for first, last in spans:
            start, length = mapped.offset + index * frame + int(first) * row, int(last - first) * row
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(file.fileno(), start, length)
                    continue
                except OSError as error:
                    if error.errno not in (errno.EOPNOTSUPP, errno.EINVAL):  # a filesystem that cannot
                        raise
            _rewrite(file, start, length)


def _rewrite(file, start: int, length: int) -> None:
    """Where the system cannot reserve: write what is there back over itself, which takes its blocks."""
    for at in range(start, start + length, 1 << 22):
        file.seek(at)
        chunk = file.read(min(1 << 22, start + length - at))
        file.seek(at)
        file.write(chunk)
    file.flush()


def _is_full(error: OSError) -> bool:
    # NumPy and Astropy report a short write without an error number
    return (error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
            or "requested and" in str(error) or "Not enough space" in str(error))


@contextmanager
def told(folder, needed: int | None = None):
    """Turn a full disk met inside into one ``DiskFull`` that says where, what is free and what the run needs. It is
    entered inside the temporary folder's block, so that the free space is read before that folder goes."""
    try:
        yield
    except OSError as error:
        if not _is_full(error):
            raise
        message = f"disk full while writing in {folder}: {free_bytes(folder) / 1e9:.1f} GB free when it failed"
        if needed:
            message += f"; the run needs about {needed / 1e9:.1f} GB of temporary disk"
        raise DiskFull(message) from error
