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

"""Which night's flats each light is divided by."""

from datetime import datetime, timedelta

_FEW = 3  # a night with fewer flats of a filter is passed over while another night has at least this many


def night(header) -> str | None:
    """The date of the evening a frame's night began, from its local time, or its UTC time without one; None without a
    readable time."""
    for key in ("DATE-LOC", "DATE-OBS"):
        try:
            taken = datetime.fromisoformat(str(header[key]).strip()[:19])
        except (KeyError, ValueError):
            continue
        return (taken - timedelta(hours=12)).date().isoformat()
    return None


def match(light_nights, flats_by_night: dict) -> dict:
    """For each of ``light_nights``, the night of ``flats_by_night`` (night to flats) nearest to it, the earlier of two
    equally near. A light without a night takes the first."""
    full = sorted(n for n, flats in flats_by_night.items() if len(flats) >= _FEW) or sorted(flats_by_night)

    def apart(light, flat):
        return abs((datetime.fromisoformat(flat) - datetime.fromisoformat(light)).days)

    return {light: full[0] if light is None else min(full, key=lambda flat: apart(light, flat))
            for light in light_nights}
