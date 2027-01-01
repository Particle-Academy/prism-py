"""OpenAI's ``x-ratelimit-*`` headers, read into quota buckets.

Two buckets, ``requests`` and ``tokens``, ENUMERATED rather than discovered —
which is what the reference does here and the opposite of what it does for
Anthropic. The difference is not an inconsistency to tidy up: OpenAI's names put
the bucket LAST (``x-ratelimit-limit-requests``), so a generic walk cannot tell
a bucket name from a field name without already knowing the field names.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone

from prism.providers.rate_limits import header_int, lowercased
from prism.value_objects.provider_rate_limit import ProviderRateLimit

__all__ = ["BUCKETS", "parse_rate_limits"]

BUCKETS = ("requests", "tokens")

#: One or more parts: ``20ms``, ``30s``, ``1m30s``, ``1h2m3.5s``. ASCII digits
#: only, and the whole value: anything else is reported as no known reset.
_DURATION = re.compile(r"(?:[0-9]+(?:[.][0-9]+)?(?:ms|h|m|s))+")
_PART = re.compile(r"([0-9]+(?:[.][0-9]+)?)(ms|h|m|s)")

#: Milliseconds.
_UNITS = {"ms": 1, "s": 1_000, "m": 60_000, "h": 3_600_000}


def parse_rate_limits(
    headers: Mapping[str, str],
    now: datetime | None = None,
) -> list[ProviderRateLimit]:
    """Read the two buckets OpenAI reports.

    ``now`` is injectable because a reset here is a DURATION and the value
    produced therefore depends on the clock. A parser that reads the clock
    itself cannot be pinned by a fixture, and a rate-limit reset is exactly the
    kind of value where the three languages would otherwise be compared while
    each held a different ``now``.
    """
    moment = now if now is not None else datetime.now(tz=timezone.utc)
    found = lowercased(headers)
    limits: list[ProviderRateLimit] = []

    for bucket in BUCKETS:
        limit = found.get(f"x-ratelimit-limit-{bucket}")
        remaining = found.get(f"x-ratelimit-remaining-{bucket}")

        # Both or neither. A bucket with a limit and no remaining tells a caller
        # nothing actionable, and reporting the missing half as zero would say
        # the quota is exhausted when nothing said so.
        if limit is None or remaining is None:
            continue

        limits.append(
            ProviderRateLimit(
                name=bucket,
                limit=header_int(limit),
                remaining=header_int(remaining),
                resets_at=_resets_at(found.get(f"x-ratelimit-reset-{bucket}"), moment),
            )
        )

    return limits


def _resets_at(value: str | None, now: datetime) -> datetime | None:
    """A duration from now, or ``None`` when the header says nothing usable.

    ``"0"`` has no unit and is treated as absent rather than as "resets
    immediately", matching the reference: a zero-second reset would have a
    caller retry straight back into the same limit. A time no date can hold is
    no known reset either: a header never costs the caller the response.
    """
    if value is None or _DURATION.fullmatch(value) is None:
        return None

    milliseconds = sum(float(number) * _UNITS[unit] for number, unit in _PART.findall(value))

    try:
        return now + timedelta(milliseconds=math.floor(milliseconds + 0.5))
    except (OverflowError, ValueError):
        return None
