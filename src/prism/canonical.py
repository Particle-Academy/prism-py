"""Canonical JSON encoding.

Every byte a port puts on the wire has to match the reference's bytes, so the
encoder is part of the contract rather than an implementation detail. The rules,
and why each one is here:

* **UTF-8, no insignificant whitespace.** ``separators=(",", ":")``.
* **Forward slashes are not escaped, non-ASCII is not escaped.** PHP escapes
  both by default and Python escapes non-ASCII by default, so both sides have to
  configure their encoder rather than accept its defaults (case ``trq-0023``).
* **Object keys keep insertion order.** Never sorted. The reference builds its
  payloads key by key and the order is observable in the goldens.
* **Integral floats render without a fraction.** PHP and JavaScript render the
  float ``1.0`` as ``1``; Python's :mod:`json` renders ``1.0``. Same JSON number,
  different bytes. This module normalises integral floats to ints so the wire
  bytes agree (case ``trq-0025``, which the corpus marks skipped for Python so
  the divergence stays visible there rather than hidden in here).
* **``None`` is a real JSON ``null``.** It is never dropped. Several cases
  require an explicit null in the output — ``max_output_tokens`` is always
  present and is usually null — so "set to None" and "never set" have to be
  different states in the caller, not in the encoder.
"""

from __future__ import annotations

import json
import math
from typing import Any

__all__ = ["encode", "normalize", "same_value"]

#: Above it, two different whole numbers can be one float.
_LARGEST_CERTAIN = 9007199254740991


def normalize(value: Any) -> Any:
    """Recursively rewrite ``value`` into a shape :func:`json.dumps` renders canonically.

    The only rewrite is the integral-float one; everything else is passed
    through so the caller's key order and explicit ``None``s survive.
    """
    return _rewritten(value, math.inf)


def _rewritten(value: Any, largest: float) -> Any:
    """:func:`normalize`, for floats up to ``largest``, either sign."""
    if value is None or isinstance(value, (str, bool, int)):
        # bool before int on purpose: bool is a subclass of int in Python and
        # must keep rendering as true/false.
        return value

    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and abs(value) <= largest:
            return int(value)
        return value

    # Plain loops: before Python 3.12 a comprehension is a stack frame of its
    # own, which halves the nesting that can be encoded.
    if isinstance(value, dict):
        mapped: dict[Any, Any] = {}
        for key, item in value.items():
            mapped[key] = _rewritten(item, largest)
        return mapped

    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            items.append(_rewritten(item, largest))
        return items

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _rewritten(to_dict(), largest)

    raise TypeError(f"{type(value).__name__} is not JSON encodable")


def encode(value: Any) -> str:
    """Encode ``value`` as a canonical JSON string."""
    return json.dumps(
        normalize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
        allow_nan=False,
    )


def same_value(left: Any, right: Any) -> bool:
    """Whether two values are the same JSON value, object keys in any order.

    List order counts and ``True`` is not ``1``. ``1.0`` is ``1``, but only up to
    9007199254740991, either sign: a larger float may stand for more than one whole
    number, so it is equal to a float alone. A value that cannot be encoded raises,
    as :func:`encode` does.
    """
    return comparable(left, False) == comparable(right, False) or comparable(left) == comparable(
        right
    )


def comparable(value: Any, sort_keys: bool = True) -> str:
    """``value`` as text for comparing only, never for a request body."""
    return json.dumps(
        _rewritten(value, _LARGEST_CERTAIN),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=sort_keys,
        allow_nan=False,
    )
