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
from collections.abc import Mapping
from typing import Any

from prism.errors import PrismError

__all__ = ["encode", "normalize"]


def normalize(value: Any, path: str = "$") -> Any:
    """Recursively rewrite ``value`` into a shape :func:`json.dumps` renders canonically.

    The only rewrite is the integral-float one; everything else is passed
    through so the caller's key order and explicit ``None``s survive.

    Containers must be plain: exactly a ``dict``, ``list`` or ``tuple``. A
    subclass or another mapping could write data other than what the checks
    before the encoder read, so it is refused. An object with a ``to_dict()``
    is encoded from the plain data that returns.

    :raises PrismError: ``canonical_json_unencodable`` (also a ``TypeError``)
        for a value that is not plain JSON data.
    """
    if value is None or isinstance(value, (str, bool, int)):
        # bool before int on purpose: bool is a subclass of int in Python and
        # must keep rendering as true/false.
        return value

    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return value

    # Plain loops: before Python 3.12 a comprehension is a stack frame of its
    # own, which halves the nesting that can be encoded.
    if type(value) is dict:
        mapped: dict[Any, Any] = {}
        for key, item in value.items():
            mapped[key] = normalize(item, f"{path}.{key}")
        return mapped

    if type(value) is list or type(value) is tuple:
        items: list[Any] = []
        for index, item in enumerate(value):
            items.append(normalize(item, f"{path}[{index}]"))
        return items

    if isinstance(value, (dict, list, tuple, Mapping)):
        raise PrismError.canonical_json_unencodable(path)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        written = to_dict()
        if type(written) is not dict:
            raise PrismError.canonical_json_unencodable(path)
        return normalize(written, path)

    raise PrismError.canonical_json_unencodable(path)


def encode(value: Any) -> str:
    """Encode ``value`` as a canonical JSON string."""
    return json.dumps(
        normalize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
        allow_nan=False,
    )
