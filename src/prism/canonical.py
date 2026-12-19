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

__all__ = ["encode", "is_json_native", "json_form", "normalize"]


def is_json_native(value: Any) -> bool:
    """Whether :mod:`json` writes ``value`` as it is: no resolving left to do.

    ``None``, ``str``, ``bool``, ``int``, ``float``, ``dict``, ``list`` and
    ``tuple``, subclasses included, as :func:`normalize` takes them.
    """
    return value is None or isinstance(value, (str, bool, int, float, dict, list, tuple))


def json_form(value: Any) -> Any:
    """One step of resolving ``value`` for JSON: its ``to_dict()`` result.

    THE resolver. :func:`normalize` reads it, and so does the walk that takes
    ``cache_control`` out of tool output (``prism.cache_marks``), so the two
    cannot come to resolve an object differently: what the walk checks is what
    is sent. Only for a value :func:`is_json_native` does not take; anything
    without a callable ``to_dict`` is refused here, as JSON cannot write it.

    :raises TypeError: ``value`` is not JSON encodable.
    """
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    raise TypeError(f"{type(value).__name__} is not JSON encodable")


def normalize(value: Any) -> Any:
    """Recursively rewrite ``value`` into a shape :func:`json.dumps` renders canonically.

    The only rewrite is the integral-float one; everything else is passed
    through so the caller's key order and explicit ``None``s survive. An
    object is sent as :func:`json_form` resolves it.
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
    if isinstance(value, dict):
        mapped: dict[Any, Any] = {}
        for key, item in value.items():
            mapped[key] = normalize(item)
        return mapped

    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            items.append(normalize(item))
        return items

    return normalize(json_form(value))


def encode(value: Any) -> str:
    """Encode ``value`` as a canonical JSON string."""
    return json.dumps(
        normalize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
        allow_nan=False,
    )
