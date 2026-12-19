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
    before the encoder read, so it is refused, as is a key that is not text.
    Only the package's own value types (see :func:`_own_types`) encode through
    their ``to_dict()``, matched by exact type, so a caller's subclass is
    refused even when it overrides nothing; and only when ``to_dict()`` returns
    a plain ``dict``, which is then encoded under these same rules. Each such
    value is written once per call, so one that appears twice is encoded the
    same both times.

    :raises PrismError: ``canonical_json_unencodable`` (also a ``TypeError``)
        for a value that is not plain JSON data.
    """
    return _normalize(value, path, {})


def _normalize(value: Any, path: str, written: dict[int, tuple[Any, Any]]) -> Any:
    """:func:`normalize`, with what each of the package's own values wrote so far."""
    if value is None or isinstance(value, (str, bool, int)):
        # bool before int on purpose: bool is a subclass of int in Python and
        # must keep rendering as true/false. A caller's subclass is read as the
        # text or number it holds, through the base type, so none of its own
        # methods run here.
        if value is None or type(value) in (str, bool, int):
            return value
        if isinstance(value, str):
            return str.__str__(value)
        return int.__int__(value)

    if isinstance(value, float):
        number = float.__float__(value)
        if math.isfinite(number) and number.is_integer():
            return int(number)
        return number

    # Plain loops: before Python 3.12 a comprehension is a stack frame of its
    # own, which halves the nesting that can be encoded.
    if type(value) is dict:
        mapped: dict[Any, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PrismError.canonical_json_unencodable(path)
            text = str.__str__(key)
            if text in mapped:
                # Two keys holding the same text could not both be read back.
                raise PrismError.canonical_json_unencodable(path)
            mapped[text] = _normalize(item, f"{path}.{text}", written)
        return mapped

    if type(value) is list or type(value) is tuple:
        items: list[Any] = []
        for index, item in enumerate(value):
            items.append(_normalize(item, f"{path}[{index}]", written))
        return items

    if isinstance(value, (dict, list, tuple, Mapping)):
        raise PrismError.canonical_json_unencodable(path)

    if type(value) in _own_types():
        # Held with the value itself, so its id is not reused while this runs.
        seen = written.get(id(value))
        if seen is not None:
            return seen[1]
        try:
            data = value.to_dict()
        except Exception as error:  # any failure is a refusal, never a raw error
            raise PrismError.canonical_json_unencodable(path) from error
        # Exactly a plain dict, so never the object itself or another self-writing one.
        if type(data) is not dict:
            raise PrismError.canonical_json_unencodable(path)
        result = _normalize(data, path, written)
        written[id(value)] = (value, result)
        return result

    raise PrismError.canonical_json_unencodable(path)


_OWN_TYPES: frozenset[type] | None = None


def _own_types() -> frozenset[type]:
    """The package's own value types that encode through their ``to_dict()``.

    An explicit list of exact types, every one named: an object from anywhere
    else that writes itself is refused, and so is a subclass of any type here
    that the package does not itself define.
    """
    global _OWN_TYPES
    if _OWN_TYPES is None:
        from prism.schema import (
            ArraySchema,
            BooleanSchema,
            EnumSchema,
            NumberSchema,
            ObjectSchema,
            Schema,
            StringSchema,
        )
        from prism.value_objects.generated_audio import GeneratedAudio
        from prism.value_objects.generated_image import GeneratedImage
        from prism.value_objects.media import Text
        from prism.value_objects.media_file import Audio, Document, Image, Media, Video
        from prism.value_objects.provider_tool import ProviderTool
        from prism.value_objects.tool_call import ToolCall
        from prism.value_objects.tool_result import ToolResult

        _OWN_TYPES = frozenset(
            {
                Schema,
                StringSchema,
                NumberSchema,
                BooleanSchema,
                ObjectSchema,
                ArraySchema,
                EnumSchema,
                Text,
                Media,
                Image,
                Audio,
                Video,
                Document,
                GeneratedImage,
                GeneratedAudio,
                ProviderTool,
                ToolCall,
                ToolResult,
            }
        )
    return _OWN_TYPES


def encode(value: Any) -> str:
    """Encode ``value`` as a canonical JSON string."""
    return json.dumps(
        normalize(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
        allow_nan=False,
    )
