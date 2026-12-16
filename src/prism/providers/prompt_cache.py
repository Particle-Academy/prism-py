"""Prompt-cache routing options for the providers that cache a prefix automatically.

A MODULE, not a package: a directory here would be read as another provider.

OpenAI and Mistral cache a request's prefix without breakpoints. What a caller
can add is a routing key, so requests sharing a prefix land where the prefix is
cached, and on OpenAI how long the entry is kept. Both are checked here and
refused before anything is sent, because a value the provider would refuse is a
400 that names the field only after the request has gone.
"""

from __future__ import annotations

from typing import Any

from prism.errors import ErrorCode, PrismError

__all__ = [
    "OPENAI_RETENTIONS",
    "PROMPT_CACHE_KEY_MAX",
    "mistral_prompt_cache",
    "openai_prompt_cache",
]

#: OpenAI documents a key of at most 64 characters; the reference holds Mistral to it too.
PROMPT_CACHE_KEY_MAX = 64

#: OpenAI's ``prompt_cache_retention`` values.
OPENAI_RETENTIONS = ("in_memory", "24h")


def _refuse(detail: str) -> PrismError:
    return PrismError(ErrorCode.INVALID_PROMPT_CACHE_OPTION, detail)


def _key(request: Any, limit: int | None) -> str | None:
    key = request.provider_option("prompt_cache_key")
    if key is None:
        return None
    if not isinstance(key, str) or not key:
        raise _refuse("prompt_cache_key must be a non-empty string.")
    if limit is not None and len(key) > limit:
        raise _refuse(f"prompt_cache_key must be at most {limit} characters.")
    return key


def openai_prompt_cache(request: Any) -> dict[str, Any]:
    """``prompt_cache_key`` and ``prompt_cache_retention``, the ones that are set."""
    retention = request.provider_option("prompt_cache_retention")
    if retention is not None and retention not in OPENAI_RETENTIONS:
        raise _refuse("prompt_cache_retention must be one of " + ", ".join(OPENAI_RETENTIONS) + ".")
    options = {
        "prompt_cache_key": _key(request, PROMPT_CACHE_KEY_MAX),
        "prompt_cache_retention": retention,
    }
    return {name: value for name, value in options.items() if value is not None}


def mistral_prompt_cache(request: Any) -> dict[str, Any]:
    """``prompt_cache_key``, when it is set: 1..64 characters, as the reference checks it."""
    key = _key(request, PROMPT_CACHE_KEY_MAX)
    return {} if key is None else {"prompt_cache_key": key}
