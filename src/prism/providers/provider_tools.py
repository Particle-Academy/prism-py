"""Provider tools on the wire, or a refusal: a declared one is never dropped.

A MODULE, not a package: a directory here would be read as another provider.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from prism.cache_marks import quoted_for_message
from prism.errors import ErrorCode, PrismError
from prism.value_objects.provider_tool import ProviderTool

__all__ = [
    "PROVIDER_TOOL_RESERVED_OPTION",
    "anthropic_provider_tools",
    "refuse_provider_tools",
]

#: The code refusing an option that would set a provider tool's declared
#: ``type`` or ``name``. One constant, so it can follow the reference's.
PROVIDER_TOOL_RESERVED_OPTION = "provider_tool_reserved_option"

#: The declared keys an option may not set, matched with A-Z lower-cased, as
#: stored content keys are matched (message_guards): a decoder that reads keys
#: without regard to case reads ``Type`` as ``type``.
_DECLARED_KEYS = frozenset({"type", "name"})
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def refuse_provider_tools(provider_tools: Sequence[ProviderTool], provider: str) -> None:
    """Refuse a request declaring provider tools on a map that has no mapping for them.

    :raises PrismError: ``provider_tools_unsupported``; shows the first tool's
        type, at most 128 characters, escaped.
    """
    if not provider_tools:
        return
    raise PrismError(
        ErrorCode.PROVIDER_TOOLS_UNSUPPORTED,
        f"The provider tool {quoted_for_message(provider_tools[0].type)} cannot be sent to "
        f"{provider}, which takes no provider tools, so nothing was sent.",
    )


def anthropic_provider_tools(provider_tools: Sequence[ProviderTool]) -> list[dict[str, Any]]:
    """Anthropic's provider tools: ``{type, name, ...options}``, as the reference sends them.

    An option naming ``type`` or ``name`` (in any A-Z case) would set a value
    the tool declares, and is refused rather than sent or reordered.

    :raises PrismError: ``provider_tool_reserved_option``
    """
    mapped: list[dict[str, Any]] = []
    for tool in provider_tools:
        if any(
            isinstance(key, str) and key.translate(_ASCII_LOWER) in _DECLARED_KEYS
            for key in tool.options
        ):
            raise PrismError(
                PROVIDER_TOOL_RESERVED_OPTION,
                f"The provider tool {quoted_for_message(tool.type)} has an option that would set "
                "its declared type or name, so nothing was sent.",
            )
        mapped.append({"type": tool.type, "name": tool.name, **tool.options})
    return mapped
