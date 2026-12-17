"""Provider tools are sent as asked, or not at all.

A MODULE, not a package: a directory here would be read as another provider.
particle-academy/prism's ``ProviderTools`` support class, code and message alike.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from prism.errors import ErrorCode, PrismError
from prism.value_objects.provider_tool import ProviderTool

__all__ = ["provider_tool_options", "refuse_provider_tools"]


def refuse_provider_tools(provider_tools: Sequence[ProviderTool], provider: str) -> None:
    """Refuse a request carrying provider tools for a map with no mapping for them.

    Without them it would be a different request from the one asked for. The
    message names the provider, never a tool.

    :raises PrismError: ``provider_tools_unsupported``
    """
    if provider_tools:
        raise PrismError(
            ErrorCode.PROVIDER_TOOLS_UNSUPPORTED,
            f"{provider} has no mapping for provider tools, so the request was not sent.",
        )


def provider_tool_options(tool: ProviderTool, reserved: Sequence[str]) -> dict[str, Any]:
    """A provider tool's options, refused when one names a key the tool's own fields set.

    Spread after them, it would replace the declared ``type`` or ``name``. Only
    the keys themselves, as the reference checks them: keys are case-sensitive
    on the wire, so ``Type`` sets nothing the tool declares.

    :raises PrismError: ``reserved_provider_tool_option``
    """
    for key in reserved:
        if key in tool.options:
            raise PrismError(
                ErrorCode.RESERVED_PROVIDER_TOOL_OPTION,
                f"A provider tool option may not set `{key}`; set it on the provider tool itself.",
            )
    return tool.options
