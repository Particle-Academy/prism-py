"""Reference replay and fallback rules without interpreting signed content."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from prism.providers.replay_guards import is_printable_ascii, wire_key


def thinking_blocks(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    fallback = max(
        (i for i, block in enumerate(blocks) if block.get("type") == "fallback"), default=-1
    )
    return [
        dict(block)
        for block in blocks[fallback + 1 :]
        if block.get("type") in ("thinking", "redacted_thinking")
    ]


def _result_ids(blocks: Sequence[Mapping[str, Any]]) -> list[Any]:
    return [
        block["tool_use_id"]
        for block in blocks
        if str(block.get("type", "")).endswith("_tool_result")
        and block.get("tool_use_id") is not None
    ]


def response_content_blocks(
    blocks: Sequence[Mapping[str, Any]], keep_server_tool_use: bool = False
) -> list[dict[str, Any]]:
    """The blocks a reply is stored with, for replay.

    A reply holding a ``fallback`` block keeps each ``tool_use`` after the last
    one where it arrived, so a replay can place the serving model's calls. A
    ``tool_use`` before it belongs to the model that declined the turn and is
    never stored. Any other reply is stored without its ``tool_use`` blocks:
    its calls are its tool calls.
    """
    answered = _result_ids(blocks)
    fallback = max(
        (i for i, block in enumerate(blocks) if block.get("type") == "fallback"), default=-1
    )
    return [
        dict(block)
        for index, block in enumerate(blocks)
        if (block.get("type") != "tool_use" or -1 < fallback < index)
        and (
            keep_server_tool_use
            or block.get("type") not in ("server_tool_use", "mcp_tool_use")
            or block.get("id") in answered
        )
    ]


def has_fallback(blocks: Sequence[Any]) -> bool:
    """Whether stored blocks hold a ``fallback`` block: the reply switched models."""
    return any(isinstance(block, Mapping) and block.get("type") == "fallback" for block in blocks)


def after_last_fallback(blocks: Sequence[Any]) -> list[Any]:
    """The blocks after the last ``fallback`` block: the serving model's turn."""
    fallback = max(
        (
            i
            for i, block in enumerate(blocks)
            if isinstance(block, Mapping) and block.get("type") == "fallback"
        ),
        default=-1,
    )
    return list(blocks[fallback + 1 :])


def dropped_before_fallback(blocks: Sequence[Mapping[str, Any]]) -> set[int]:
    """The positions of the blocks the fallback echo rules drop.

    Before the last ``fallback`` block: thinking, redacted thinking, connector
    text, client tool_use, and a server_tool_use no result of the turn
    answers. They belong to a model that declined the turn, and are never
    sent.
    """
    fallback = max(
        (i for i, block in enumerate(blocks) if block.get("type") == "fallback"), default=-1
    )
    answered = _result_ids(blocks)
    return {
        index
        for index, block in enumerate(blocks)
        if index < fallback
        and (
            block.get("type") in ("thinking", "redacted_thinking", "connector_text", "tool_use")
            or (block.get("type") == "server_tool_use" and block.get("id") not in answered)
        )
    }


#: The block types Anthropic documents for an assistant turn (Messages API and its
#: beta, read 2026-12-19), and ``connector_text``, which the reference replays.
_DOCUMENTED = frozenset(
    {
        "text",
        "thinking",
        "redacted_thinking",
        "tool_use",
        "server_tool_use",
        "web_search_tool_result",
        "web_fetch_tool_result",
        "advisor_tool_result",
        "code_execution_tool_result",
        "bash_code_execution_tool_result",
        "text_editor_code_execution_tool_result",
        "tool_search_tool_result",
        "mcp_tool_use",
        "mcp_tool_result",
        "mcp_tool_listing",
        "container_upload",
        "compaction",
        "fallback",
        "connector_text",
    }
)
_NAMES_A_TOOL = ("tooluse", "toolresult", "toolcall", "functioncall")


def could_hold_a_call(block: Mapping[str, Any]) -> bool:
    """Whether a block of a kind not documented here could hold a client's call or
    result, at any depth: a ``tool_use_id``; an ``id`` beside a ``name`` or an
    ``input``; a ``type`` that names a tool use, call or result; or a key or a type
    outside printable ASCII, which nothing here can read. Such a kind may be
    documented later: any other block of one goes back as it came."""
    if block.get("type") in _DOCUMENTED:
        return False
    # No recursion: a stored block can be nested deeper than Python calls go.
    still: list[Any] = [block]
    while still:
        value = still.pop()
        if isinstance(value, list):
            still.extend(value)
        elif isinstance(value, Mapping):
            if _names_a_call(value):
                return True
            still.extend(value.values())
    return False


def _names_a_call(value: Mapping[Any, Any]) -> bool:
    keys = {wire_key(key).lower() for key in value}
    kinds = [v for k, v in value.items() if wire_key(k).lower() == "type" and isinstance(v, str)]
    if not all(is_printable_ascii(text) for text in (*map(wire_key, value), *kinds)):
        return True
    folded = ["".join(c for c in kind.lower() if c.isalnum()) for kind in kinds]
    if any(name in kind for kind in folded for name in _NAMES_A_TOOL):
        return True
    return "tool_use_id" in keys or ("id" in keys and bool(keys & {"name", "input"}))


def _is_provider_run(block: Mapping[str, Any]) -> bool:
    kind = block.get("type")
    return isinstance(kind, str) and kind != "tool_use" and kind.endswith("_tool_use")


def replay_content_blocks(stored: Sequence[Any]) -> list[dict[str, Any]]:
    # Only objects are blocks; anything else is left out, as prism-ts does.
    blocks = [block for block in stored if isinstance(block, Mapping)]
    dropped = dropped_before_fallback(blocks)
    replayed = []
    for index, block in enumerate(blocks):
        if index in dropped:
            continue
        normalized = dict(block)
        # A tool the provider runs is sent with an object as input: "" is none too.
        empty = normalized.get("input") == "" and _is_provider_run(block)
        if normalized.get("input") == [] or empty:
            normalized["input"] = {}
        replayed.append(normalized)
    return replayed
