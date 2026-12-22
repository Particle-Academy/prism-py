"""The conversation as a provider can be sent it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = ["replayable_messages"]


def _items(message: Message) -> list[Any]:
    """The tool calls of an assistant message, or the results of any other."""
    calls = isinstance(message, AssistantMessage)
    held = getattr(message, "tool_calls" if calls else "tool_results", None)
    kind = ToolCall if calls else ToolResult
    return [item for item in held if isinstance(item, kind)] if isinstance(held, list) else []


def _ids(item: ToolCall | ToolResult) -> set[str]:
    """Its id, where a missing one is an empty one, and its result id if it has one.

    As ``repr``, since a stored id may be a value that cannot be a key.
    """
    prefix = "" if isinstance(item, ToolCall) else "tool_call_"
    own, second = (getattr(item, prefix + name, None) for name in ("id", "result_id"))
    return {repr("" if own is None else own)} | ({repr(second)} if second else set())


def _is_empty(item: ToolCall | ToolResult) -> bool:
    """A result without a tool name, or a call without a name and arguments.

    An empty list and unreadable text are arguments.
    """
    if isinstance(item, ToolResult):
        return not getattr(item, "tool_name", None)
    arguments = getattr(item, "arguments", None)
    return not getattr(item, "name", None) and arguments in (None, "", "{}", {})


def _own_call_ids(message: Message) -> set[str]:
    """The ids of the calls in the provider's own items, which are sent as they are stored."""
    content = getattr(message, "additional_content", None)
    found = (
        [content.get(key) for key in ("output_items", "content_blocks")]
        if isinstance(content, dict)
        else []
    )
    items = [
        item for held in found if isinstance(held, list) for item in held if isinstance(item, dict)
    ]
    calls = [item for item in items if item.get("type") in ("function_call", "tool_use")]
    return {repr(call.get(key) or "") for call in calls for key in ("id", "call_id") if key in call}


def _without_empty_calls(messages: list[Message], text_only: bool) -> list[Message]:
    """Leave out each tool call without a name and arguments, and its results.

    Such a call names no tool, so nothing can run or answer it. One that shares
    an id with another call, also one in the provider's own items, or with a
    result that names a tool, stays. When a result would be left without its
    call, or a call without its result, nothing is left out. A message that held
    nothing else goes.
    """
    items = [item for message in messages for item in _items(message)]
    taken = {key for item in items if not _is_empty(item) for key in _ids(item)}
    if not text_only:
        taken.update(key for message in messages for key in _own_call_ids(message))
    empty = [_ids(item) for item in items if isinstance(item, ToolCall) and _is_empty(item)]
    gone = {key for ids in empty if not ids & taken for key in ids}
    results = [item for item in items if isinstance(item, ToolResult) and _ids(item) & gone]
    free = gone - {key for ids in empty if ids & taken for key in ids}
    if not gone or not all(_is_empty(result) and _ids(result) <= free for result in results):
        return messages

    kept: list[Message] = []
    for message in messages:
        out = {id(item) for item in _items(message) if _is_empty(item) and _ids(item) <= gone}
        if out:
            field = "tool_calls" if isinstance(message, AssistantMessage) else "tool_results"
            left = [item for item in getattr(message, field) if id(item) not in out]
            more = getattr(message, "additional_content", None) and not text_only
            if not (left or more or getattr(message, "content", None)):
                continue
            message = replace(message, **{field: left})  # type: ignore[type-var]
        kept.append(message)
    return kept


def replayable_messages(messages: Sequence[Message], *, text_only: bool = False) -> list[Message]:
    """Replace unusable arguments on every tool call a later message answered.

    A tool call whose arguments could not be parsed cannot go back as written,
    and a provider requires the call beside its result. Once answered, the error
    is on record and the call is sent with no arguments. A call nobody answered
    is left alone, so that mapping it still fails with
    ``malformed_tool_call_arguments``.

    ``text_only`` is for a provider that is sent no ``additional_content``.
    """
    replayable = _without_empty_calls(list(messages), text_only)
    answered: set[str] = set()

    for index in range(len(replayable) - 1, -1, -1):
        message = replayable[index]

        if isinstance(message, ToolResultMessage):
            answered.update(result.tool_call_id for result in message.tool_results)
            continue

        if not isinstance(message, AssistantMessage) or not answered:
            continue

        calls = [
            call.without_malformed_arguments() if call.id in answered else call
            for call in message.tool_calls
        ]

        if any(new is not old for new, old in zip(calls, message.tool_calls, strict=True)):
            replayable[index] = replace(message, tool_calls=calls)

    return replayable
