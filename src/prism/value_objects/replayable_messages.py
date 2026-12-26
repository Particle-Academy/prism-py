"""The conversation as a provider can be sent it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = ["replayable_messages", "without_empty_calls"]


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


def without_empty_calls(messages: Sequence[Message], *, text_only: bool = False) -> list[Message]:
    """Leave out each tool call without a name and arguments, and its results.

    Such a call names no tool, so nothing can run or answer it. One that shares
    an id with another call, also one in the provider's own items, or with a
    result that names a tool, stays. When a result would be left without its
    call, or a call without its result, nothing is left out. A message that held
    nothing else goes.

    ``text_only`` is for a provider that is sent no ``additional_content``.
    A stored turn whose ``tool_calls`` are ``None`` has no calls.
    """
    messages = [
        replace(message, tool_calls=[])
        if isinstance(message, AssistantMessage) and message.tool_calls is None
        else message
        for message in messages
    ]
    items = [item for message in messages for item in _items(message)]
    taken = {key for item in items if not _is_empty(item) for key in _ids(item)}
    if not text_only:
        taken.update(key for message in messages for key in _own_call_ids(message))
    empty = [_ids(item) for item in items if isinstance(item, ToolCall) and _is_empty(item)]
    gone = {key for ids in empty if not ids & taken for key in ids}
    results = [item for item in items if isinstance(item, ToolResult) and _ids(item) & gone]
    free = gone - {key for ids in empty if ids & taken for key in ids}
    if not gone or not all(_is_empty(result) and _ids(result) <= free for result in results):
        return list(messages)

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
    """Replace unusable arguments on every tool call a later result answers.

    For Anthropic (``tool_use.id`` / ``tool_result.tool_use_id``), which carries
    no result id on the wire, so a result id decides nothing here. OpenAI
    Responses, OpenAI Chat Completions and Mistral decide for themselves.

    A tool call whose arguments could not be parsed cannot go back as written,
    and a provider requires the call beside its result. Once a result answers
    the call on the wire, it is mapped with no arguments, whatever the result
    says. A call no result answers is left alone, so mapping it still fails with
    ``malformed_tool_call_arguments``.

    A result answers a call the way the provider pairs them: it belongs to the
    NEAREST assistant message before it holding a call with the id it names,
    and answers that call only when it is the one call there with that id.
    Several calls there sharing the id cannot be told apart on the wire, so it
    answers none. Ids repeating across turns (a server numbering each turn's
    calls from ``call_0``, or omitting ids) still pair turn by turn.

    Empty calls are left out first (:func:`without_empty_calls`). A mapper that
    reads the result beside its own messages leaves them out before that, so
    both have the same places.
    """
    messages = without_empty_calls(messages, text_only=text_only)
    replayable = list(messages)
    # By identity: two equal calls are still two calls.
    answered: set[int] = set()

    # For each id, the one call holding it in the nearest assistant message that
    # does, or None when several there do.
    nearest: dict[str, ToolCall | None] = {}

    for message in messages:
        if isinstance(message, AssistantMessage):
            here: dict[str, ToolCall | None] = {}
            for call in message.tool_calls:
                here[call.id] = None if call.id in here else call
            nearest.update(here)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                held = nearest.get(result.tool_call_id)
                if held is not None:
                    answered.add(id(held))

    if not answered:
        return replayable

    for index, message in enumerate(replayable):
        if not isinstance(message, AssistantMessage):
            continue
        calls = [
            call.without_malformed_arguments() if id(call) in answered else call
            for call in message.tool_calls
        ]
        if any(new is not old for new, old in zip(calls, message.tool_calls, strict=True)):
            replayable[index] = replace(message, tool_calls=calls)

    return replayable
