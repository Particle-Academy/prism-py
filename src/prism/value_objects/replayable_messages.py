"""The conversation as a provider that pairs by id alone can be sent it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = ["answered_call", "replayable_messages"]


def replayable_messages(messages: Sequence[Message]) -> list[Message]:
    """Replace unusable arguments on every tool call a later result answers.

    For Anthropic (``tool_use.id`` / ``tool_result.tool_use_id``), Mistral and
    OpenAI Chat Completions (``tool_calls[].id`` / ``tool_call_id``), none of
    which carries a result id on the wire, so a result id decides nothing here.
    OpenAI Responses pairs on ``call_id`` and decides for itself.

    A tool call whose arguments could not be parsed cannot go back as written,
    and a provider requires the call beside its result. Once a result answers
    the call on the wire, it is sent with no arguments. A call no result answers
    is left alone, so mapping it still fails with
    ``malformed_tool_call_arguments``.

    A result answers a call the way the provider pairs them: it belongs to the
    NEAREST assistant message before it holding a call with the id it names,
    and answers that call only when it is the one call there with that id.
    Several calls there sharing the id cannot be told apart on the wire, so it
    answers none. Ids repeating across turns (a server numbering each turn's
    calls from ``call_0``, or omitting ids) still pair turn by turn.
    """
    replayable = list(messages)
    # By identity: two equal calls are still two calls.
    answered: set[int] = set()

    for position, message in enumerate(messages):
        if not isinstance(message, ToolResultMessage):
            continue
        for result in message.tool_results:
            call = answered_call(messages, position, result)
            if call is not None:
                answered.add(id(call))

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


def answered_call(
    messages: Sequence[Message], position: int, result: ToolResult
) -> ToolCall | None:
    """The one call ``result`` (at ``position``) answers on an id-keyed wire, or ``None``."""
    for index in range(position - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, AssistantMessage):
            continue
        named = [call for call in message.tool_calls if call.id == result.tool_call_id]
        if not named:
            continue
        return named[0] if len(named) == 1 else None

    return None
