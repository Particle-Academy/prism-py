"""Mapping between Prism's value objects and Anthropic's Messages wire shapes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from prism import canonical
from prism._php import data_get, where_not_null
from prism.enums import FinishReason, ToolChoice
from prism.errors import PrismError
from prism.providers.anthropic.replay import (
    after_last_fallback,
    could_hold_a_call,
    dropped_before_fallback,
    has_fallback,
    replay_content_blocks,
)
from prism.providers.message_guards import refuse_non_system_prompts
from prism.providers.replay_guards import (
    close_received_calls,
    is_empty_id,
    is_well_formed_id,
    received_call_ids,
    received_tool_name,
    refuse_ambiguous_stored_content,
    refuse_calls_sharing_an_id,
    refuse_invalid_tool_call_ids,
    refuse_invalid_tool_names,
    refuse_reserved_message_attributes,
    refuse_unclear_keys,
    with_results_of_approved_calls,
)
from prism.providers.reused_call_ids import ReusedCallIds
from prism.tool import Tool
from prism.value_objects import ToolCall, ToolResult
from prism.value_objects.media_file import Document, Image
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.replayable_messages import replayable_messages, without_empty_calls

__all__ = [
    "map_finish_reason",
    "map_messages",
    "map_system",
    "map_tool_calls",
    "map_tool_choice",
    "map_tools",
    "refuse_tool_uses_sharing_an_id",
    "refuse_unclear_block",
    "with_call_ids",
]

_FINISH_REASONS = {
    # Both mean the model chose to stop. The distinction is about HOW, which the
    # raw payload still carries for anyone who needs it.
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "pause_turn": FinishReason.PAUSE,
    "refusal": FinishReason.REFUSAL,
}


def map_finish_reason(data: Mapping[str, Any]) -> FinishReason:
    """Map ``stop_reason`` onto the shared enum.

    An unrecognised reason becomes ``UNKNOWN`` rather than ``STOP``. Guessing
    ``STOP`` would present a truncated or refused generation as a complete one.
    """
    reason = data_get(data, "stop_reason")
    if not isinstance(reason, str):
        return FinishReason.UNKNOWN
    return _FINISH_REASONS.get(reason, FinishReason.UNKNOWN)


def map_system(system_prompts: Sequence[SystemMessage]) -> str | None:
    """The top-level ``system`` field, or ``None`` when there is nothing to say.

    Several prompts join with a blank line between them. Anthropic accepts an
    array of blocks here too, but a joined string is what the reference sends
    and the bytes are the contract.

    :raises PrismError: ``unknown_message_type`` for anything but a system
        message among the prompts.
    """
    refuse_non_system_prompts(system_prompts)
    parts = [prompt.content for prompt in system_prompts if prompt.content]

    return "\n\n".join(parts) if parts else None


def map_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Map messages onto Anthropic's ``messages`` array.

    Four things differ from the Responses API and each is easy to get subtly
    wrong:

    1. System prompts are NOT messages. They are a top-level field, which is why
       :func:`map_system` exists separately.
    2. Tool calls stay ATTACHED to the assistant turn as ``tool_use`` blocks.
    3. A tool result is a USER turn keyed by ``tool_use_id`` — the id of the
       CALL, the opposite of the Responses API which keys on the result id.
    4. Turns must alternate, so consecutive tool results travel as blocks inside
       ONE user turn rather than as several user turns, directly after the calls
       they answer.

    The request built is then checked as Anthropic will pair it: no two
    ``tool_use`` blocks and no two ``tool_result`` blocks share an id, unless a
    server used it again after a step that was answered, and only the one call and
    result of the conversation without an id go out without one
    (:class:`ReusedCallIds`). A
    ``tool_use`` sent with input ``{}`` in place of input that could not be
    sent is answered by a ``tool_result`` naming its id in a later user turn.

    :raises PrismError: ``unknown_message_type``, ``reserved_message_attribute``,
        ``invalid_tool_call_id``, ``unreplayable_stored_content``,
        ``duplicate_tool_call_id``, ``malformed_tool_call_arguments``,
        ``unresolved_tool_result``
    """
    messages = with_results_of_approved_calls(without_empty_calls(messages))
    refuse_reserved_message_attributes(messages)
    reused = ReusedCallIds(messages, "id", lone_empty_id=True)
    messages = reused.messages
    refuse_invalid_tool_call_ids(messages, "id")
    _refuse_empty_stored_ids(messages)
    messages = _with_results_beside_their_calls(messages)
    # A stored turn that switched models and holds a call it cannot place is
    # refused whatever answers it: before any result is paired.
    for message in messages:
        if isinstance(message, AssistantMessage):
            stored = message.additional_content.get("content_blocks")
            if isinstance(stored, list):
                _refuse_unplaced_calls_of_a_switched_turn(stored, message.tool_calls)
    # Checked again on the request built; here first, so that a result that
    # answers no call sent before it is refused before any call is mapped, and
    # so before a call whose arguments could not be parsed.
    _refuse_results_before_their_call(messages)
    items: list[dict[str, Any]] = []
    # Every tool_use sent with input {} in place of input that could not be
    # sent, keyed by the block's identity, with the call it stands in for.
    stand_ins: dict[int, tuple[dict[str, Any], ToolCall]] = {}
    unheld: list[tuple[dict[str, Any], bool]] = []

    for index, message in enumerate(replayable_messages(messages)):
        if isinstance(message, SystemMessage):
            # Reaching here means a system message was passed as a MESSAGE.
            # Anthropic has no system role, and silently demoting it to a user
            # turn would change what the model was told.
            raise PrismError.unknown_message_type(
                "a system message in the message list; pass it as a system prompt"
            )

        if isinstance(message, UserMessage):
            items.append(
                {
                    "role": "user",
                    # Text leads, then images, then documents -- the reference's
                    # order.
                    "content": [
                        {"type": "text", "text": message.text()},
                        *(_map_image(image) for image in message.images()),
                        *(_map_document(document) for document in message.documents()),
                    ],
                    **message.additional_attributes,
                }
            )
        elif isinstance(message, AssistantMessage):
            source = messages[index]
            sources = source.tool_calls if isinstance(source, AssistantMessage) else []
            _append_assistant(message, items, sources, stand_ins, unheld)
        elif isinstance(message, ToolResultMessage):
            _append_tool_results(message, items)
        else:
            raise PrismError.unknown_message_type(type(message).__name__)

    _refuse_duplicate_ids(items)
    # A result that answers no call of its step is refused before a call
    # whose arguments could not be parsed: that refusal is the last.
    _refuse_results_outside_their_step(items)
    _refuse_unanswered_unheld_tool_uses(items, unheld)
    _refuse_unanswered_stand_ins(items, stand_ins)
    _refuse_results_answering_no_earlier_call(items)
    _refuse_provider_run_inputs_not_objects(items)

    return reused.restore(items)


def _with_results_beside_their_calls(messages: Sequence[Message]) -> list[Message]:
    """The messages, each result that stands after a user message moved to its call's results.

    Anthropic reads a tool result only in the turn directly after its call. A
    result moves only across user messages, which keep their text and order, never
    past an assistant message, and only when it is the one result of the one call
    with its id. Any other stays where it is, and is refused.
    """
    calls = Counter(
        call.id
        for each in messages
        if isinstance(each, AssistantMessage)
        for call in each.tool_calls
    )
    given = Counter(
        result.tool_call_id
        for each in messages
        if isinstance(each, ToolResultMessage)
        for result in each.tool_results
    )
    out: list[Message] = []
    # The calls of the turn before, and the place after it and its results.
    asked: set[str] = set()
    beside = 0
    for message in messages:
        if isinstance(message, AssistantMessage):
            asked, beside = {call.id for call in message.tool_calls}, len(out) + 1
        elif isinstance(message, ToolResultMessage) and beside == len(out):
            beside += 1
        elif isinstance(message, ToolResultMessage):
            apart: list[ToolResult] = []
            rest: list[ToolResult] = []
            for result in message.tool_results:
                own = result.tool_call_id
                alone = own in asked and calls[own] == given[own] == 1
                (apart if alone else rest).append(result)
            if apart:
                out.insert(beside, replace(message, tool_results=apart))
                beside += 1
                if not rest:
                    continue
                message = replace(message, tool_results=rest)
        out.append(message)
    return out


def _refuse_results_before_their_call(messages: Sequence[Message]) -> None:
    """Every tool result names a call, or a stored tool_use, of a message before it.

    :raises PrismError: ``unresolved_tool_result``
    """
    sent: set[str] = set()
    for message in messages:
        if isinstance(message, AssistantMessage):
            sent.update(call.id for call in message.tool_calls)
            stored = message.additional_content.get("content_blocks")
            if isinstance(stored, list):
                sent.update(
                    block["id"]
                    for block in stored
                    if isinstance(block, Mapping) and isinstance(block.get("id"), str)
                )
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                if result.tool_call_id not in sent:
                    raise PrismError.unresolved_tool_result()


def _refuse_provider_run_inputs_not_objects(items: Sequence[Mapping[str, Any]]) -> None:
    """A stored block of a tool the provider runs goes with the object input it stored.

    Input that is not an object would go as arguments the model never gave.

    :raises PrismError: ``malformed_tool_call_arguments``
    """
    for item in items:
        for block in _blocks_of(item):
            kind = block.get("type")
            if (
                isinstance(kind, str)
                and kind != "tool_use"
                and kind.endswith("_tool_use")
                and "input" in block
                and not isinstance(block["input"], Mapping)
            ):
                name = block.get("name")
                raise PrismError.malformed_tool_call_arguments(
                    name if isinstance(name, str) else ""
                )


def _refuse_unanswered_unheld_tool_uses(
    items: Sequence[Mapping[str, Any]], unheld: Sequence[tuple[Mapping[str, Any], bool]]
) -> None:
    """A stored tool_use that holds none of its turn's calls must be answered.

    It is sent as stored only when its stored input is an object and the user
    turn straight after it answers it by id; otherwise it would send a call
    with no result, or with input the model never gave.

    :raises PrismError: ``unreplayable_stored_content``
    """
    position = _position_of_each_block(items) if unheld else {}
    answered = {
        (at, other["tool_use_id"])
        for at, item in enumerate(items if unheld else [])
        if item.get("role") == "user"
        for other in _blocks_of(item)
        if other.get("type") == "tool_result" and isinstance(other.get("tool_use_id"), str)
    }
    for block, as_stored in unheld:
        # Sent only as it was stored: input that is not an object would go as
        # input the model never gave.
        if not as_stored:
            raise PrismError.unreplayable_stored_content()
        at = position.get(id(block))
        if at is None or (at + 1, block["id"]) not in answered:
            raise PrismError.unreplayable_stored_content()


def _refuse_results_outside_their_step(items: Sequence[Mapping[str, Any]]) -> None:
    """A tool_result answers a tool_use of its own step, on the request built.

    A step is the assistant turns that call tools up to the first tool_result
    after them (a text-only assistant turn starts no step), and its results
    come before any other user content. A tool_result naming a call of an
    earlier step, or arriving after user content, answers nothing, and is
    refused.

    :raises PrismError: ``unresolved_tool_result``
    """
    calls: set[Any] = set()
    answered = False
    for item in items:
        content = item.get("content")
        blocks = [b for b in content if isinstance(b, Mapping)] if isinstance(content, list) else []
        if item.get("role") == "assistant":
            uses = [block for block in blocks if block.get("type") == "tool_use"]
            if answered and uses:
                calls, answered = set(), False
            calls.update(_hashable(block.get("id")) for block in uses)
            continue
        if not blocks:
            # A user message carrying plain text is user content.
            calls = set()
        for block in blocks:
            if block.get("type") != "tool_result":
                calls = set()
                continue
            if _hashable(block.get("tool_use_id")) not in calls:
                raise PrismError.unresolved_tool_result()
            answered = True


def _hashable(value: Any) -> Any:
    return value if isinstance(value, str) else repr(value)


def _refuse_results_answering_no_earlier_call(items: Sequence[Mapping[str, Any]]) -> None:
    """Every tool_result of the request built names a tool_use sent before it.

    A tool_result answers the tool_use its ``tool_use_id`` names, so it must
    name, by a non-empty string id, a tool_use an assistant turn sent before it.
    One that names no call, or only a call sent after it, is refused.

    :raises PrismError: ``unresolved_tool_result``
    """
    sent: set[str] = set()
    for item in items:
        for block in _blocks_of(item):
            if (
                item.get("role") == "assistant"
                and block.get("type") == "tool_use"
                and isinstance(block.get("id"), str)
            ):
                sent.add(block["id"])
            if item.get("role") == "user" and block.get("type") == "tool_result":
                named = block.get("tool_use_id")
                if not isinstance(named, str) or named == "" or named not in sent:
                    raise PrismError.unresolved_tool_result()


def _blocks_of(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    content = item.get("content")
    return (
        [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    )


def _position_of_each_block(items: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    """The turn that holds each block, by the block's identity."""
    return {id(block): at for at, item in enumerate(items) for block in _blocks_of(item)}


def _wire(value: Any) -> str:
    """A value as the request writes it, so equal ids compare equal whatever their type."""
    try:
        return canonical.encode(value)
    except (TypeError, ValueError):
        return repr(value)


def _refuse_duplicate_ids(items: Sequence[Mapping[str, Any]]) -> None:
    """Two tool_use blocks sharing an id, or two tool_results sharing one, anywhere.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids or input.
    """
    blocks = [block for item in items for block in _blocks_of(item)]
    for block_type, key in (("tool_use", "id"), ("tool_result", "tool_use_id")):
        seen: set[str] = set()
        for block in blocks:
            if block.get("type") != block_type:
                continue
            written = _wire(block.get(key))
            if written in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(written)


def _refuse_unanswered_stand_ins(
    items: Sequence[Mapping[str, Any]], stand_ins: Mapping[int, tuple[dict[str, Any], ToolCall]]
) -> None:
    """The pairing checked on the request BUILT, as Anthropic will pair it.

    A tool_use sent with input ``{}`` in place of input that could not be sent
    must be answered by a tool_result naming its id in a later USER turn, before
    any later tool_use with that id. Otherwise the request is refused, whatever
    the conversation said.

    :raises PrismError: ``malformed_tool_call_arguments``
    """
    if not stand_ins:
        return
    position = _position_of_each_block(items)
    # For each id, in order, with the turn: ``True`` for every tool_result naming
    # it in a user turn, ``False`` for a tool_use holding it.
    found: dict[str, list[tuple[int, bool]]] = {}
    for at, item in enumerate(items):
        blocks = _blocks_of(item)
        for other in blocks:
            named = other.get("tool_use_id")
            if item.get("role") == "user" and other.get("type") == "tool_result":
                if isinstance(named, str):
                    found.setdefault(named, []).append((at, True))
        for other in blocks:
            held = other.get("id")
            if other.get("type") == "tool_use" and isinstance(held, str):
                found.setdefault(held, []).append((at, False))
    for block, source in stand_ins.values():
        sent_at = position.get(id(block))
        later = [
            is_result
            for at, is_result in found.get(block["id"], [])
            if sent_at is not None and at > sent_at
        ]
        if not later or not later[0]:
            # Reading the arguments raises the precise refusal.
            source.decoded_arguments()
            raise PrismError.malformed_tool_call_arguments(source.name)


def _refuse_empty_stored_ids(messages: Sequence[Message]) -> None:
    """A stored block that names a tool use by an empty id pairs nothing.

    A ``tool_use``, ``server_tool_use`` or ``mcp_tool_use`` names it by its
    ``id``, a provider tool's result by its ``tool_use_id``. One whose id is the
    empty string is refused across the request, before any other check of the
    stored content, and so is a ``tool_use`` whose id is made only of invisible
    characters (:func:`is_empty_id`). A tool the provider ran keeps such an id:
    it is sent as stored, and no result of the app is paired with it.

    :raises PrismError: ``invalid_tool_call_id``
    """
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        stored = message.additional_content.get("content_blocks")
        if not isinstance(stored, list):
            continue
        for block in stored:
            if not isinstance(block, Mapping) or not isinstance(block.get("type"), str):
                continue
            kind = block["type"]
            if kind == "tool_use" or kind.endswith("_tool_use"):
                key = "id"
            elif kind.endswith("_tool_result"):
                key = "tool_use_id"
            else:
                continue
            value = block.get(key)
            if value == "" or (
                kind == "tool_use" and isinstance(value, str) and is_empty_id(value)
            ):
                raise PrismError.invalid_tool_call_id()


def _replayable_tool_use(block: dict[str, Any]) -> dict[str, Any]:
    """A replayed stored tool_use as it can be sent.

    Input that could not be sent back as written goes as ``{}``, and the block
    is then a stand-in, sent only if the request built answers it.

    :raises PrismError: ``invalid_tool_call_id`` for an id that is not a
        non-empty, well-formed string: it could be neither sent nor paired.
    """
    if block.get("type") != "tool_use":
        return block
    if not is_well_formed_id(block.get("id")) or is_empty_id(block["id"]):
        raise PrismError.invalid_tool_call_id()
    stored = ToolCall("", "", ToolCall.storable_arguments(block.get("input")))
    return {**block, "input": {}} if stored.has_malformed_arguments() else block


def _same_input(stored: Any, arguments: dict[str, Any]) -> bool:
    """Whether a stored input is this call's input, canonically, object keys in any order."""
    try:
        return canonical.same_value(stored, arguments)
    except (TypeError, ValueError):
        return False


def _refuse_dropped_blocks_claiming_the_step(
    replay: Sequence[Any], tool_calls: Sequence[ToolCall]
) -> None:
    """A block the fallback rules drop is never sent and not refused for its kind.

    It belongs to a model that declined the turn, so it may not reuse a call
    id of the step: that call would then be one the declined model made. A
    dropped tool_use must still carry a usable id.

    :raises PrismError: ``invalid_tool_call_id``, ``unreplayable_stored_content``
    """
    blocks = [block for block in replay if isinstance(block, Mapping)]
    call_ids = {call.id for call in tool_calls}
    for index in sorted(dropped_before_fallback(blocks)):
        block = blocks[index]
        block_id = block.get("id")
        if block.get("type") == "tool_use" and (
            not is_well_formed_id(block_id) or is_empty_id(str(block_id))
        ):
            raise PrismError.invalid_tool_call_id()
        if isinstance(block_id, str) and block_id in call_ids:
            raise PrismError.unreplayable_stored_content()


def _refuse_unplaced_calls_of_a_switched_turn(
    replay: Sequence[Any], tool_calls: Sequence[ToolCall]
) -> None:
    """In a stored turn that switched models, every call must be placed.

    A turn holding a ``fallback`` block was served by the model after it. A
    stored call is that model's only when a ``tool_use`` block after the last
    fallback block holds it (same id and name). A call no such block holds
    cannot be told apart from a call of the model that declined the turn, so
    the turn is not sent.

    :raises PrismError: ``unreplayable_stored_content``
    """
    if not tool_calls or not has_fallback(replay):
        return
    names: dict[str, list[Any]] = {}
    for block in after_last_fallback(replay):
        if isinstance(block, Mapping) and block.get("type") == "tool_use":
            if isinstance(block.get("id"), str):
                names.setdefault(block["id"], []).append(block.get("name"))
    for call in tool_calls:
        if call.name not in names.get(call.id, []):
            raise PrismError.unplaced_fallback_call()


def _append_assistant(
    message: AssistantMessage,
    items: list[dict[str, Any]],
    sources: Sequence[ToolCall],
    stand_ins: dict[int, tuple[dict[str, Any], ToolCall]],
    unheld: list[tuple[dict[str, Any], bool]],
) -> None:
    def stand_in(block: dict[str, Any], at: int) -> None:
        # The call as given, before an answered call's unusable arguments were
        # replaced by none.
        source = sources[at] if at < len(sources) else None
        if source is not None and source.has_malformed_arguments():
            stand_ins[id(block)] = (block, source)

    replay = message.additional_content.get("content_blocks")
    if isinstance(replay, list):
        _refuse_dropped_blocks_claiming_the_step(replay, message.tool_calls)
        stored = replay_content_blocks(replay)
        refuse_ambiguous_stored_content(stored)
        if any(could_hold_a_call(block) for block in stored):
            raise PrismError.unreplayable_stored_content()
        content: list[dict[str, Any]] = []
        # Whether each tool_use goes exactly as stored: its input an object.
        as_stored: dict[int, bool] = {}
        for block in stored:
            sent = _replayable_tool_use(block)
            as_stored[id(sent)] = sent is block and isinstance(block.get("input"), Mapping)
            if sent is not block:
                name = block.get("name")
                stand_ins[id(sent)] = (
                    sent,
                    ToolCall(
                        "",
                        name if isinstance(name, str) else "",
                        ToolCall.storable_arguments(block.get("input")),
                    ),
                )
            content.append(sent)
        # The stored blocks need not hold the turn's tool calls (a response is
        # stored without tool_use, and blocks ahead of a fallback block are not
        # replayed). Every call not already a replayed tool_use goes after them,
        # so the next tool_result has its tool_use. A stored tool_use holds a
        # call only when it IS that call (id, name and canonical input), and
        # holds one call at most; one that only shares an id holds nothing, and
        # the duplicate check then decides.
        unclaimed = {id(block): block for block in content if block.get("type") == "tool_use"}
        by_id: dict[str, list[dict[str, Any]]] = {}
        for block in unclaimed.values():
            by_id.setdefault(block["id"], []).append(block)
        for at, tool_call in enumerate(message.tool_calls):
            arguments = tool_call.decoded_arguments()
            found = next(
                (
                    block
                    for block in by_id.get(tool_call.id, [])
                    if id(block) in unclaimed
                    and block.get("name") == tool_call.name
                    and _same_input(block.get("input"), arguments)
                ),
                None,
            )
            if found is not None:
                stand_in(unclaimed.pop(id(found)), at)
                continue
            appended = {
                "type": "tool_use",
                "id": tool_call.id,
                "name": tool_call.name,
                "input": arguments,
            }
            stand_in(appended, at)
            content.append(appended)
        unheld.extend((block, as_stored.get(id(block), False)) for block in unclaimed.values())
        if content:
            items.append({"role": "assistant", "content": content})
        return
    content = []
    thinking = message.additional_content.get("thinking")
    signature = message.additional_content.get("thinking_signature")

    # The thinking block goes back FIRST, with its signature. Anthropic requires
    # it on a tool-use turn with thinking on, and refuses a thinking block that
    # has no signature, so without both it is left out.
    thinking_blocks = message.additional_content.get("thinking_blocks")
    if isinstance(thinking_blocks, list):
        # Replayed as stored, so only what may be there: thinking and
        # redacted_thinking blocks. Anything else would reach the provider
        # without any check.
        if not all(
            isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")
            for block in thinking_blocks
        ):
            raise PrismError.unreplayable_stored_content()
        refuse_ambiguous_stored_content(thinking_blocks)
        content.extend(thinking_blocks)
    elif isinstance(thinking, str) and isinstance(signature, str):
        content.append({"type": "thinking", "thinking": thinking, "signature": signature})

    # Text next. Anthropic reads blocks in order, and a tool_use ahead of the
    # reasoning that led to it reads as a model that decided first and explained
    # afterwards.
    if message.content:
        content.append({"type": "text", "text": message.content})

    for at, tool_call in enumerate(message.tool_calls):
        block = {
            "type": "tool_use",
            # The CALL id. Anthropic echoes it back on the matching
            # tool_result and rejects a mismatch rather than ignoring it.
            "id": tool_call.id,
            "name": tool_call.name,
            # An OBJECT, not a JSON string. The Responses API takes a
            # document nested inside a document; Anthropic takes the
            # arguments themselves.
            "input": tool_call.decoded_arguments(),
        }
        stand_in(block, at)
        content.append(block)

    # A turn with neither text nor tool calls contributes nothing — Anthropic
    # rejects an empty content array.
    if content:
        items.append({"role": "assistant", "content": content})


def _append_tool_results(message: ToolResultMessage, items: list[dict[str, Any]]) -> None:
    blocks = [
        {
            "type": "tool_result",
            "tool_use_id": result.tool_call_id,
            "content": _stringify(result.result),
        }
        for result in message.tool_results
    ]

    if not blocks:
        return

    # Appended to the previous turn when that turn is already a user turn:
    # Anthropic requires roles to alternate and two user turns in a row is a 400.
    if items and items[-1]["role"] == "user" and isinstance(items[-1]["content"], list):
        items[-1]["content"] = [*items[-1]["content"], *blocks]
        return

    items.append({"role": "user", "content": blocks})


def _stringify(result: Any) -> str:
    """A tool's return value as text. Objects are canonicalised, not inspected."""
    return result if isinstance(result, str) else canonical.encode(result)


def map_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Map tools onto Anthropic's ``tools`` array.

    Anthropic names the schema field ``input_schema``, not ``parameters``, and
    it is NOT optional the way OpenAI's is: a tool without one is rejected. So a
    parameterless tool sends an empty object schema rather than omitting the key.

    Declaration order is preserved. Tool order reaches the model.
    """
    refuse_invalid_tool_names(tools)
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters_as_schema(),
            **({"strict": True} if tool.provider_option("strict") else {}),
        }
        for tool in tools
    ]


def map_tool_choice(choice: str | ToolChoice | None) -> dict[str, Any] | None:
    """Map the shared tool choice onto Anthropic's object form.

    Anthropic takes an OBJECT where OpenAI takes a string, and spells "the model
    must call something" as ``any`` rather than ``required``.
    """
    if choice is None:
        return None

    if choice is ToolChoice.AUTO:
        return {"type": "auto"}

    if choice is ToolChoice.ANY:
        return {"type": "any"}

    if choice is ToolChoice.NONE:
        return {"type": "none"}

    return {"type": "tool", "name": str(choice)}


def _serving_tool_uses(blocks: Sequence[Any]) -> list[Mapping[str, Any]]:
    return [
        block
        for block in after_last_fallback(blocks)
        if isinstance(block, Mapping) and block.get("type") == "tool_use"
    ]


def refuse_unclear_block(block: Any) -> None:
    """A content block as received, whole or streamed."""
    refuse_unclear_keys(block, ("id", "name", "input"), kind="tool_use")


def refuse_tool_uses_sharing_an_id(blocks: Sequence[Any]) -> None:
    """The serving model's calls in one reply, before any is handed over.

    A call made before the last ``fallback`` block is never handed over, so its
    id is not compared.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids.
    """
    refuse_calls_sharing_an_id([block.get("id") for block in _serving_tool_uses(blocks)])


def with_call_ids(blocks: Sequence[Any], history: Sequence[Message] = ()) -> list[Any]:
    """The blocks of one reply, each call of the serving model under an id a result can name.

    A ``tool_use`` whose id is absent, not text or empty is given one (see
    :func:`~prism.providers.replay_guards.received_call_ids`); ``history`` is the
    request's messages. It is given before the reply is read, so the call handed
    over and the block stored for replay hold the same id. Every other block is
    as received.
    """
    serving = {id(block) for block in _serving_tool_uses(blocks)}
    places = [at for at, block in enumerate(blocks) if id(block) in serving]
    received = [blocks[at].get("id") for at in places]
    ids = received_call_ids(
        [value if isinstance(value, str) else "" for value in received], history
    )
    named = list(blocks)
    for at, call_id in zip(places, ids, strict=True):
        named[at] = {**blocks[at], "id": call_id}
    return named


def map_tool_calls(
    blocks: Sequence[Mapping[str, Any]], finish_reason: FinishReason
) -> list[ToolCall]:
    """Read the turn's ``tool_use`` content blocks into tool calls.

    Only the serving model's calls are the turn's: those after the last
    ``fallback`` block. A call made before it belongs to a model that declined
    the turn, and is never reported.
    """
    calls = [
        ToolCall(
            id=data_get(block, "id", ""),
            name=received_tool_name(data_get(block, "name")),
            # An object on the wire, unlike the Responses API's JSON string.
            arguments=ToolCall.storable_arguments(data_get(block, "input", {})),
        )
        for block in _serving_tool_uses(blocks)
    ]
    return close_received_calls(calls, finish_reason)


def _map_image(image: Image) -> dict[str, Any]:
    """Anthropic's image block.

    The payload never appears at the top level: it goes in a ``source`` object
    whose OWN ``type`` says which of the three forms it is. So an image block
    carries two ``type`` keys at two depths meaning different things -- the
    outer one is the block kind, the inner one is where the bytes came from.
    """
    return {"type": "image", "source": _image_source(image)}


def _image_source(image: Image) -> dict[str, Any]:
    if image.is_file_id():
        return {"type": "file", "file_id": image.file_id()}

    if image.is_url():
        return {"type": "url", "url": image.url}

    encoded = image.base64()
    mime_type = image.mime_type()

    if encoded is None or mime_type is None:
        raise PrismError.unsupported_media(
            "Anthropic", "image", "a file id, a url, or bytes with a known mime type"
        )

    return {"type": "base64", "media_type": mime_type, "data": encoded}


def _map_document(document: Document) -> dict[str, Any]:
    """Anthropic's document block.

    The only provider here that takes a document five ways, and the only one
    that takes CHUNKS at all -- pre-split text as a ``content`` source, each
    chunk its own text block.

    Text documents go as ``text``, not base64: Anthropic reads a ``text/*``
    source directly and base64-wrapping it would make the model's citations
    point into an encoded blob.
    """
    return where_not_null(
        {
            "type": "document",
            "title": document.document_title(),
            "source": _document_source(document),
        }
    )


def _document_source(document: Document) -> dict[str, Any]:
    if document.is_file_id():
        return {"type": "file", "file_id": document.file_id()}

    if document.is_url():
        return {"type": "url", "url": document.url}

    chunks = document.chunks()

    if chunks is not None:
        return {
            "type": "content",
            "content": [{"type": "text", "text": chunk} for chunk in chunks],
        }

    mime_type = document.mime_type()
    raw_content = document.raw_content()

    if mime_type is not None and mime_type.startswith("text/"):
        if raw_content is None:
            raise PrismError.unsupported_media("Anthropic", "text document", "bytes it can decode")

        # Refused BY NAME rather than left to raise UnicodeDecodeError. A
        # document declared `text/plain` that is not actually UTF-8 is a caller
        # mistake, and a coded error says which part is wrong; an uncoded
        # decoder exception escaping a mapper says only that something failed
        # deep inside. `prism-ts` replaced the invalid bytes with U+FFFD and
        # sent the corruption on -- Anthropic cites into that content -- so both
        # ports now refuse it, which is the answer they have to share.
        try:
            decoded = raw_content.decode("utf-8")
            reason = None
        except UnicodeDecodeError as error:
            reason = str(error)
        if reason is not None:
            # Raised here, so it does not carry the decoder's error, which holds the bytes.
            raise PrismError.unsupported_media(
                "Anthropic",
                "text document",
                f"valid UTF-8, or a mime type that is not text/* -- {reason}",
            )

        # text/plain whatever the document declared. Anthropic's text source
        # takes nothing else, so text/markdown, text/csv or a charset parameter
        # failed the whole request (prism#49). The content is sent as given.
        return {"type": "text", "media_type": "text/plain", "data": decoded}

    encoded = document.base64()

    if encoded is None or mime_type is None:
        raise PrismError.unsupported_media(
            "Anthropic",
            "document",
            "a file id, a url, chunks, or bytes with a known mime type",
        )

    return {"type": "base64", "media_type": mime_type, "data": encoded}
