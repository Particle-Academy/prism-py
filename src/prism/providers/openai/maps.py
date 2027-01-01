"""Mapping Prism's value objects onto the OpenAI Responses wire shapes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prism import canonical
from prism._php import data_get, is_truthy, strval
from prism.enums import FinishReason, ToolChoice
from prism.errors import PrismError
from prism.providers.message_guards import refuse_non_system_prompts
from prism.providers.openai.replay import replayable_items
from prism.providers.replay_guards import (
    close_received_calls,
    is_empty_id,
    is_well_formed_id,
    received_tool_name,
    refuse_ambiguous_stored_content,
    refuse_another_spelling,
    refuse_calls_sharing_an_id,
    refuse_invalid_tool_call_ids,
    refuse_invalid_tool_names,
    refuse_reserved_message_attributes,
    refuse_unclear_keys,
    with_results_of_approved_calls,
)
from prism.providers.reused_call_ids import ReusedCallIds
from prism.providers.support import data_uri
from prism.tool import Tool
from prism.value_objects import (
    AssistantMessage,
    Message,
    ProviderToolCall,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.media_file import Document, Image
from prism.value_objects.replayable_messages import without_empty_calls
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "function_calls_of",
    "map_finish_reason",
    "map_messages",
    "map_provider_tool_calls",
    "map_tool_calls",
    "map_tool_choice",
    "map_tools",
    "refuse_function_calls_sharing_an_id",
    "refuse_unclear_item",
    "reply_is_finished",
    "resolve_finish_reason",
]


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------


def map_messages(
    messages: Sequence[Message],
    system_prompts: Sequence[SystemMessage] = (),
    continues_stored_response: bool = False,
) -> list[dict[str, Any]]:
    """Build the ``input`` array.

    System prompts are PREPENDED to the message list rather than carried in a
    separate field, and the roles are shaped differently in the same payload: a
    system message maps to a bare string ``content``, a user message to a list
    of parts.

    Tool calls and results pair on ``call_id``: a call's result id, or its own
    id when it has none. Every result is checked against the calls of the
    request and sent under the call_id of the one call it names, and the request
    is checked as built: no two function_calls or outputs share a call_id, unless a
    server used it again after a step that was answered (:class:`ReusedCallIds`), and
    a function_call sent with ``{}`` in place of arguments that could not be
    parsed has an output recording that error sent under its call_id after it.

    :raises PrismError: ``unknown_message_type``, ``reserved_message_attribute``,
        ``invalid_tool_call_id``, ``unreplayable_stored_content``,
        ``duplicate_tool_call_id``, ``unresolved_tool_result``,
        ``malformed_tool_call_arguments``

    A result answers only a function_call sent before it. One answering no
    call of the request is passed through only when ``continues_stored_response``
    says the request continues a stored response (``previous_response_id``),
    whose calls the server holds; otherwise it is refused. It never stands for the
    result of a call sent under its call_id.
    """
    refuse_non_system_prompts(system_prompts)
    messages = without_empty_calls(messages)
    if not continues_stored_response:
        messages = with_results_of_approved_calls(messages)
    refuse_reserved_message_attributes(messages)
    reused = ReusedCallIds(messages, "call_id")
    messages = reused.messages
    refuse_invalid_tool_call_ids(messages, "call_id")
    _refuse_invalid_stored_call_ids(messages)
    _refuse_shared_tool_call_ids(messages)
    mapped: list[dict[str, Any]] = []
    emitted: list[_Emitted] = []
    outputs: list[tuple[dict[str, Any], ToolResult, int]] = []
    request_ids = _ids_of_request(messages)

    for message in [*system_prompts, *messages]:
        if isinstance(message, UserMessage):
            mapped.append(_map_user_message(message))
        elif isinstance(message, AssistantMessage):
            _map_assistant_message(message, mapped, emitted, request_ids)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                # The call_id is resolved once every call of the request is known.
                item = {
                    "type": "function_call_output",
                    "call_id": None,
                    "output": _stringify_output(result.result),
                }
                mapped.append(item)
                # The function_calls emitted so far are the ones sent before it.
                outputs.append((item, result, len(emitted)))
        elif isinstance(message, SystemMessage):
            mapped.append({"role": "system", "content": message.content})
        else:
            raise PrismError.unknown_message_type(type(message).__name__)

    # Calls sent under one id are refused as such before any result is resolved.
    _refuse_duplicate_call_ids([item for item in mapped if item.get("type") == "function_call"])
    index = _index_of(emitted)
    for item, result, after in outputs:
        item["call_id"] = _resolve_result_call_id(result, index, after, continues_stored_response)
    _refuse_duplicate_call_ids(mapped)
    _replay_malformed_only_when_answered(mapped, emitted, [item for item, _, _ in outputs])

    built = reused.restore(mapped)
    _refuse_a_call_left_to_an_earlier_result(built)
    return built


def _refuse_a_call_left_to_an_earlier_result(items: Sequence[Mapping[str, Any]]) -> None:
    """A result whose call only the server holds, and a function_call under the same
    call_id without a result of its own: the server would read that one for it.

    :raises PrismError: ``unresolved_tool_result``
    """
    waiting: set[Any] = set()
    alone: set[Any] = set()
    for item in items:
        if item.get("type") == "function_call":
            waiting.add(item["call_id"])
        elif item.get("type") == "function_call_output":
            if item["call_id"] in waiting:
                waiting.remove(item["call_id"])
            else:
                alone.add(item["call_id"])
    if waiting & alone:
        raise PrismError.unresolved_tool_result()


@dataclass
class _RequestIds:
    """The item ids the stored items of the request carry, with how many carry
    each, and the calls of the request that have an id as theirs or as their
    result id."""

    item_ids: dict[str, int]
    calls: dict[str, list[ToolCall]]


def _ids_of_request(messages: Sequence[Message]) -> _RequestIds:
    item_ids: dict[str, int] = {}
    calls: dict[str, list[ToolCall]] = {}
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for call in message.tool_calls:
            for own in {call.id, call.result_id} - {None}:
                calls.setdefault(str(own), []).append(call)
        stored = message.additional_content.get("output_items")
        if not isinstance(stored, list):
            continue
        for item in stored:
            if not isinstance(item, Mapping):
                continue
            item_id = item.get("id")
            if isinstance(item_id, str) and not is_empty_id(item_id):
                item_ids[item_id] = item_ids.get(item_id, 0) + 1
    return _RequestIds(item_ids, calls)


@dataclass
class _Emitted:
    """A function_call the request carries.

    Whether it holds one of the request's calls, that call's id (``None`` when
    it holds none), the call_id it is sent under, and the call its arguments
    stand for when they could not be parsed (sent as ``{}`` only if answered).
    """

    item: dict[str, Any]
    holds: bool
    call_id: Any
    wire: Any
    malformed: ToolCall | None


@dataclass
class _Index:
    """The function_calls of the request, and where each id is found among them."""

    emitted: Sequence[_Emitted]
    #: Those holding a call, by that call's id.
    held: dict[Any, list[int]]
    #: All of them, by the call_id they are sent under.
    sent: dict[Any, list[int]]
    #: Those holding a call whose id is empty.
    keyless: set[int]


def _index_of(emitted: Sequence[_Emitted]) -> _Index:
    index = _Index(emitted, {}, {}, set())
    for at, entry in enumerate(emitted):
        if entry.holds:
            index.held.setdefault(entry.call_id, []).append(at)
            if isinstance(entry.call_id, str) and is_empty_id(entry.call_id):
                index.keyless.add(at)
        # A result's ids are text, so a call_id that is not is never looked up.
        if isinstance(entry.wire, str):
            index.sent.setdefault(entry.wire, []).append(at)
    return index


def _wire(value: Any) -> str:
    """A value as the request writes it."""
    try:
        return canonical.encode(value)
    except (TypeError, ValueError):
        return repr(value)


def _refuse_invalid_stored_call_ids(messages: Sequence[Message]) -> None:
    """A stored function_call that can be neither sent nor paired as stored.

    It is sent and answered under its call_id, so one whose string call_id is
    empty (:func:`is_empty_id`) or not well-formed, or whose string item id is
    not well-formed, is refused across the request, before any other pairing
    check, as the calls' and results' own ids are. A call_id that is not a
    string at all is left to the mapping, which reads the item's keys first.

    :raises PrismError: ``invalid_tool_call_id``
    """
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        stored = message.additional_content.get("output_items")
        if not isinstance(stored, list):
            continue
        for item in stored:
            if not isinstance(item, Mapping) or item.get("type") != "function_call":
                continue
            call_id = item.get("call_id")
            if isinstance(call_id, str) and (
                not is_well_formed_id(call_id) or is_empty_id(call_id)
            ):
                raise PrismError.invalid_tool_call_id()
            item_id = item.get("id")
            if isinstance(item_id, str) and not is_well_formed_id(item_id):
                raise PrismError.invalid_tool_call_id()


def _refuse_shared_tool_call_ids(messages: Sequence[Message]) -> None:
    """Two tool calls of the request sharing a non-empty id.

    A result names its call by that id, so nothing on the wire can say which of
    two such calls it answers, whatever result ids they carry. An empty id is
    no id, and is left to the checks on the request built.

    :raises PrismError: ``duplicate_tool_call_id``
    """
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        # Within a step, results pair by call_id (the result id, or the id
        # when there is none), so two calls with one such key cannot be told
        # apart either.
        keys: set[str] = set()
        for call in message.tool_calls:
            key = _call_id_of(call)
            if key == "":
                continue
            if key in keys:
                raise PrismError.duplicate_tool_call_id()
            keys.add(key)
        for call in message.tool_calls:
            if is_empty_id(call.id):
                continue
            if call.id in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(call.id)
        # Nor may two stored function_calls of the step share a call_id.
        # Checked here, before any turn is mapped, so a repeated id is refused
        # as such whatever else the request holds. The mapping checks again on
        # the items it sends.
        stored = message.additional_content.get("output_items")
        if isinstance(stored, list) and _repeats_stored_call_id(stored):
            raise PrismError.duplicate_tool_call_id()


def _repeats_stored_call_id(items: Sequence[Any]) -> bool:
    """Whether two stored function_calls carry one non-empty string call_id."""
    ids = [
        item["call_id"]
        for item in items
        if isinstance(item, Mapping)
        and item.get("type") == "function_call"
        and isinstance(item.get("call_id"), str)
        and item["call_id"] != ""
    ]
    return len(set(ids)) < len(ids)


def _refuse_duplicate_call_ids(items: Sequence[Mapping[str, Any]]) -> None:
    """Two function_calls or two outputs sharing a call_id, or two function_calls an item id.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids or arguments.
    """
    for item_type, key in (
        ("function_call", "call_id"),
        ("function_call_output", "call_id"),
        ("function_call", "id"),
    ):
        seen: set[str] = set()
        for item in items:
            if item.get("type") != item_type:
                continue
            value = item.get(key)
            # An item id is optional on input; only a non-empty string can repeat.
            if key == "id" and (not isinstance(value, str) or is_empty_id(value)):
                continue
            written = _wire(value)
            if written in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(written)


def _replay_malformed_only_when_answered(
    items: Sequence[dict[str, Any]], emitted: Sequence[_Emitted], outputs: Sequence[dict[str, Any]]
) -> None:
    """A function_call sent with ``{}`` for arguments that cannot be read has an output after it.

    The output is sent under its call_id, and may say anything.

    :raises PrismError: ``malformed_tool_call_arguments``
    """
    position = {id(item): index for index, item in enumerate(items)}
    under: dict[Any, list[dict[str, Any]]] = {}
    for output in outputs:
        under.setdefault(output.get("call_id"), []).append(output)
    for entry in emitted:
        if entry.malformed is None:
            continue
        at = position[id(entry.item)]
        if any(position[id(output)] > at for output in under.get(entry.wire, [])):
            continue
        # Reading the arguments raises the precise refusal.
        entry.malformed.decoded_arguments()
        raise PrismError.malformed_tool_call_arguments(entry.malformed.name)


def _resolve_result_call_id(
    result: ToolResult,
    index: _Index,
    after: int,
    continues_stored_response: bool,
) -> str:
    """The call_id a tool result is sent with, never another call's.

    With a result id: when a call in the request has the id the result names,
    that call must be sent under the result id, and no call with another id may
    be. When no call has that id and none is sent under the result id, it is
    passed through only in a request continuing a stored response, whose calls
    the server holds; otherwise it answers no call, and is refused.

    Without a result id, the result takes the call_id of the ONE function_call
    holding the call whose id it names. No call, several calls, or an id that is
    another function_call's call_id is refused.

    A result whose own id is empty (as is_empty_id() reads it) names the calls
    whose id is empty too, and no other: it is sent under its result id only
    when that is the call_id of one of them, never under the call_id of a call
    with an id. A result id is never matched against a call's own id: every
    function_call sent under the result id must hold a call the result names,
    or the result is refused. Servers that omit the function_call item id give
    calls with an empty id. Whether such a call is sent after the result is
    decided by its call_id alone, since an empty id says nothing about order.

    A result answers only a function_call sent before it: one it would pair
    with that is sent after it (from ``after`` on) is refused, as is
    passing it through under a call_id a later function_call is sent under.

    :raises PrismError: ``unresolved_tool_result``
    """
    # A result with an empty id (as is_empty_id() reads it) names every call
    # whose id is empty too; any other result names the calls with its own id.
    # Only a function_call that holds a call is ever named.
    keyless = is_empty_id(result.tool_call_id)
    held = [] if keyless else index.held.get(result.tool_call_id, [])
    named = index.keyless if keyless else set(held)
    result_id = result.tool_call_result_id
    under = [] if result_id is None else index.sent.get(result_id, [])
    if any(at >= after for at in [*held, *under]):
        raise PrismError.unresolved_tool_result()
    if result_id is not None:
        if result_id == "":
            raise PrismError.unresolved_tool_result()
        if named and not any(at in named for at in under):
            raise PrismError.unresolved_tool_result()
        if any(at not in named for at in under):
            raise PrismError.unresolved_tool_result()
        if not named and not under and not continues_stored_response:
            raise PrismError.unresolved_tool_result()
        return result_id
    # With no result id, the result's own id is its only key: an empty one
    # names no call, and a pairing is never guessed.
    if keyless:
        raise PrismError.unresolved_tool_result()
    if len(held) != 1:
        raise PrismError.unresolved_tool_result()
    call = index.emitted[held[0]]
    if any(at != held[0] for at in index.sent.get(result.tool_call_id, [])):
        raise PrismError.unresolved_tool_result()
    if not isinstance(call.wire, str) or call.wire == "":
        raise PrismError.unresolved_tool_result()
    return call.wire


def _malformed_call(name: Any, arguments: Any) -> ToolCall | None:
    """The call these stored arguments make when they could not be parsed, else ``None``."""
    call = ToolCall(
        "", name if isinstance(name, str) else "", ToolCall.storable_arguments(arguments)
    )
    return call if call.has_malformed_arguments() else None


def _is_same_call(item: Mapping[str, Any], call: ToolCall, stored_malformed: bool) -> bool:
    """Whether a replayed function_call IS this call: same name, same canonical arguments.

    The keys of an object compare in any order. Arguments that cannot be parsed
    match only arguments that cannot either.
    """
    if item.get("name") != call.name:
        return False
    if call.has_malformed_arguments() or stored_malformed:
        return call.has_malformed_arguments() and stored_malformed
    expected = call.decoded_arguments()
    stored = item.get("arguments")
    if not isinstance(stored, str):
        return False
    try:
        decoded = ToolCall("", "", ToolCall.storable_arguments(stored)).decoded_arguments()
        return canonical.same_value(decoded, expected)
    except (PrismError, TypeError, ValueError):
        return False


def _call_id_of(call: ToolCall) -> str:
    """A call's result id, or its own id when it has none (stream and chat calls)."""
    return call.result_id if call.result_id is not None else call.id


def _function_call_item(call: ToolCall) -> dict[str, Any]:
    """A function_call for a call this package sends itself.

    A call with no result id (stream and Chat Completions calls) carries no
    item id: its id is a call_id, not a Responses item id. An app may have
    stored that id as its result id too. An empty id is no item id either.
    """
    item: dict[str, Any] = {}
    if call.result_id not in (None, call.id) and not is_empty_id(call.id):
        item["id"] = call.id
    item["call_id"] = _call_id_of(call)
    item["type"] = "function_call"
    item["name"] = call.name
    # A JSON STRING, not an object: the arguments are double-encoded on this
    # API. Arguments that cannot be parsed go out as {} once an answer records
    # that error; otherwise the request is refused.
    item["arguments"] = (
        "{}" if call.has_malformed_arguments() else canonical.encode(call.decoded_arguments())
    )
    return item


def _map_user_message(message: UserMessage) -> dict[str, Any]:
    # Additional attributes are SPREAD at item level — siblings of role and
    # content, not nested under a key of their own.
    #
    # Text leads, then images, then documents, matching the reference's order.
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": message.text()},
            *(_map_image(image) for image in message.images()),
            *(_map_document(document) for document in message.documents()),
        ],
        **message.additional_attributes,
    }


def _map_image(image: Image) -> dict[str, Any]:
    """The Responses API's image part.

    ``image_url`` here is a BARE STRING, where Mistral's chat-completions shape
    wraps the same value in an object. A file id goes in its own field rather
    than through the url, because a ``data:`` uri and a provider-side file are
    two different things to OpenAI even though both end up as ``input_image``.
    """
    if image.is_file_id():
        return {"type": "input_image", "file_id": image.file_id()}

    if image.is_url():
        return {"type": "input_image", "image_url": image.url}

    if not image.has_base64():
        raise PrismError.unsupported_media(
            "OpenAI", "image", "a file id, a url, or bytes it can send as base64"
        )

    return {"type": "input_image", "image_url": data_uri(image, "OpenAI", "image")}


def _map_document(document: Document) -> dict[str, Any]:
    """The Responses API's document part.

    Three shapes for one concept, and the inline one needs a FILENAME: OpenAI
    reads the extension off it to decide how to parse the bytes, so a document
    with no title is sent as ``document`` rather than omitting the field,
    matching the reference. The other two shapes carry the name in the url or
    the file.

    Chunks are rejected. They are text with no container, and only Anthropic has
    somewhere to put them.
    """
    if document.is_file_id():
        return {"type": "input_file", "file_id": document.file_id()}

    if document.is_url():
        return {"type": "input_file", "file_url": document.url}

    if document.is_chunks():
        raise PrismError.unsupported_media(
            "OpenAI", "document", "a file id, a url, or bytes -- not pre-split chunks"
        )

    if not document.has_base64():
        raise PrismError.unsupported_media(
            "OpenAI", "document", "a file id, a url, or bytes it can send as base64"
        )

    return {
        "type": "input_file",
        "filename": document.document_title() or "document",
        "file_data": data_uri(document, "OpenAI", "document"),
    }


def _map_assistant_message(
    message: AssistantMessage,
    mapped: list[dict[str, Any]],
    emitted: list[_Emitted],
    request_ids: _RequestIds,
) -> None:
    replay = message.additional_content.get("output_items")
    if isinstance(replay, list) and replay:
        _map_replayed_items(message, replay, mapped, emitted, request_ids)
        return

    for reasoning_id, calls in _group_by_reasoning_id(message.tool_calls):
        if reasoning_id != "":
            mapped.append(
                {
                    "type": "reasoning",
                    "id": calls[0].reasoning_id,
                    "summary": calls[0].reasoning_summary,
                }
            )

        for call in calls:
            item = _function_call_item(call)
            mapped.append(item)
            emitted.append(
                _Emitted(
                    item,
                    True,
                    call.id,
                    _call_id_of(call),
                    call if call.has_malformed_arguments() else None,
                )
            )

    # An assistant turn that carries only tool calls contributes no item at all.
    # An empty output_text part is rejected by OpenAI.
    if message.content != "":
        mapped.append(
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": message.content}],
            }
        )


def _map_replayed_items(
    message: AssistantMessage,
    replay: list[Any],
    mapped: list[dict[str, Any]],
    emitted: list[_Emitted],
    request_ids: _RequestIds,
) -> None:
    """Stored output items, as stored, then every call they do not hold.

    A stored function_call holds a call only when it IS that call (same name,
    same canonical arguments). A call with a result id is held by the item whose
    call_id is that result id; a call with none, among the items left, first by
    one whose call_id is its id (as the stream stores it), then by one whose
    item id is its id. Each item holds one call at most. A call no item holds
    goes after the items, so every output that follows has its function_call.
    A stored function_call that holds no call of the turn would send a call
    the turn never made, so it is refused, answered or not.

    A call with a result id is its provider item, so an item carrying an item
    id holds it only when that id is the call's id. A call whose id is empty
    or is its result id names no provider item: an item holds it under any
    item id that no other call of the request has as its id or result id, and
    that no other stored item of the request carries (of any type, sent or
    not), so no two items of the request carry one item id.

    :raises PrismError: ``unreplayable_stored_content``, ``invalid_tool_call_id``
    """
    malformed_stored: dict[int, ToolCall] = {}
    # Within one step no call_id may repeat, stored or not: two stored
    # function_calls under one call_id are refused as one id, before any is
    # matched to a call.
    if _repeats_stored_call_id(replay):
        raise PrismError.duplicate_tool_call_id()
    stored = replayable_items(replay)
    refuse_ambiguous_stored_content(stored)
    replayed: list[dict[str, Any]] = []
    for item in stored:
        if item.get("type") != "function_call":
            # An item id that is not a string, or is empty (as is_empty_id()
            # reads it), is never sent, on any item type: the item is sent
            # without it.
            kept_id = item.get("id")
            if "id" not in item or (isinstance(kept_id, str) and not is_empty_id(kept_id)):
                replayed.append(item)
            else:
                replayed.append({key: value for key, value in item.items() if key != "id"})
            continue
        # Sent and answered under its call_id, so one that is not well-formed
        # text cannot be sent or paired as stored: refused, not guessed at.
        if not is_well_formed_id(item.get("call_id")) or is_empty_id(item["call_id"]):
            raise PrismError.invalid_tool_call_id()
        item_id = item.get("id")
        if isinstance(item_id, str) and not is_well_formed_id(item_id):
            raise PrismError.invalid_tool_call_id()
        # An item id that is not a string, or is empty (made only of the
        # codepoints is_empty_id() lists), is no item id: left out.
        base = (
            item
            if isinstance(item_id, str) and not is_empty_id(item_id)
            else {key: value for key, value in item.items() if key != "id"}
        )
        malformed = _malformed_call(item.get("name"), item.get("arguments"))
        out = {
            **base,
            "arguments": "{}"
            if malformed is not None
            else ToolCall(
                "", "", ToolCall.storable_arguments(item.get("arguments"))
            ).replayable_arguments_text(),
        }
        if malformed is not None:
            malformed_stored[id(out)] = malformed
        replayed.append(out)
    mapped.extend(replayed)

    unclaimed = {id(item): item for item in replayed if item.get("type") == "function_call"}
    # Where each is found, by the two ids a call may be held under. An item id
    # that is not usable was left out above.
    places: dict[str, dict[str, list[dict[str, Any]]]] = {"call_id": {}, "id": {}}
    for item in unclaimed.values():
        for key, found in places.items():
            if isinstance(item.get(key), str):
                found.setdefault(item[key], []).append(item)
    held: dict[int, dict[str, Any]] = {}

    def claim(at: int, call: ToolCall, key: str, value: str) -> None:
        """The first unclaimed item with ``value`` under ``key`` that IS ``call``."""
        for item in places[key].get(value, []):
            if (
                id(item) in unclaimed
                and (call.result_id is None or item_id_holds(item, call))
                and _is_same_call(item, call, id(item) in malformed_stored)
            ):
                held[at] = unclaimed.pop(id(item))
                return

    def item_id_holds(item: Mapping[str, Any], call: ToolCall) -> bool:
        item_id = item.get("id")
        if not isinstance(item_id, str) or is_empty_id(item_id) or item_id == call.id:
            return True
        if not is_empty_id(call.id) and call.id != call.result_id:
            return False
        if request_ids.item_ids.get(item_id, 0) > 1:
            return False
        return all(other is call for other in request_ids.calls.get(item_id, []))

    calls = message.tool_calls
    # Each pass runs over every call before the next starts.
    for at, call in enumerate(calls):
        if call.result_id is not None:
            claim(at, call, "call_id", call.result_id)
    for at, call in enumerate(calls):
        if call.result_id is None:
            claim(at, call, "call_id", call.id)
    for at, call in enumerate(calls):
        if call.result_id is None and at not in held:
            claim(at, call, "id", call.id)

    if unclaimed:
        raise PrismError.unreplayable_stored_content()
    for at, item in held.items():
        emitted.append(
            _Emitted(item, True, calls[at].id, item.get("call_id"), malformed_stored.get(id(item)))
        )
    for at, call in enumerate(calls):
        if at in held:
            continue
        appended = _function_call_item(call)
        mapped.append(appended)
        emitted.append(
            _Emitted(
                appended,
                True,
                call.id,
                _call_id_of(call),
                call if call.has_malformed_arguments() else None,
            )
        )


def _group_by_reasoning_id(calls: Sequence[ToolCall]) -> list[tuple[str, list[ToolCall]]]:
    """Group calls by reasoning id, keeping first-seen group order."""
    groups: dict[str, list[ToolCall]] = {}

    # A reasoning id that is not a string, or is empty (as is_empty_id() reads
    # it), names no reasoning item: the call goes out without one.
    for call in calls:
        reasoning_id = call.reasoning_id
        key = (
            reasoning_id if isinstance(reasoning_id, str) and not is_empty_id(reasoning_id) else ""
        )
        groups.setdefault(key, []).append(call)

    return list(groups.items())


def _stringify_output(output: Any) -> str:
    """A string result passes through untouched rather than being re-encoded."""
    if isinstance(output, str):
        return output
    if isinstance(output, (list, dict)):
        return canonical.encode(output)
    return strval(output)


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


def map_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    """Map tools onto function declarations.

    The reference filters each declaration on FALSINESS, not on nullity, which
    is why ``strict: False`` never reaches the wire while ``store: False`` — a
    provider option, filtered on nullity — does. That inconsistency is the
    reference's and is reproduced rather than tidied: tidying it would change
    what a caller's existing tool declarations send.
    """
    refuse_invalid_tool_names(tools)
    mapped: list[dict[str, Any]] = []

    for tool in tools:
        declaration: dict[str, Any] = {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
        }

        if tool.has_parameters() or bool(tool.provider_option("strict")):
            declaration["parameters"] = tool.parameters_as_schema(require_all_properties=True)

        declaration["strict"] = bool(tool.provider_option("strict"))

        mapped.append({key: value for key, value in declaration.items() if is_truthy(value)})

    return mapped


def map_tool_choice(tool_choice: str | ToolChoice | None) -> str | dict[str, Any] | None:
    """Map a tool choice onto its wire form.

    A named choice becomes an OBJECT; the enum members become strings — and
    ``ANY`` becomes ``"required"``, which is the one member whose wire name
    differs from its own. Lowercasing the member would send ``"any"``, which
    OpenAI rejects.
    """
    if isinstance(tool_choice, str):
        return {"type": "function", "name": tool_choice}

    if tool_choice is ToolChoice.AUTO:
        return "auto"
    if tool_choice is ToolChoice.ANY:
        return "required"
    if tool_choice is ToolChoice.NONE:
        return "none"

    return None


# ---------------------------------------------------------------------------
# responses
# ---------------------------------------------------------------------------


#: The tools OpenAI runs itself: behind such a call nothing is left to run.
_RUN_BY_OPENAI = (
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "image_generation_call",
    "mcp_call",
)


def resolve_finish_reason(status: str, item_type: str | None = None) -> FinishReason:
    """Map an output item's status and type onto a finish reason."""
    if status in ("incomplete", "length"):
        return FinishReason.LENGTH
    if status == "failed":
        return FinishReason.ERROR
    if status == "completed":
        if item_type == "function_call":
            return FinishReason.TOOL_CALLS
        if item_type == "message" or item_type in _RUN_BY_OPENAI:
            return FinishReason.STOP
        return (
            FinishReason.TOOL_CALLS
            if str(item_type or "").endswith("_call")
            else FinishReason.UNKNOWN
        )

    return FinishReason.UNKNOWN


def refusal_of(output: Any) -> str | None:
    """The words the model declined with, or None when no message holds a refusal."""
    words = [
        word if isinstance(word := data_get(part, "refusal"), str) else ""
        for item in (output if isinstance(output, list) else [])
        if data_get(item, "type") == "message" and isinstance(data_get(item, "content"), list)
        for part in item["content"]
        if data_get(part, "type") == "refusal"
    ]
    return "".join(words) if words else None


def map_finish_reason(data: Mapping[str, Any]) -> FinishReason:
    """Map a whole response body onto a finish reason.

    The TOP-LEVEL status is inspected first: an incomplete response caused by a
    content filter has its own reason, and getting that wrong turns a filtered
    answer into a length exception.
    """
    if data_get(data, "status", "") == "incomplete":
        if data_get(data, "incomplete_details.reason") == "content_filter":
            return FinishReason.CONTENT_FILTER
        return FinishReason.LENGTH
    # The model declined, whatever else it wrote.
    if data_get(data, "status") != "failed" and refusal_of(data_get(data, "output")) is not None:
        return FinishReason.REFUSAL

    item_type = data_get(data, "output.{last}.type", "")
    reason = resolve_finish_reason(data_get(data, "output.{last}.status", ""), item_type)
    if reason is FinishReason.STOP and item_type in _RUN_BY_OPENAI:
        # A call in front of a tool OpenAI ran is still for the app to answer.
        if any(_is_for_the_app(item) for item in data_get(data, "output")):
            return FinishReason.TOOL_CALLS
        # The tool may have finished in a response that failed.
        if data_get(data, "status") == "failed":
            return FinishReason.ERROR
    return reason


def _is_for_the_app(item: Any) -> bool:
    """Whether an item is a call, or a question about one, that OpenAI leaves to the app."""
    kind = data_get(item, "type")
    if kind == "mcp_approval_request":
        return True
    return isinstance(kind, str) and kind.endswith("_call") and kind not in _RUN_BY_OPENAI


def refuse_unclear_item(item: Any) -> None:
    """An output item as received, whole or streamed."""
    refuse_unclear_keys(
        item, ("id", "call_id", "name", "arguments", "status"), kind="function_call"
    )
    refuse_another_spelling(item, ("content",))


def refuse_function_calls_sharing_an_id(items: Sequence[Mapping[str, Any]]) -> None:
    """The ``function_call`` items of one reply, before any call is handed over.

    Neither the item id nor the id a call is paired by (its ``call_id``, or its
    item id when the server sent none) may be given to two of them.

    :raises PrismError: ``duplicate_tool_call_id``; names no ids.
    """
    refuse_calls_sharing_an_id([_id_of(item) for item in items])
    refuse_calls_sharing_an_id(
        [data_get(item, "call_id") or data_get(item, "id") for item in items]
    )


def function_calls_of(output: Any) -> list[Mapping[str, Any]]:
    """The calls an output list holds."""
    items = output if isinstance(output, list) else []
    return [item for item in items if data_get(item, "type") == "function_call"]


def reply_is_finished(response: Mapping[str, Any], calls: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the calls of this reply may be handed over: neither the response nor
    one of its calls has a status other than ``completed``. Servers may omit it. In a
    stream the response may say of a call what the call's own event did not."""
    told = function_calls_of(data_get(response, "output"))
    return all(
        status is None or status in ("", "completed")
        for status in (data_get(each, "status") for each in (response, *calls, *told))
    )


def _id_of(item: Mapping[str, Any]) -> str:
    """The id an application knows this call by: its item id, else its call_id.
    Two calls of one reply without an item id must not look like one."""
    for value in (data_get(item, "id"), data_get(item, "call_id")):
        if isinstance(value, str) and not is_empty_id(value):
            return value
    return ""


def map_tool_calls(
    items: Sequence[Mapping[str, Any]],
    finish_reason: FinishReason,
    reasonings: Sequence[Mapping[str, Any]] | None = None,
) -> list[ToolCall]:
    """Build tool calls out of the ``function_call`` items of an output list.

    An item with no item id (servers may omit it) gives a call whose id is its
    call_id, as in a stream: it names no provider item, and pairs by its call_id.
    """
    calls = [
        ToolCall(
            id=_id_of(item),
            name=received_tool_name(data_get(item, "name")),
            arguments=ToolCall.storable_arguments(data_get(item, "arguments")),
            result_id=data_get(item, "call_id"),
            reasoning_id=data_get(reasonings, "0.id"),
            reasoning_summary=data_get(reasonings, "0.summary"),
        )
        for item in items
    ]
    return close_received_calls(calls, finish_reason)


def map_provider_tool_calls(output: Sequence[Mapping[str, Any]]) -> list[ProviderToolCall]:
    """Build provider tool calls out of an output list.

    Anything whose type ends in ``_call`` and is not a ``function_call`` was run
    by the provider itself.
    """
    return [
        ProviderToolCall(
            id=data_get(item, "id"),
            type=data_get(item, "type"),
            status=data_get(item, "status"),
            data=dict(item),
        )
        for item in output
        if _is_provider_tool_call(item)
    ]


def _is_provider_tool_call(item: Mapping[str, Any]) -> bool:
    item_type = data_get(item, "type", "")

    return (
        isinstance(item_type, str) and item_type.endswith("_call") and item_type != "function_call"
    )
