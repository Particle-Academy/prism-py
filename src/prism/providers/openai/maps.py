"""Mapping Prism's value objects onto the OpenAI Responses wire shapes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from prism import canonical
from prism._php import data_get, is_truthy, strval
from prism.enums import FinishReason, ToolChoice
from prism.errors import PrismError
from prism.providers.message_guards import plain_attributes, refuse_non_system_prompts
from prism.providers.openai.replay import replayable_items
from prism.providers.replay_guards import (
    is_well_formed_id,
    refuse_ambiguous_stored_content,
    refuse_invalid_tool_call_ids,
    refuse_reserved_message_attributes,
)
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
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "map_finish_reason",
    "map_messages",
    "map_provider_tool_calls",
    "map_tool_calls",
    "map_tool_choice",
    "map_tools",
    "resolve_finish_reason",
]


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------


def map_messages(
    messages: Sequence[Message],
    system_prompts: Sequence[SystemMessage] = (),
) -> list[dict[str, Any]]:
    """Build the ``input`` array.

    System prompts are PREPENDED to the message list rather than carried in a
    separate field, and the roles are shaped differently in the same payload: a
    system message maps to a bare string ``content``, a user message to a list
    of parts.

    Tool calls and results pair on ``call_id``: a call's result id, or its own
    id when it has none. Every result is checked against the calls of the
    request and sent under the call_id of the one call it names, and the request
    is checked as built: no two function_calls or outputs share a call_id, and
    a function_call sent with ``{}`` in place of arguments that could not be
    parsed has an output sent under its call_id after it.

    :raises PrismError: ``unknown_message_type``, ``reserved_message_attribute``,
        ``invalid_tool_call_id``, ``unreplayable_stored_content``,
        ``duplicate_tool_call_id``, ``unresolved_tool_result``,
        ``malformed_tool_call_arguments``
    """
    refuse_non_system_prompts(system_prompts)
    refuse_reserved_message_attributes(messages)
    refuse_invalid_tool_call_ids(messages)
    _refuse_shared_tool_call_ids(messages)
    mapped: list[dict[str, Any]] = []
    emitted: list[_Emitted] = []
    outputs: list[tuple[dict[str, Any], ToolResult]] = []

    for message in [*system_prompts, *messages]:
        if isinstance(message, UserMessage):
            mapped.append(_map_user_message(message))
        elif isinstance(message, AssistantMessage):
            _map_assistant_message(message, mapped, emitted)
        elif isinstance(message, ToolResultMessage):
            for result in message.tool_results:
                # The call_id is resolved once every call of the request is known.
                item = {
                    "type": "function_call_output",
                    "call_id": None,
                    "output": _stringify_output(result.result),
                }
                mapped.append(item)
                outputs.append((item, result))
        elif isinstance(message, SystemMessage):
            mapped.append({"role": "system", "content": message.content})
        else:
            raise PrismError.unknown_message_type(type(message).__name__)

    for item, result in outputs:
        item["call_id"] = _resolve_result_call_id(result, emitted)
    _refuse_duplicate_call_ids(mapped)
    _replay_malformed_only_when_answered(mapped, emitted, [item for item, _ in outputs])

    return mapped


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


def _wire(value: Any) -> str:
    """A value as the request writes it."""
    try:
        return canonical.encode(value)
    except (TypeError, ValueError):
        return repr(value)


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
        for call in message.tool_calls:
            if call.id == "":
                continue
            if call.id in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(call.id)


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
            if key == "id" and (not isinstance(value, str) or value == ""):
                continue
            written = _wire(value)
            if written in seen:
                raise PrismError.duplicate_tool_call_id()
            seen.add(written)


def _replay_malformed_only_when_answered(
    items: Sequence[dict[str, Any]], emitted: Sequence[_Emitted], outputs: Sequence[dict[str, Any]]
) -> None:
    """A function_call sent with ``{}`` must have an output under its call_id after it.

    :raises PrismError: ``malformed_tool_call_arguments``
    """
    position = {id(item): index for index, item in enumerate(items)}
    for entry in emitted:
        if entry.malformed is None:
            continue
        at = position[id(entry.item)]
        if any(
            output.get("call_id") == entry.wire and position[id(output)] > at for output in outputs
        ):
            continue
        # Reading the arguments raises the precise refusal.
        entry.malformed.decoded_arguments()
        raise PrismError.malformed_tool_call_arguments(entry.malformed.name)


def _resolve_result_call_id(result: ToolResult, emitted: Sequence[_Emitted]) -> str:
    """The call_id a tool result is sent with, never another call's.

    With a result id: when a call in the request has the id the result names,
    that call must be sent under the result id, and no call with another id may
    be. When no call has that id and none is sent under the result id, it is
    passed through, for a request answering calls the server already holds.

    Without a result id, the result takes the call_id of the ONE function_call
    holding the call whose id it names. No call, several calls, or an id that is
    another function_call's call_id is refused.

    :raises PrismError: ``unresolved_tool_result``
    """
    named = [entry for entry in emitted if entry.holds and entry.call_id == result.tool_call_id]
    result_id = result.tool_call_result_id
    if result_id is not None:
        if result_id == "":
            raise PrismError.unresolved_tool_result()
        if named and not any(entry.wire == result_id for entry in named):
            raise PrismError.unresolved_tool_result()
        if any(
            entry.wire == result_id and not (entry.holds and entry.call_id == result.tool_call_id)
            for entry in emitted
        ):
            raise PrismError.unresolved_tool_result()
        return result_id
    if len(named) != 1:
        raise PrismError.unresolved_tool_result()
    call = named[0]
    if any(entry is not call and entry.wire == result.tool_call_id for entry in emitted):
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

    Arguments that cannot be parsed match only arguments that cannot either.
    """
    if item.get("name") != call.name:
        return False
    if call.has_malformed_arguments() or stored_malformed:
        return call.has_malformed_arguments() and stored_malformed
    expected = canonical.encode(call.decoded_arguments())
    stored = item.get("arguments")
    if not isinstance(stored, str):
        return False
    try:
        decoded = ToolCall("", "", ToolCall.storable_arguments(stored)).decoded_arguments()
        return canonical.encode(decoded) == expected
    except (PrismError, TypeError, ValueError):
        return False


def _call_id_of(call: ToolCall) -> str:
    """A call's result id, or its own id when it has none (stream and chat calls)."""
    return call.result_id if call.result_id is not None else call.id


def _function_call_item(call: ToolCall) -> dict[str, Any]:
    """A function_call for a call this package sends itself.

    A call with no result id (stream and Chat Completions calls) carries no
    item id: its id is a call_id, not a Responses item id. An empty id is no
    item id either.
    """
    item: dict[str, Any] = {}
    if call.result_id is not None and call.id != "":
        item["id"] = call.id
    item["call_id"] = _call_id_of(call)
    item["type"] = "function_call"
    item["name"] = call.name
    # A JSON STRING, not an object: the arguments are double-encoded on this
    # API. Arguments that cannot be parsed go out as {} once answered;
    # otherwise the request is refused.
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
        **plain_attributes(message.additional_attributes),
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
    message: AssistantMessage, mapped: list[dict[str, Any]], emitted: list[_Emitted]
) -> None:
    replay = message.additional_content.get("output_items")
    if isinstance(replay, list) and replay:
        _map_replayed_items(message, replay, mapped, emitted)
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
) -> None:
    """Stored output items, as stored, then every call they do not hold.

    A stored function_call holds a call only when it IS that call (same name,
    same canonical arguments). A call with a result id is held by the item whose
    call_id is that result id; a call with none, among the items left, first by
    one whose call_id is its id (as the stream stores it), then by one whose
    item id is its id. Each item holds one call at most. A call no item holds
    goes after the items, so every output that follows has its function_call.

    :raises PrismError: ``unreplayable_stored_content``, ``invalid_tool_call_id``
    """
    malformed_stored: dict[int, ToolCall] = {}
    stored = replayable_items(replay)
    refuse_ambiguous_stored_content(stored)
    replayed: list[dict[str, Any]] = []
    for item in stored:
        if item.get("type") != "function_call":
            replayed.append(item)
            continue
        # Sent and answered under its call_id, so one that is not well-formed
        # text cannot be sent or paired as stored: refused, not guessed at.
        if not is_well_formed_id(item.get("call_id")):
            raise PrismError.invalid_tool_call_id()
        item_id = item.get("id")
        if isinstance(item_id, str) and not is_well_formed_id(item_id):
            raise PrismError.invalid_tool_call_id()
        # An item id that is not a non-empty string is no item id: left out.
        base = (
            item
            if isinstance(item_id, str) and item_id != ""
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

    unclaimed = [item for item in replayed if item.get("type") == "function_call"]
    held: dict[int, dict[str, Any]] = {}

    def claim(at: int, call: ToolCall, key: str, value: Any) -> None:
        """The first unclaimed item whose ``key`` is ``value`` and which IS ``call``."""
        for index, item in enumerate(unclaimed):
            call_id = item.get("call_id")
            if (
                isinstance(call_id, str)
                and call_id != ""
                and item.get(key) == value
                and _is_same_call(item, call, id(item) in malformed_stored)
            ):
                held[at] = unclaimed.pop(index)
                return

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

    for item in unclaimed:
        emitted.append(
            _Emitted(item, False, None, item.get("call_id"), malformed_stored.get(id(item)))
        )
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

    for call in calls:
        groups.setdefault(call.reasoning_id or "", []).append(call)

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


def resolve_finish_reason(status: str, item_type: str | None = None) -> FinishReason:
    """Map an output item's status and type onto a finish reason."""
    if status in ("incomplete", "length"):
        return FinishReason.LENGTH
    if status == "failed":
        return FinishReason.ERROR
    if status == "completed":
        if item_type == "function_call":
            return FinishReason.TOOL_CALLS
        if item_type == "message":
            return FinishReason.STOP
        return (
            FinishReason.TOOL_CALLS
            if str(item_type or "").endswith("_call")
            else FinishReason.UNKNOWN
        )

    return FinishReason.UNKNOWN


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

    return resolve_finish_reason(
        data_get(data, "output.{last}.status", ""),
        data_get(data, "output.{last}.type", ""),
    )


def map_tool_calls(
    items: Sequence[Mapping[str, Any]],
    reasonings: Sequence[Mapping[str, Any]] | None = None,
) -> list[ToolCall]:
    """Build tool calls out of the ``function_call`` items of an output list."""
    return [
        ToolCall(
            id=data_get(item, "id"),
            name=data_get(item, "name"),
            arguments=ToolCall.storable_arguments(data_get(item, "arguments")),
            result_id=data_get(item, "call_id"),
            reasoning_id=data_get(reasonings, "0.id"),
            reasoning_summary=data_get(reasonings, "0.summary"),
        )
        for item in items
    ]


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
