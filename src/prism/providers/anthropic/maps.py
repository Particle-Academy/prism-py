"""Mapping between Prism's value objects and Anthropic's Messages wire shapes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from prism import canonical
from prism._php import data_get, where_not_null
from prism.enums import FinishReason, ToolChoice
from prism.errors import PrismError
from prism.providers.anthropic.replay import replay_content_blocks
from prism.providers.message_guards import plain_attributes, refuse_non_system_prompts
from prism.providers.replay_guards import (
    is_well_formed_id,
    refuse_ambiguous_stored_content,
    refuse_invalid_tool_call_ids,
    refuse_reserved_message_attributes,
)
from prism.tool import Tool
from prism.value_objects import ToolCall
from prism.value_objects.media_file import Document, Image
from prism.value_objects.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
)
from prism.value_objects.replayable_messages import replayable_messages

__all__ = [
    "map_finish_reason",
    "map_messages",
    "map_system",
    "map_tool_calls",
    "map_tool_choice",
    "map_tools",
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
    return _FINISH_REASONS.get(data_get(data, "stop_reason", ""), FinishReason.UNKNOWN)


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
       ONE user turn rather than as several user turns.

    The request built is then checked as Anthropic will pair it: no two
    ``tool_use`` blocks and no two ``tool_result`` blocks share an id, and a
    ``tool_use`` sent with input ``{}`` in place of input that could not be
    sent is answered by a ``tool_result`` naming its id in a later user turn.

    :raises PrismError: ``unknown_message_type``, ``reserved_message_attribute``,
        ``invalid_tool_call_id``, ``unreplayable_stored_content``,
        ``duplicate_tool_call_id``, ``malformed_tool_call_arguments``
    """
    refuse_reserved_message_attributes(messages)
    refuse_invalid_tool_call_ids(messages)
    items: list[dict[str, Any]] = []
    # Every tool_use sent with input {} in place of input that could not be
    # sent, keyed by the block's identity, with the call it stands in for.
    stand_ins: dict[int, tuple[dict[str, Any], ToolCall]] = {}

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
                    **plain_attributes(message.additional_attributes),
                }
            )
        elif isinstance(message, AssistantMessage):
            source = messages[index]
            sources = source.tool_calls if isinstance(source, AssistantMessage) else []
            _append_assistant(message, items, sources, stand_ins)
        elif isinstance(message, ToolResultMessage):
            _append_tool_results(message, items)
        else:
            raise PrismError.unknown_message_type(type(message).__name__)

    _refuse_duplicate_ids(items)
    _refuse_unanswered_stand_ins(items, stand_ins)

    return items


def _blocks_of(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    content = item.get("content")
    return (
        [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    )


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
    for block, source in stand_ins.values():
        at = next(
            (i for i, item in enumerate(items) if any(b is block for b in _blocks_of(item))), -1
        )
        answered = False
        if at != -1:
            for item in items[at + 1 :]:
                blocks = _blocks_of(item)
                if item.get("role") == "user" and any(
                    other.get("type") == "tool_result"
                    and other.get("tool_use_id") == block.get("id")
                    for other in blocks
                ):
                    answered = True
                    break
                if any(
                    other.get("type") == "tool_use" and other.get("id") == block.get("id")
                    for other in blocks
                ):
                    break
        if not answered:
            # Reading the arguments raises the precise refusal.
            source.decoded_arguments()
            raise PrismError.malformed_tool_call_arguments(source.name)


def _replayable_tool_use(block: dict[str, Any]) -> dict[str, Any]:
    """A replayed stored tool_use as it can be sent.

    Input that could not be sent back as written goes as ``{}``, and the block
    is then a stand-in, sent only if the request built answers it.

    :raises PrismError: ``invalid_tool_call_id`` for an id that is not a
        non-empty, well-formed string: it could be neither sent nor paired.
    """
    if block.get("type") != "tool_use":
        return block
    if not is_well_formed_id(block.get("id")) or block.get("id") == "":
        raise PrismError.invalid_tool_call_id()
    stored = ToolCall("", "", ToolCall.storable_arguments(block.get("input")))
    return {**block, "input": {}} if stored.has_malformed_arguments() else block


def _same_input(stored: Any, arguments: dict[str, Any]) -> bool:
    """Whether a stored input is this call's input, canonically, key order included."""
    try:
        return canonical.encode(stored) == canonical.encode(arguments)
    except (TypeError, ValueError):
        return False


def _append_assistant(
    message: AssistantMessage,
    items: list[dict[str, Any]],
    sources: Sequence[ToolCall],
    stand_ins: dict[int, tuple[dict[str, Any], ToolCall]],
) -> None:
    def stand_in(block: dict[str, Any], at: int) -> None:
        # The call as given, before an answered call's unusable arguments were
        # replaced by none.
        source = sources[at] if at < len(sources) else None
        if source is not None and source.has_malformed_arguments():
            stand_ins[id(block)] = (block, source)

    replay = message.additional_content.get("content_blocks")
    if isinstance(replay, list):
        stored = replay_content_blocks(replay)
        refuse_ambiguous_stored_content(stored)
        content: list[dict[str, Any]] = []
        for block in stored:
            sent = _replayable_tool_use(block)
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
        unclaimed = [block for block in content if block.get("type") == "tool_use"]
        for at, tool_call in enumerate(message.tool_calls):
            arguments = tool_call.decoded_arguments()
            found = next(
                (
                    i
                    for i, block in enumerate(unclaimed)
                    if block.get("id") == tool_call.id
                    and block.get("name") == tool_call.name
                    and _same_input(block.get("input"), arguments)
                ),
                -1,
            )
            if found != -1:
                stand_in(unclaimed.pop(found), at)
                continue
            appended = {
                "type": "tool_use",
                "id": tool_call.id,
                "name": tool_call.name,
                "input": arguments,
            }
            stand_in(appended, at)
            content.append(appended)
        if content:
            items.append({"role": "assistant", "content": content})
        return
    content = []
    thinking = message.additional_content.get("thinking")
    signature = message.additional_content.get("thinking_signature")

    # The thinking block goes back FIRST, with its signature. Anthropic requires
    # it on a tool-use turn with thinking on, and refuses a thinking block that
    # has no signature, so without both it is left out (G-57).
    thinking_blocks = message.additional_content.get("thinking_blocks")
    if isinstance(thinking_blocks, list):
        # Replayed as stored, so only what may be there: thinking and
        # redacted_thinking blocks. Anything else would reach the provider
        # without any check.
        # Checked and sent as one plain copy each, so the checks read what the
        # encoder writes.
        if not all(isinstance(block, dict) for block in thinking_blocks):
            raise PrismError.unreplayable_stored_content()
        copied = [dict(block.items()) for block in thinking_blocks]
        if not all(block.get("type") in ("thinking", "redacted_thinking") for block in copied):
            raise PrismError.unreplayable_stored_content()
        refuse_ambiguous_stored_content(copied)
        content.extend(copied)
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


def map_tool_calls(blocks: Sequence[Mapping[str, Any]]) -> list[ToolCall]:
    """Read ``tool_use`` content blocks into tool calls."""
    return [
        ToolCall(
            id=data_get(block, "id", ""),
            name=data_get(block, "name", ""),
            # An object on the wire, unlike the Responses API's JSON string.
            arguments=ToolCall.storable_arguments(data_get(block, "input", {})),
        )
        for block in blocks
    ]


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
        except UnicodeDecodeError as error:
            raise PrismError.unsupported_media(
                "Anthropic",
                "text document",
                f"valid UTF-8, or a mime type that is not text/* -- {error}",
            ) from error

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
