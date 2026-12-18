"""Mapping between Prism's value objects and Anthropic's Messages wire shapes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from prism import canonical
from prism._php import data_get, where_not_null
from prism.cache_marks import StrippedToolOutputMark, report_once
from prism.enums import CacheStability, FinishReason, ToolChoice
from prism.errors import ErrorCode, PrismError
from prism.providers.anthropic.cache import (
    UNCACHEABLE_TYPES,
    DerivedMark,
    PlacedMark,
    answers_a_call,
    cache_control_from,
    hint_ttl,
    is_tool_result_block,
    reported_id,
    tool_output_without_marks,
    with_cache_control,
)
from prism.providers.anthropic.replay import replay_content_blocks
from prism.providers.message_guards import (
    refuse_ambiguous_stored_content,
    refuse_invalid_tool_call_ids,
    refuse_non_system_prompts,
    refuse_reserved_attributes,
    refuse_role_keys,
)
from prism.providers.minted_ids import resolve_tool_call_id
from prism.providers.wire_ids import (
    StoredIds,
    WireForm,
    apply_stored_ids,
    refuse_repeated_wire_ids,
    refuse_unreplayable_calls,
    refuse_unusable_stored_ids,
    unique_wire_ids,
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
from prism.value_objects.replayable_messages import (
    replayable_messages,
    results_in_call_order,
)

__all__ = [
    "SYSTEM_IN_CONVERSATION_MODELS",
    "accepts_system_messages_in_conversation",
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


#: Models that take a ``role: "system"`` message inside ``messages``.
#:
#: These ids, optionally followed by a ``-YYYYMMDD`` date, as in the reference.
#: Anything else is answered "no" and the request is refused locally rather than
#: sent to come back as a 400 (``role 'system' is not supported on this
#: model``). Claude Sonnet 5 is left out: the provider's documentation omits it.
#: Older models that take it are left out as well: they are retired here.
SYSTEM_IN_CONVERSATION_MODELS = frozenset(
    {
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    }
)


_DATED = re.compile(r"(?P<model>[a-z0-9-]+?)(?:-[0-9]{8})?", re.ASCII)

#: What PHP's trim() removes by default, and nothing else: not a form feed and
#: no Unicode space, both of which str.strip() would also remove.
_PHP_TRIM = " \t\n\r\0\x0b"

#: The beta that lets a system message in the list clear itself.
CLEAR_AT_BETA = "mid-conversation-system-clear-at-2026-08-21"


def accepts_system_messages_in_conversation(model: str) -> bool:
    """Whether ``model`` takes a system message inside the message list."""
    if not isinstance(model, str):
        return False
    # Read after PHP's trim(), as the reference and the TypeScript port read it.
    model = model.strip(_PHP_TRIM)
    match = _DATED.fullmatch(model)
    return match is not None and (
        model in SYSTEM_IN_CONVERSATION_MODELS
        or match.group("model") in SYSTEM_IN_CONVERSATION_MODELS
    )


def _system_text(message: SystemMessage) -> str:
    """A system message's text. Anything else is refused, never sent as given."""
    if not isinstance(message.content, str):
        raise PrismError.unknown_message_type(
            "a system message whose content is not text; Anthropic takes text only"
        )
    return message.content


def _derived_index(messages: Sequence[Message]) -> int | None:
    """Where a cache hint puts its one breakpoint: the reference's rule.

    After the last STABLE message that precedes the first VOLATILE one. A
    volatile-first sequence gets none, because nothing stable precedes it.
    """
    breakpoint_at = None
    for index, message in enumerate(messages):
        stability = getattr(message, "cache_stability", None)
        if stability is CacheStability.VOLATILE:
            break
        if stability is CacheStability.STABLE:
            breakpoint_at = index
    return breakpoint_at


def _derived_mark(message: Message) -> DerivedMark:
    """The mark a cache hint derives. Its TTL is normalised: none up to 300s, else ``1h``."""
    return DerivedMark(
        where_not_null({"type": "ephemeral", "ttl": hint_ttl(getattr(message, "cache_ttl", None))})
    )


def map_system(system_prompts: Sequence[SystemMessage]) -> str | list[dict[str, Any]] | None:
    """The top-level ``system`` field, or ``None`` when there is nothing to say.

    With no cache mark, several prompts join with a blank line into one
    string, as this port has always sent them. When any prompt carries a mark
    (``cacheType`` in its provider options, or a cache hint), they go as one
    text block each, so the mark sits on its own prompt and the prompts after it
    stay outside the cached prefix. An empty prompt is left out either way:
    Anthropic refuses an empty text block.
    """
    refuse_non_system_prompts(system_prompts)
    prompts = [prompt for prompt in system_prompts if _system_text(prompt)]
    derived = _derived_index(prompts)
    marks = [
        cache_control_from(prompt) or (_derived_mark(prompt) if index == derived else None)
        for index, prompt in enumerate(prompts)
    ]

    if not prompts:
        return None

    if all(mark is None for mark in marks):
        return "\n\n".join(prompt.content for prompt in prompts)

    return [
        {"type": "text", "text": prompt.content, **({"cache_control": mark} if mark else {})}
        for prompt, mark in zip(prompts, marks, strict=True)
    ]


def map_messages(
    messages: Sequence[Message],
    *,
    system_in_conversation: bool = False,
    tool_result_cache_type: Any = None,
    dropped: list[StrippedToolOutputMark] | None = None,
) -> list[dict[str, Any]]:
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

    A system message in the list is sent as a mid-conversation
    ``role: "system"`` turn only when ``system_in_conversation`` says the model
    takes one, and only where Anthropic accepts it: after a user turn, and
    either last or followed by an assistant turn. Anywhere else it is refused
    before anything is sent.

    Cache marks: a message's ``cacheType`` goes on its own last block that can
    carry one; ``tool_result_cache_type`` on the last tool result; and one
    breakpoint is DERIVED from cache hints. These are merged, not skipped when
    another is present. The limit of four is settled on the whole body later.

    A system message in the list carries no cache mark: an explicit
    ``cacheType`` on one is refused, and a cache hint on one takes part in the
    stability walk (a volatile one ends the stable prefix) without a mark ever
    being placed on it. Its ``clearAt`` provider option, ``next_user_message``
    only, is sent as ``clear_at``.

    The marks stripped from replayed server and MCP tool results are appended
    to ``dropped`` when it is given, one per mark, for the request's report.

    :raises PrismError: ``unknown_message_type``, ``misplaced_system_message``,
        ``invalid_cache_control``, ``unsupported_provider_action``,
        ``reserved_message_attribute``
    """
    items: list[dict[str, Any]] = []
    # Where the derived breakpoint goes: (turn, block) of the last block the
    # last STABLE message contributed before the first VOLATILE one. Recorded
    # as each message is mapped, because a later tool result can merge into the
    # same turn and move what "its last block" would mean.
    derived: tuple[int, int, Message] | None = None
    volatile_seen = False
    # Each replayed stored tool_use sent with input {} in place of input that
    # could not be sent: its wire id and its tool name.
    stand_ins: list[tuple[Any, str]] = []

    # Every call and result under an id of its own (see prism.providers.wire_ids).
    checked = results_in_call_order(refuse_invalid_tool_call_ids(messages))
    # One refusal order over the whole request: unusable ids, then stored
    # content that cannot be read as checked, then pairing, then a stored call
    # nothing holds or answers.
    refuse_unusable_stored_ids(checked, WireForm.ANTHROPIC)
    for message in checked:
        if isinstance(message, AssistantMessage):
            _refuse_unreadable_stored(message)
    view = unique_wire_ids(checked, WireForm.ANTHROPIC)
    for index, message in enumerate(replayable_messages(view.messages)):
        explicit = cache_control_from(message) if isinstance(message, _MARKABLE) else None
        # Tagged as placed through the cache API, so a tool-result block's own
        # mark is told apart from one inside tool output.
        mark = None if explicit is None else PlacedMark(explicit)
        before = (len(items), len(items[-1]["content"]) if items else 0)

        if isinstance(message, SystemMessage):
            if not system_in_conversation:
                # Anthropic refuses a system role on this model. Silently
                # demoting it to a user turn would change what the model was
                # told, so it is refused here, before the provider can 400.
                raise PrismError.unknown_message_type(
                    "a system message in the message list; this model takes it only as a "
                    "system prompt"
                )
            items.append(_system_item(message, mark))
        elif isinstance(message, UserMessage):
            refuse_reserved_attributes(message.additional_attributes)
            items.append(
                {
                    "role": "user",
                    # Text leads, then images, then documents -- the reference's
                    # order.
                    "content": with_cache_control(
                        [
                            {"type": "text", "text": message.text()},
                            *(_map_image(image) for image in message.images()),
                            *(_map_document(document) for document in message.documents()),
                        ],
                        mark,
                    ),
                    **message.additional_attributes,
                }
            )
        elif isinstance(message, AssistantMessage):
            _append_assistant(
                message,
                items,
                mark,
                dropped,
                view.stored.get(index),
                view.appended.get(index),
                stand_ins,
            )
        elif isinstance(message, ToolResultMessage):
            _append_tool_results(message, items, mark)
        else:
            raise PrismError.unknown_message_type(type(message).__name__)

        stability = getattr(message, "cache_stability", None)
        if stability is CacheStability.VOLATILE:
            volatile_seen = True
        elif (
            stability is CacheStability.STABLE
            and not volatile_seen
            and items
            and not isinstance(message, SystemMessage)
        ):
            after = (len(items), len(items[-1]["content"]))
            if after != before:
                derived = (len(items) - 1, after[1] - 1, message)

    if derived is not None:
        _mark_derived(items[derived[0]], derived[1], _derived_mark(derived[2]))

    if tool_result_cache_type:
        _mark_last_tool_result(items, tool_result_cache_type)

    _check_system_placement(items)
    refuse_repeated_wire_ids(items)
    _refuse_unanswered_stand_ins(items, stand_ins)
    refuse_unreplayable_calls(view)

    return items


def _replayable_tool_use(
    block: dict[str, Any], stand_ins: list[tuple[Any, str]] | None
) -> dict[str, Any]:
    """A replayed stored tool_use as it can be sent.

    Input that could not be sent back as written goes as ``{}``, and the block
    is then a stand-in, sent only if a later tool_result answers it.
    """
    if block.get("type") != "tool_use":
        return block
    stored = ToolCall("", "", ToolCall.storable_arguments(block.get("input")))
    if not stored.has_malformed_arguments():
        return block
    name = block.get("name")
    if stand_ins is not None:
        stand_ins.append((block.get("id"), name if isinstance(name, str) else ""))
    return {**block, "input": {}}


def _refuse_unanswered_stand_ins(
    items: Sequence[Mapping[str, Any]], stand_ins: Sequence[tuple[Any, str]]
) -> None:
    """Each stand-in is answered by a tool_result naming its id in a later turn.

    Checked on the request built, whose ids are each used once.

    :raises PrismError: ``malformed_tool_call_arguments``
    """

    def blocks(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        content = item.get("content")
        if not isinstance(content, list):
            return []
        return [block for block in content if isinstance(block, Mapping)]

    for wire_id, name in stand_ins:
        at = next(
            (
                i
                for i, item in enumerate(items)
                if any(b.get("type") == "tool_use" and b.get("id") == wire_id for b in blocks(item))
            ),
            len(items),
        )
        if not any(
            b.get("type") == "tool_result" and b.get("tool_use_id") == wire_id
            for item in items[at + 1 :]
            for b in blocks(item)
        ):
            raise PrismError.malformed_tool_call_arguments(name)


_MARKABLE = (UserMessage, AssistantMessage, ToolResultMessage, SystemMessage)


def _placement(detail: str) -> PrismError:
    return PrismError(ErrorCode.MISPLACED_SYSTEM_MESSAGE, f"Anthropic refuses this: {detail}.")


def _system_item(message: SystemMessage, mark: Mapping[str, Any] | None) -> dict[str, Any]:
    """A mid-conversation system turn: text only, never marked, optionally turn-scoped."""
    text = _system_text(message)
    if not text:
        raise _placement("a system message in the message list must not be empty")
    if mark is not None:
        # The reference refuses it. A clear_at message with a mark is a 400, and
        # the breakpoint belongs on the user turn before it.
        raise PrismError(
            ErrorCode.INVALID_CACHE_CONTROL,
            "A system message in the message list cannot carry a cacheType mark; put the "
            "mark on the user message before it.",
        )
    item: dict[str, Any] = {"role": "system", "content": [{"type": "text", "text": text}]}
    clear_at = message.provider_option("clearAt")
    if clear_at is not None:
        if clear_at != "next_user_message":
            raise PrismError.unsupported_provider_action(
                "A clearAt other than next_user_message", "Anthropic"
            )
        item["clear_at"] = clear_at
    return item


def needs_clear_at_beta(body: Mapping[str, Any]) -> bool:
    """Whether the built body sends a system message that clears itself."""
    return any(
        isinstance(item, Mapping) and item.get("role") == "system" and "clear_at" in item
        for item in body.get("messages") or []
    )


def _ends_in_server_tool_use(item: Mapping[str, Any]) -> bool:
    content = item.get("content")
    return (
        item.get("role") == "assistant"
        and isinstance(content, list)
        and bool(content)
        and isinstance(content[-1], Mapping)
        and content[-1].get("type") == "server_tool_use"
    )


def _check_system_placement(items: Sequence[Mapping[str, Any]]) -> None:
    """Anthropic's rule for a ``role: "system"`` turn, on the turns actually built.

    Checked on the built list rather than on the messages, so a tool result
    merged into a user turn, or an empty assistant turn left out, is judged as
    it will be sent.
    """
    for index, item in enumerate(items):
        if item.get("role") != "system":
            continue
        previous = items[index - 1] if index > 0 else None
        if previous is None or (
            previous.get("role") != "user" and not _ends_in_server_tool_use(previous)
        ):
            raise _placement(
                "a system message in the message list must follow a user turn, or an "
                "assistant turn ending in server tool use"
            )
        if index + 1 < len(items) and items[index + 1].get("role") != "assistant":
            raise _placement(
                "a system message in the message list must be last, or be followed by an "
                "assistant turn"
            )


def _mark_derived(item: dict[str, Any], last: int, mark: Mapping[str, Any]) -> None:
    """Put the DERIVED mark on the last block at or before ``last`` that can carry one.

    A block that already carries a mark keeps it: the caller's mark wins, and
    the two would be one breakpoint anyway.
    """
    content = item["content"]
    for index in range(last, -1, -1):
        block = content[index]
        if isinstance(block, Mapping) and block.get("type") not in UNCACHEABLE_TYPES:
            if "cache_control" not in block:
                content[index] = {**block, "cache_control": mark}
            return


def _mark_last_tool_result(items: list[dict[str, Any]], cache_type: Any) -> None:
    """The reference's ``tool_result_cache_type``: the last tool-result turn's last block."""
    for item in reversed(items):
        content = item.get("content")
        if (
            item.get("role") == "user"
            and isinstance(content, list)
            and content
            and isinstance(content[0], Mapping)
            and content[0].get("type") == "tool_result"
        ):
            content[-1] = {**content[-1], "cache_control": PlacedMark({"type": cache_type})}
            return


def _without_own_marks(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Replayed blocks without the ``cache_control`` they were stored with.

    A replayed reply is the provider's content: its own marks never carry the
    host's caching intent, so they go before the caller's ``cacheType`` is
    applied. ONLY that key goes; every other field, a thinking block's
    signature among them, stays as stored, key order included, as Anthropic
    refuses altered thinking.

    A block that answers a call (see ``answers_a_call``) keeps it here: its
    own mark is tool output, stripped and reported with the rest.
    """
    return [
        dict(block.items())
        if answers_a_call(block)
        else {key: value for key, value in block.items() if key != "cache_control"}
        for block in blocks
    ]


def _replayed_tool_output_without_marks(
    blocks: list[dict[str, Any]], owner: Any, dropped: list[StrippedToolOutputMark] | None = None
) -> None:
    """Server and MCP tool results replayed from a stored turn are tool output too.

    Every ``cache_control`` in them goes, the block's own one included (it
    came with the stored content, not through the cache API); runs before the
    caller's own mark is applied, so that one is kept. Each block is replaced
    by its plain copy. The marks are reported once per stored turn, type and
    ``tool_use_id``, however often the turn is sent (a tool loop sends it on
    every step), as particle-academy/prism reports them.
    """
    for index, block in enumerate(blocks):
        if not is_tool_result_block(block):
            continue
        removed = [0]
        blocks[index] = tool_output_without_marks(block, removed)
        kind = str(block.get("type"))
        tool_id = reported_id(block)
        report_once(owner, kind, tool_id, removed[0])
        if dropped is not None:
            dropped.extend(StrippedToolOutputMark(kind, tool_id) for _ in range(removed[0]))


def _refuse_unreadable_stored(message: AssistantMessage) -> None:
    """The checks on a message's stored content that do not depend on pairing.

    :raises PrismError: ``unreplayable_stored_content``
    """
    replay = message.additional_content.get("content_blocks")
    if isinstance(replay, list):
        if not all(isinstance(block, Mapping) for block in replay):
            raise PrismError.unreplayable_stored_content()
        content_blocks = replay_content_blocks(replay)
        refuse_ambiguous_stored_content(content_blocks)
        refuse_role_keys(content_blocks)
        return
    if isinstance(message.additional_content.get("thinking_blocks"), list):
        stored = message.additional_content["thinking_blocks"]
        if not all(
            isinstance(block, Mapping) and block.get("type") in ("thinking", "redacted_thinking")
            for block in stored
        ):
            raise PrismError.unreplayable_stored_content()
        refuse_ambiguous_stored_content(stored)
        refuse_role_keys(stored)


def _append_assistant(
    message: AssistantMessage,
    items: list[dict[str, Any]],
    mark: Mapping[str, Any] | None = None,
    dropped: list[StrippedToolOutputMark] | None = None,
    wire_ids: StoredIds | None = None,
    unheld: Sequence[ToolCall] | None = None,
    stand_ins: list[tuple[Any, str]] | None = None,
) -> None:
    replay = message.additional_content.get("content_blocks")
    if isinstance(replay, list):
        if not all(isinstance(block, Mapping) for block in replay):
            raise PrismError.unreplayable_stored_content()
        content_blocks = replay_content_blocks(replay)
        # Checked on what is replayed, as prism-ts checks it.
        refuse_ambiguous_stored_content(content_blocks)
        refuse_role_keys(content_blocks)
        content_blocks = _without_own_marks(content_blocks)
        _replayed_tool_output_without_marks(content_blocks, message, dropped)
        # Renamed after the marks are reported, which name the stored ids.
        apply_stored_ids(content_blocks, wire_ids)
        content_blocks = [_replayable_tool_use(block, stand_ins) for block in content_blocks]
        # Each call no stored block holds, after them.
        content_blocks.extend(_tool_use(call) for call in unheld or ())
        if content_blocks:
            items.append({"role": "assistant", "content": with_cache_control(content_blocks, mark)})
        return
    content: list[dict[str, Any]] = []
    thinking = message.additional_content.get("thinking")
    signature = message.additional_content.get("thinking_signature")

    # The thinking block goes back FIRST, with its signature. Anthropic requires
    # it on a tool-use turn with thinking on, and refuses a thinking block that
    # has no signature, so without both it is left out (G-57).
    if isinstance(message.additional_content.get("thinking_blocks"), list):
        # Replayed as stored, so only what may be there: thinking and
        # redacted_thinking blocks. Anything else (a tool_use, a tool_result)
        # would reach the provider without any check.
        stored = message.additional_content["thinking_blocks"]
        if not all(
            isinstance(block, Mapping) and block.get("type") in ("thinking", "redacted_thinking")
            for block in stored
        ):
            raise PrismError.unreplayable_stored_content()
        refuse_ambiguous_stored_content(stored)
        refuse_role_keys(stored)
        content.extend(_without_own_marks(stored))
    elif isinstance(thinking, str) and isinstance(signature, str):
        content.append({"type": "thinking", "thinking": thinking, "signature": signature})

    # Text next. Anthropic reads blocks in order, and a tool_use ahead of the
    # reasoning that led to it reads as a model that decided first and explained
    # afterwards.
    if message.content:
        content.append({"type": "text", "text": message.content})

    content.extend(_tool_use(tool_call) for tool_call in message.tool_calls)

    # A turn with neither text nor tool calls contributes nothing — Anthropic
    # rejects an empty content array.
    if content:
        items.append({"role": "assistant", "content": with_cache_control(content, mark)})


def _tool_use(tool_call: ToolCall) -> dict[str, Any]:
    return {
        "type": "tool_use",
        # The CALL id. Anthropic echoes it back on the matching tool_result and
        # rejects a mismatch rather than ignoring it.
        "id": tool_call.id,
        "name": tool_call.name,
        # An OBJECT, not a JSON string. The Responses API takes a document
        # nested inside a document; Anthropic takes the arguments themselves.
        "input": tool_call.decoded_arguments(),
    }


def _append_tool_results(
    message: ToolResultMessage, items: list[dict[str, Any]], mark: Mapping[str, Any] | None = None
) -> None:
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

    # Only the LAST result carries the message's mark, as in the reference.
    blocks = with_cache_control(blocks, mark)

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

    A tool's ``cacheType``/``cacheTtl`` provider options place a breakpoint on
    it, as in the reference: a mark on the last tool caches the whole list.
    """
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters_as_schema(),
            **({"cache_control": mark} if (mark := cache_control_from(tool)) else {}),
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
            id=resolve_tool_call_id(data_get(block, "id"), "anthropic"),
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
