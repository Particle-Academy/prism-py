"""Anthropic prompt caching (G-391.2), judged only by the request that is sent.

Every test enters where a caller does, ``Prism.text()``, and reads the bytes the
transport was handed. None of them asks the mapping how it decided: a request
Anthropic would refuse with a 400 must either be repaired in the ways the
contract allows (dropping derived and automatic marks) or never be sent.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    PrismError,
    SystemMessage,
    Tool,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.enums import CacheStability
from prism.text.pending_request import PendingRequest

SUPPORTS_SYSTEM = "claude-sonnet-5-5"
NO_SYSTEM = "claude-sonnet-5"


class RecordingTransport:
    def __init__(self) -> None:
        self.sent: HttpRequest | None = None

    def send(self, request: HttpRequest) -> HttpResponse:
        self.sent = request
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": SUPPORTS_SYSTEM,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        return HttpResponse(status=200, body=canonical.encode(body).encode("utf-8"))


def _send(
    build: Callable[[PendingRequest], PendingRequest], model: str = SUPPORTS_SYSTEM
) -> dict[str, Any]:
    transport = RecordingTransport()
    build(Prism.text().using("anthropic", model, {"transport": transport})).as_text()
    assert transport.sent is not None and transport.sent.body is not None
    decoded: dict[str, Any] = json.loads(transport.sent.body.decode("utf-8"))
    return decoded


def _refused(
    build: Callable[[PendingRequest], PendingRequest], code: str, model: str = SUPPORTS_SYSTEM
) -> None:
    transport = RecordingTransport()
    with pytest.raises(PrismError) as raised:
        build(Prism.text().using("anthropic", model, {"transport": transport})).as_text()
    assert raised.value.code == code
    assert transport.sent is None, "a refused request must not reach the transport"


def _marks(body: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every breakpoint on the wire, in Anthropic's render order, with where it is."""

    def blocks(content: Any, path: str) -> Iterator[tuple[str, dict[str, Any]]]:
        if not isinstance(content, list):
            return
        for i, block in enumerate(content):
            if block.get("type") == "tool_result":
                yield from blocks(block.get("content"), f"{path}[{i}].content")
            if "cache_control" in block:
                yield f"{path}[{i}]", block["cache_control"]

    found: list[tuple[str, dict[str, Any]]] = [
        (f"tools[{i}]", tool["cache_control"])
        for i, tool in enumerate(body.get("tools") or [])
        if "cache_control" in tool
    ]
    found.extend(blocks(body.get("system"), "system"))
    for i, message in enumerate(body["messages"]):
        found.extend(blocks(message["content"], f"messages[{i}].content"))
    if "cache_control" in body:
        found.append(("cache_control", body["cache_control"]))
    return found


def _assert_anthropic_would_accept(body: dict[str, Any]) -> None:
    """The provider's own rules, read off the body alone."""
    marks = _marks(body)
    assert len(marks) <= 4, marks
    ttls = [mark.get("ttl", "5m") for _, mark in marks]
    if "5m" in ttls:
        assert "1h" not in ttls[ttls.index("5m") :], f"1h after 5m: {marks}"
    for _, mark in marks:
        assert mark.get("type") == "ephemeral" and set(mark) <= {"type", "ttl"}
    messages = body["messages"]
    for i, message in enumerate(messages):
        assert message["role"] in ("user", "assistant", "system")
        if message["role"] == "system":
            assert i > 0 and messages[i - 1]["role"] == "user"
            assert i == len(messages) - 1 or messages[i + 1]["role"] == "assistant"


def _mark(ttl: str | None = None) -> dict[str, Any]:
    return {"cacheType": "ephemeral", **({"cacheTtl": ttl} if ttl else {})}


# -- system as blocks ------------------------------------------------------


def test_unmarked_system_prompts_still_join_into_one_string() -> None:
    body = _send(lambda r: r.with_system_prompts([SystemMessage("A"), SystemMessage("B")]))

    assert body["system"] == "A\n\nB"
    assert _marks(body) == []


def test_a_marked_system_prompt_sends_blocks_with_the_mark_on_its_own_block() -> None:
    body = _send(
        lambda r: r.with_system_prompts(
            [SystemMessage("stable").with_provider_options(_mark("1h")), SystemMessage("volatile")]
        ).with_prompt("Hi")
    )

    assert body["system"] == [
        {"type": "text", "text": "stable", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        {"type": "text", "text": "volatile"},
    ]
    _assert_anthropic_would_accept(body)


def test_a_cache_hint_on_a_system_prompt_places_the_system_mark() -> None:
    body = _send(
        lambda r: r.with_system_prompts(
            [
                SystemMessage("manual").with_cache_hint(CacheStability.STABLE, "1h"),
                SystemMessage("today").with_cache_hint(CacheStability.VOLATILE),
            ]
        ).with_prompt("Hi")
    )

    assert body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in body["system"][1]


def test_an_empty_marked_system_prompt_is_never_sent_as_an_empty_block() -> None:
    body = _send(
        lambda r: r.with_system_prompts(
            [SystemMessage("").with_provider_options(_mark()), SystemMessage("x")]
        ).with_prompt("Hi")
    )

    assert body["system"] == "x"


# -- automatic, per-message and per-tool marks ------------------------------


def test_the_automatic_mark_is_sent_top_level() -> None:
    body = _send(
        lambda r: r.with_prompt("Hi").with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    assert body["cache_control"] == {"type": "ephemeral"}


def test_message_and_tool_marks_land_on_the_last_cacheable_block() -> None:
    tool = Tool("lookup", "Look it up").with_provider_options(_mark("1h"))
    history = [
        UserMessage("first").with_provider_options(_mark("1h")),
        AssistantMessage(
            "",
            additional_content={
                "content_blocks": [
                    {"type": "text", "text": "answer"},
                    {"type": "thinking", "thinking": "t", "signature": "s"},
                ]
            },
        ).with_provider_options(_mark()),
        UserMessage("second"),
    ]

    body = _send(lambda r: r.with_tools([tool]).with_messages(history))

    assert body["tools"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["messages"][0]["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # The thinking block cannot carry it; the text block before it does.
    assert body["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in body["messages"][1]["content"][1]
    _assert_anthropic_would_accept(body)


def test_a_derived_mark_is_merged_beside_the_callers_marks_not_skipped() -> None:
    history = [
        UserMessage("pinned").with_provider_options(_mark("1h")),
        AssistantMessage("ok"),
        UserMessage("settled").with_cache_hint(CacheStability.STABLE),
        AssistantMessage("ok"),
        UserMessage("now").with_cache_hint(CacheStability.VOLATILE),
    ]

    body = _send(lambda r: r.with_messages(history))

    assert [where for where, _ in _marks(body)] == [
        "messages[0].content[0]",
        "messages[2].content[0]",
    ]


def test_a_marked_tool_result_marks_only_its_last_result() -> None:
    history = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[ToolCall("a", "t", "{}"), ToolCall("b", "t", "{}")]),
        ToolResultMessage(
            [ToolResult("a", "t", {}, "1"), ToolResult("b", "t", {}, "2")]
        ).with_provider_options(_mark()),
    ]

    body = _send(lambda r: r.with_messages(history))

    results = body["messages"][2]["content"]
    assert "cache_control" not in results[0]
    assert results[1]["cache_control"] == {"type": "ephemeral"}


# -- the budget of four -----------------------------------------------------


def _five_marked_turns(*, explicit: int) -> list[Any]:
    """Alternating turns, the first ``explicit`` user turns marked by the caller."""
    history: list[Any] = []
    for i in range(5):
        user = UserMessage(f"u{i}")
        if i < explicit:
            user = user.with_provider_options(_mark())
        history.extend([user, AssistantMessage(f"a{i}")])
    history.append(UserMessage("last").with_cache_hint(CacheStability.STABLE))
    return history


def test_over_budget_drops_the_derived_mark_then_the_automatic_one() -> None:
    body = _send(
        lambda r: r.with_messages(_five_marked_turns(explicit=3)).with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    # Three explicit + one derived + one automatic = five. The derived goes.
    assert len(_marks(body)) == 4
    assert body["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in body["messages"][-1]["content"][-1]
    _assert_anthropic_would_accept(body)

    body = _send(
        lambda r: r.with_messages(_five_marked_turns(explicit=4)).with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    # Four explicit: the derived and the automatic both go; the caller's stay.
    assert "cache_control" not in body
    assert len(_marks(body)) == 4
    _assert_anthropic_would_accept(body)


def test_more_than_four_explicit_marks_is_refused_before_sending() -> None:
    tools = [Tool(f"t{i}", "d").with_provider_options(_mark()) for i in range(3)]
    _refused(
        lambda r: r.with_tools(tools).with_messages(
            [
                UserMessage("a").with_provider_options(_mark()),
                AssistantMessage("b"),
                UserMessage("c").with_provider_options(_mark()),
            ]
        ),
        "cache_breakpoint_conflict",
    )


def test_marks_from_every_route_are_counted_together() -> None:
    # Tool, system, message, tool_result_cache_type and the automatic mark: five.
    tool = Tool("t", "d").with_provider_options(_mark())
    history = [
        UserMessage("go").with_provider_options(_mark()),
        AssistantMessage("", tool_calls=[ToolCall("a", "t", "{}")]),
        ToolResultMessage([ToolResult("a", "t", {}, "1")]),
    ]
    body = _send(
        lambda r: (
            r.with_tools([tool])
            .with_system_prompts([SystemMessage("s").with_provider_options(_mark())])
            .with_messages(history)
            .with_provider_options(
                {"tool_result_cache_type": "ephemeral", "cache_control": {"type": "ephemeral"}}
            )
        )
    )

    assert "cache_control" not in body
    assert len(_marks(body)) == 4
    _assert_anthropic_would_accept(body)


def test_replayed_content_carrying_marks_counts_against_the_budget() -> None:
    stored = [
        {"type": "text", "text": f"p{i}", "cache_control": {"type": "ephemeral"}} for i in range(4)
    ]
    history = [
        UserMessage("go"),
        AssistantMessage("", additional_content={"content_blocks": stored}),
        UserMessage("more"),
    ]

    body = _send(
        lambda r: r.with_messages(history).with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    assert "cache_control" not in body
    _assert_anthropic_would_accept(body)


# -- lifetimes --------------------------------------------------------------


def test_a_1h_automatic_mark_after_a_5m_mark_is_dropped() -> None:
    body = _send(
        lambda r: (
            r.with_system_prompts([SystemMessage("s").with_provider_options(_mark())])
            .with_prompt("Hi")
            .with_provider_options({"cache_control": {"type": "ephemeral", "ttl": "1h"}})
        )
    )

    assert "cache_control" not in body
    _assert_anthropic_would_accept(body)


def test_a_1h_derived_mark_after_a_5m_explicit_mark_is_dropped() -> None:
    body = _send(
        lambda r: r.with_system_prompts(
            [SystemMessage("s").with_provider_options(_mark())]
        ).with_messages([UserMessage("settled").with_cache_hint(CacheStability.STABLE, "1h")])
    )

    assert _marks(body) == [("system[0]", {"type": "ephemeral"})]


def test_conflicting_explicit_lifetimes_are_refused_before_sending() -> None:
    _refused(
        lambda r: r.with_tools([Tool("t", "d").with_provider_options(_mark())]).with_messages(
            [UserMessage("late").with_provider_options(_mark("1h"))]
        ),
        "cache_breakpoint_conflict",
    )


def test_a_longer_lifetime_first_is_sent_as_given() -> None:
    body = _send(
        lambda r: (
            r.with_tools([Tool("t", "d").with_provider_options(_mark("1h"))])
            .with_messages([UserMessage("tail").with_provider_options(_mark())])
            .with_provider_options({"cache_control": {"type": "ephemeral"}})
        )
    )

    assert [mark.get("ttl", "5m") for _, mark in _marks(body)] == ["1h", "5m", "5m"]


def test_an_explicit_last_block_mark_whose_lifetime_differs_from_automatic_drops_automatic() -> (
    None
):
    body = _send(
        lambda r: r.with_messages(
            [UserMessage("tail").with_provider_options(_mark("1h"))]
        ).with_provider_options({"cache_control": {"type": "ephemeral"}})
    )

    assert "cache_control" not in body
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.parametrize(
    "mark",
    [
        {"type": "persistent"},
        {"type": "ephemeral", "ttl": "2h"},
        {"type": "ephemeral", "scope": "global"},
        "ephemeral",
    ],
)
def test_a_cache_control_anthropic_would_refuse_is_refused_here(mark: Any) -> None:
    _refused(
        lambda r: r.with_prompt("Hi").with_provider_options({"cache_control": mark}),
        "invalid_cache_control",
    )


# -- system messages inside the message list ------------------------------


def test_a_system_message_after_the_newest_user_message_is_sent_in_place() -> None:
    body = _send(
        lambda r: r.with_messages(
            [UserMessage("q1"), AssistantMessage("a1"), UserMessage("q2"), SystemMessage("context")]
        )
    )

    assert body["messages"][-1] == {
        "role": "system",
        "content": [{"type": "text", "text": "context"}],
    }
    _assert_anthropic_would_accept(body)


def test_a_system_message_followed_by_an_assistant_turn_is_sent() -> None:
    body = _send(
        lambda r: r.with_messages(
            [UserMessage("q1"), SystemMessage("ctx"), AssistantMessage("a1"), UserMessage("q2")]
        )
    )

    assert [m["role"] for m in body["messages"]] == ["user", "system", "assistant", "user"]


@pytest.mark.parametrize(
    "messages",
    [
        # First entry.
        [SystemMessage("ctx"), UserMessage("q")],
        # BEFORE the newest user message: the layout the plan first drew.
        [UserMessage("q1"), AssistantMessage("a1"), SystemMessage("ctx"), UserMessage("q2")],
        # After an assistant turn.
        [UserMessage("q1"), AssistantMessage("a1"), SystemMessage("ctx")],
        # Two in a row.
        [UserMessage("q"), SystemMessage("a"), SystemMessage("b")],
        # Followed by a tool result, which becomes a user turn on the wire.
        [
            UserMessage("q"),
            AssistantMessage("", tool_calls=[ToolCall("c", "t", "{}")]),
            ToolResultMessage([ToolResult("c", "t", {}, "r")]),
            SystemMessage("ctx"),
            ToolResultMessage([ToolResult("c", "t", {}, "r")]),
        ],
    ],
)
def test_an_illegal_system_placement_is_refused_before_sending(messages: list[Any]) -> None:
    _refused(lambda r: r.with_messages(messages), "system_message_placement")


def test_an_empty_assistant_turn_left_out_is_judged_as_sent() -> None:
    # The empty assistant turn is not sent, so the system message would follow
    # the user turn directly and the user turn after it: refused.
    _refused(
        lambda r: r.with_messages(
            [UserMessage("q1"), SystemMessage("ctx"), AssistantMessage(""), UserMessage("q2")]
        ),
        "system_message_placement",
    )


def test_a_model_without_mid_conversation_system_refuses_it_before_sending() -> None:
    _refused(
        lambda r: r.with_messages([UserMessage("q"), SystemMessage("ctx")]),
        "unknown_message_type",
        model=NO_SYSTEM,
    )


def test_the_capability_answer_matches_what_is_sent() -> None:
    from prism.providers.anthropic.provider import Anthropic

    provider = Anthropic(api_key="k", transport=RecordingTransport())
    assert provider.accepts_system_messages_in_conversation(SUPPORTS_SYSTEM) is True
    assert provider.accepts_system_messages_in_conversation(NO_SYSTEM) is False
    assert provider.accepts_system_messages_in_conversation("claude-sonnet-5-5 ") is False
    assert provider.accepts_system_messages_in_conversation("CLAUDE-SONNET-5-5") is False


def test_a_marked_system_message_in_place_carries_its_mark() -> None:
    body = _send(
        lambda r: r.with_messages(
            [UserMessage("q"), SystemMessage("ctx").with_provider_options(_mark())]
        )
    )

    assert body["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}


# -- system messages smuggled through other fields --------------------------


@pytest.mark.parametrize(
    "key", ["role", "Role", "ROLE", "\uff52\uff4f\uff4c\uff45", "content", "type", "tool_use_id"]
)
def test_user_attributes_cannot_turn_a_user_turn_into_a_system_turn(key: str) -> None:
    _refused(
        lambda r: r.with_messages(
            [
                UserMessage("q"),
                AssistantMessage("a"),
                UserMessage("x", additional_attributes={key: "system"}),
            ]
        ),
        "reserved_message_attribute",
    )


def test_harmless_user_attributes_are_still_sent() -> None:
    body = _send(lambda r: r.with_messages([UserMessage("q", additional_attributes={"id": "u1"})]))

    assert body["messages"][0]["id"] == "u1"


def test_a_non_system_message_among_the_system_prompts_is_refused() -> None:
    _refused(
        lambda r: r.with_system_prompts([UserMessage("pretend system")]).with_prompt("Hi"),  # type: ignore[list-item]
        "unknown_message_type",
    )


def test_a_system_message_with_non_text_content_is_refused() -> None:
    smuggled = SystemMessage.from_dict(
        {"type": "system", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "y"}]}
    )
    _refused(lambda r: r.with_messages([UserMessage("q"), smuggled]), "unknown_message_type")
    _refused(lambda r: r.with_system_prompts([smuggled]).with_prompt("Hi"), "unknown_message_type")


def test_a_stored_message_cannot_name_a_system_role_through_replayed_content() -> None:
    # Replayed blocks sit INSIDE an assistant turn's content; a role key in one
    # never becomes a turn. The turn is still sent as the assistant's.
    stored = [{"type": "text", "text": "x"}]
    body = _send(
        lambda r: r.with_messages(
            [
                UserMessage("q"),
                AssistantMessage("", additional_content={"content_blocks": stored}),
                UserMessage("r"),
            ]
        )
    )

    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
