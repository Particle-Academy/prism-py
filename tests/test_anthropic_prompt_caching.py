"""Anthropic prompt caching, judged only by the request that is sent.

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


def test_over_budget_drops_the_automatic_mark_then_the_last_derived_one() -> None:
    body = _send(
        lambda r: r.with_messages(_five_marked_turns(explicit=3)).with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    # Shapes row 3. Three explicit + one derived + one automatic = five: the
    # automatic mark goes first, and the derived one stays.
    assert len(_marks(body)) == 4
    assert "cache_control" not in body
    assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    _assert_anthropic_would_accept(body)

    body = _send(
        lambda r: r.with_messages(_five_marked_turns(explicit=4)).with_provider_options(
            {"cache_control": {"type": "ephemeral"}}
        )
    )

    # Four explicit: the automatic and then the derived go; the caller's stay.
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


def test_replayed_content_carrying_marks_spends_none_of_the_budget() -> None:
    # A replayed reply's own marks are dropped before anything is placed: the
    # provider's content never carries the host's caching intent.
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

    assert body["cache_control"] == {"type": "ephemeral"}
    assert len(_marks(body)) == 1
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
            AssistantMessage("", tool_calls=[ToolCall("c", "t", "{}"), ToolCall("d", "t", "{}")]),
            ToolResultMessage([ToolResult("c", "t", {}, "r")]),
            SystemMessage("ctx"),
            # Its own call's result: a second result for "c" is refused first.
            ToolResultMessage([ToolResult("d", "t", {}, "r")]),
        ],
    ],
)
def test_an_illegal_system_placement_is_refused_before_sending(messages: list[Any]) -> None:
    _refused(lambda r: r.with_messages(messages), "misplaced_system_message")


def test_an_empty_assistant_turn_left_out_is_judged_as_sent() -> None:
    # The empty assistant turn is not sent, so the system message would follow
    # the user turn directly and the user turn after it: refused.
    _refused(
        lambda r: r.with_messages(
            [UserMessage("q1"), SystemMessage("ctx"), AssistantMessage(""), UserMessage("q2")]
        ),
        "misplaced_system_message",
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
    # Read after PHP's trim(), as the reference and the TypeScript port read it.
    assert provider.accepts_system_messages_in_conversation("claude-sonnet-5-5 ") is True
    assert provider.accepts_system_messages_in_conversation("CLAUDE-SONNET-5-5") is False


def test_a_system_message_in_place_with_an_explicit_mark_is_refused() -> None:
    # Shapes row 14.
    _refused(
        lambda r: r.with_messages(
            [UserMessage("q"), SystemMessage("ctx").with_provider_options(_mark())]
        ),
        "invalid_cache_control",
    )


def test_a_hint_on_a_system_message_in_place_never_marks_it() -> None:
    body = _send(
        lambda r: r.with_messages(
            [
                UserMessage("q").with_cache_hint(CacheStability.STABLE),
                SystemMessage("ctx").with_cache_hint(CacheStability.STABLE),
            ]
        )
    )

    assert "cache_control" not in body["messages"][1]["content"][0]
    # The stable user turn before it takes the derived mark instead.
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_a_volatile_system_message_in_place_ends_the_stable_prefix() -> None:
    body = _send(
        lambda r: r.with_messages(
            [
                UserMessage("q1"),
                SystemMessage("ctx").with_cache_hint(CacheStability.VOLATILE),
                AssistantMessage("a"),
                UserMessage("q2").with_cache_hint(CacheStability.STABLE),
            ]
        )
    )

    assert _marks(body) == []


def test_clear_at_is_sent_with_its_beta() -> None:
    transport = RecordingTransport()
    Prism.text().using(
        "anthropic", SUPPORTS_SYSTEM, {"transport": transport, "beta_features": "other-beta"}
    ).with_messages(
        [
            UserMessage("q"),
            SystemMessage("ctx").with_provider_options({"clearAt": "next_user_message"}),
        ]
    ).as_text()

    assert transport.sent is not None and transport.sent.body is not None
    body = json.loads(transport.sent.body.decode("utf-8"))
    assert body["messages"][-1]["clear_at"] == "next_user_message"
    assert transport.sent.headers["anthropic-beta"] == (
        "other-beta,mid-conversation-system-clear-at-2026-08-21"
    )


def test_no_clear_at_leaves_the_configured_beta_untouched() -> None:
    transport = RecordingTransport()
    Prism.text().using(
        "anthropic", SUPPORTS_SYSTEM, {"transport": transport, "beta_features": "a, b"}
    ).with_messages([UserMessage("q"), SystemMessage("ctx")]).as_text()

    assert transport.sent is not None
    assert transport.sent.headers["anthropic-beta"] == "a, b"


@pytest.mark.parametrize("value", ["next_turn", "", "NEXT_USER_MESSAGE", True])
def test_clear_at_with_another_value_is_refused(value: Any) -> None:
    # Shapes row 15.
    _refused(
        lambda r: r.with_messages(
            [UserMessage("q"), SystemMessage("ctx").with_provider_options({"clearAt": value})]
        ),
        "unsupported_provider_action",
    )


def test_an_empty_system_message_in_place_is_refused() -> None:
    _refused(
        lambda r: r.with_messages([UserMessage("q"), SystemMessage("")]),
        "misplaced_system_message",
    )


def test_a_system_message_after_server_tool_use_is_sent() -> None:
    stored = [
        {"type": "text", "text": "searching"},
        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"q": "x"}},
    ]
    body = _send(
        lambda r: r.with_messages(
            [
                UserMessage("q"),
                AssistantMessage("", additional_content={"content_blocks": stored}),
                SystemMessage("ctx"),
            ]
        )
    )

    assert body["messages"][-1]["role"] == "system"


@pytest.mark.parametrize("edge", [" ", "\t", "\n", "\r", "\0", "\x0b"])
def test_the_model_is_read_after_trimming_exactly_what_php_trim_removes(edge: str) -> None:
    from prism.providers.anthropic.provider import Anthropic

    provider = Anthropic(api_key="k", transport=RecordingTransport())
    assert provider.accepts_system_messages_in_conversation(f"{edge}{edge}claude-opus-5-5{edge}")
    assert provider.accepts_system_messages_in_conversation(f" claude-opus-5-5-20261201{edge}")


@pytest.mark.parametrize("edge", ["\f", "\u00a0", "\u2028", "\u3000", "\ufeff", "\u200b"])
def test_the_model_keeps_what_php_trim_does_not_remove(edge: str) -> None:
    # Not str.strip(): it would also remove a form feed and Unicode spaces,
    # which PHP's trim() leaves, so the ports would disagree on these.
    from prism.providers.anthropic.provider import Anthropic

    provider = Anthropic(api_key="k", transport=RecordingTransport())
    assert provider.accepts_system_messages_in_conversation(f"{edge}claude-opus-5-5") is False
    assert provider.accepts_system_messages_in_conversation(f"claude-opus-5-5{edge}") is False


@pytest.mark.parametrize(
    ("model", "accepted"),
    [
        ("claude-opus-5-5-20261201", True),
        ("claude-sonnet-5-5-20261201", True),
        ("claude-sonnet-5-20261201", False),
        ("claude-sonnet-5", False),
        ("claude-opus-5-5-2026120", False),
        ("claude-opus-5-5-202612011", False),
        ("claude-opus-5-5-latest", False),
        ("anthropic.claude-opus-5-5", False),
    ],
)
def test_the_allowlist_takes_a_date_suffix_and_nothing_else(model: str, accepted: bool) -> None:
    from prism.providers.anthropic.provider import Anthropic

    provider = Anthropic(api_key="k", transport=RecordingTransport())
    assert provider.accepts_system_messages_in_conversation(model) is accepted


# -- a system role carried in other fields ----------------------------------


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
    system_with_blocks = SystemMessage.from_dict(
        {"type": "system", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "y"}]}
    )
    _refused(
        lambda r: r.with_messages([UserMessage("q"), system_with_blocks]), "unknown_message_type"
    )
    _refused(
        lambda r: r.with_system_prompts([system_with_blocks]).with_prompt("Hi"),
        "unknown_message_type",
    )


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


# -- the proposed parity rows -------------


def test_row_1_five_explicit_message_marks_are_refused() -> None:
    history: list[Any] = []
    for i in range(5):
        history.extend([UserMessage(f"u{i}").with_provider_options(_mark()), AssistantMessage("a")])
    _refused(lambda r: r.with_messages(history[:-1]), "cache_breakpoint_conflict")


def test_row_2_four_explicit_and_one_derived_drops_the_derived() -> None:
    history: list[Any] = []
    for i in range(4):
        history.extend([UserMessage(f"u{i}").with_provider_options(_mark()), AssistantMessage("a")])
    history.append(UserMessage("settled").with_cache_hint(CacheStability.STABLE))

    body = _send(lambda r: r.with_messages(history))

    assert len(_marks(body)) == 4
    assert "cache_control" not in body["messages"][-1]["content"][-1]


@pytest.mark.parametrize(
    ("ttl", "wire"), [("3600", "1h"), ("1h", "1h"), ("300", None), ("5m", None)]
)
def test_row_16_a_hint_ttl_is_normalised(ttl: str, wire: str | None) -> None:
    body = _send(
        lambda r: r.with_messages(
            [UserMessage("settled").with_cache_hint(CacheStability.STABLE, ttl)]
        )
    )

    expected = {"type": "ephemeral", **({"ttl": wire} if wire else {})}
    assert body["messages"][0]["content"][0]["cache_control"] == expected


def test_an_explicit_cache_ttl_is_passed_through_as_written() -> None:
    body = _send(lambda r: r.with_messages([UserMessage("x").with_provider_options(_mark("1h"))]))

    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_row_19_no_derived_tag_reaches_the_body() -> None:
    from prism.providers.anthropic.cache import DerivedMark
    from prism.providers.anthropic.request_body import build_request_body
    from prism.text.request import Request

    request = Request(
        model=SUPPORTS_SYSTEM,
        system_prompts=[SystemMessage("s").with_cache_hint(CacheStability.STABLE)],
        messages=[UserMessage("u").with_cache_hint(CacheStability.STABLE)],
    )
    body = build_request_body(request)

    def walk(value: Any) -> Iterator[Any]:
        yield value
        if isinstance(value, dict):
            for item in value.values():
                yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)

    assert len(_marks(body)) == 2
    assert not any(isinstance(value, DerivedMark) for value in walk(body))


def test_every_drop_is_logged_with_kind_location_and_rule(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="prism"):
        _send(
            lambda r: r.with_messages(_five_marked_turns(explicit=4)).with_provider_options(
                {"cache_control": {"type": "ephemeral"}}
            )
        )

    lines = [record.getMessage() for record in caplog.records]
    assert lines == [
        "Anthropic cache breakpoint dropped: kind=automatic location=cache_control rule=breakpoint_limit",
        "Anthropic cache breakpoint dropped: kind=derived location=messages.10.content.0 rule=breakpoint_limit",
    ]


# -- data that only looks like a mark --------------------------------------


def test_a_cache_control_key_in_tool_arguments_is_data_not_a_breakpoint() -> None:
    # A model chose these arguments. Counted as marks, five of them would get
    # every later replay of the conversation refused.
    arguments = {f"k{i}": {"cache_control": {"type": "ephemeral"}} for i in range(5)}
    stored = [{"type": "tool_use", "id": "c1", "name": "t", "input": arguments}]
    history = [
        UserMessage("q"),
        AssistantMessage("", additional_content={"content_blocks": stored}),
        ToolResultMessage([ToolResult("c1", "t", {}, "r")]),
    ]

    body = _send(lambda r: r.with_messages(history))

    assert body["messages"][1]["content"][0]["input"] == arguments
    assert _marks(body) == []


def test_a_tool_parameter_named_cache_control_is_not_a_breakpoint() -> None:
    tools = [Tool(f"t{i}", "d").with_string_parameter("cache_control", "x") for i in range(5)]

    body = _send(lambda r: r.with_tools(tools).with_prompt("Hi"))

    assert all("cache_control" in tool["input_schema"]["properties"] for tool in body["tools"])


def test_deeply_nested_stored_content_does_not_exhaust_the_stack() -> None:
    nested: dict[str, Any] = {"type": "text", "text": "leaf"}
    for _ in range(5000):
        nested = {"type": "wrapper", "content": [nested]}
    stored = [{"type": "web_search_tool_result", "tool_use_id": "s", "content": [nested]}]

    from prism.providers.anthropic.cache import settle_breakpoints

    body = {"messages": [{"role": "assistant", "content": stored}]}
    # Refused as PHP refuses it (past 480 levels), not a RecursionError.
    with pytest.raises(PrismError) as refused:
        settle_breakpoints(body)
    assert refused.value.code == "invalid_tool_output"


def test_settling_never_modifies_the_callers_stored_content() -> None:
    inner = {"type": "web_search_result", "url": "u", "cache_control": None}
    stored = [{"type": "web_search_tool_result", "tool_use_id": "s", "content": [inner]}]
    history = [
        UserMessage("q"),
        AssistantMessage("", additional_content={"content_blocks": stored}),
    ]
    history.append(UserMessage("r"))

    _send(lambda r: r.with_messages(history))

    assert inner == {"type": "web_search_result", "url": "u", "cache_control": None}


# -- tool output is data -------------------------------------
#
# A cache_control arriving inside what a tool returned is stripped before the
# wire, reported, never counted against the four and never a refusal. A mark
# the caller placed through the cache API on a tool-result message stays
# explicit.


def _every_mark(body: dict[str, Any]) -> list[Any]:
    """Every cache_control key anywhere in the body, tool inputs and schemas aside."""
    found: list[Any] = []

    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "cache_control":
                    found.append(item)
                elif key not in ("input", "input_schema"):
                    walk(item)

    walk(body.get("tools"))
    walk(body.get("system"))
    walk(body.get("messages"))
    if "cache_control" in body:
        found.append(body["cache_control"])
    return found


def _five_marks() -> list[dict[str, Any]]:
    return [
        {
            "type": "web_search_result",
            "url": f"https://example.test/{i}",
            "title": "t",
            "encrypted_content": "e",
            "cache_control": {"type": "ephemeral"},
        }
        for i in range(5)
    ]


def _searched(content: Any, own: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    result: dict[str, Any] = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": content,
    }
    if own is not None:
        result["cache_control"] = own
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_1",
            "name": "web_search",
            "input": {"query": "q"},
        },
        result,
        {"type": "text", "text": "found"},
    ]


def _caller_budget(request: PendingRequest) -> PendingRequest:
    return request.with_tools([Tool("a", "d").with_provider_options(_mark())]).with_system_prompts(
        [SystemMessage("s").with_provider_options(_mark())]
    )


def test_a_local_tools_returned_cache_control_is_stripped_never_a_breakpoint() -> None:
    output = {"rows": _five_marks(), "cache_control": {"type": "ephemeral"}}
    history = [
        UserMessage("q").with_provider_options(_mark()),
        AssistantMessage("", tool_calls=[ToolCall("a", "t", "{}")]),
        ToolResultMessage([ToolResult("a", "t", {}, output)]),
        AssistantMessage("r"),
        UserMessage("n").with_provider_options(_mark()),
    ]

    body = _send(lambda r: _caller_budget(r).with_messages(history))

    _assert_anthropic_would_accept(body)
    assert len(_every_mark(body)) == 4
    block = body["messages"][2]["content"][0]
    # Stripped on every provider before mapping, so not even as text.
    assert isinstance(block["content"], str) and "cache_control" not in block["content"]
    assert "https://example.test/4" in block["content"]


def test_marks_nested_in_replayed_server_tool_output_are_stripped_and_never_refused() -> None:
    stored = _searched(_five_marks())
    before = json.loads(json.dumps(stored))
    history = [
        UserMessage("q").with_provider_options(_mark()),
        AssistantMessage("found", additional_content={"content_blocks": stored}),
        UserMessage("n").with_provider_options(_mark()),
    ]

    body = _send(lambda r: _caller_budget(r).with_messages(history))

    _assert_anthropic_would_accept(body)
    # Only the caller's four reach the wire.
    assert len(_every_mark(body)) == 4
    sent = body["messages"][1]["content"][1]
    assert sent["type"] == "web_search_tool_result"
    assert ["cache_control" in row for row in sent["content"]] == [False] * 5
    assert sent["content"][0]["url"] == "https://example.test/0"
    # The caller's stored content, nested dicts included, is untouched.
    assert stored == before


def test_a_mark_stored_on_a_replayed_tool_result_block_itself_is_stripped() -> None:
    stored = _searched([], {"type": "ephemeral", "ttl": "1h"})
    before = json.loads(json.dumps(stored))
    history = [
        UserMessage("q"),
        AssistantMessage("found", additional_content={"content_blocks": stored}),
        UserMessage("n"),
    ]

    body = _send(lambda r: r.with_messages(history))

    assert _every_mark(body) == []
    assert stored == before


def test_the_callers_explicit_tool_result_marks_stay_and_its_own_fifth_is_refused() -> None:
    calls = [UserMessage("q"), AssistantMessage("", tool_calls=[ToolCall("a", "t", "{}")])]
    kept = _send(
        lambda r: r.with_messages(
            [
                *calls,
                ToolResultMessage(
                    [ToolResult("a", "t", {}, {"rows": _five_marks()})]
                ).with_provider_options(_mark()),
            ]
        )
    )
    assert kept["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral"}

    by_option = _send(
        lambda r: r.with_messages(
            [*calls, ToolResultMessage([ToolResult("a", "t", {}, "x")])]
        ).with_provider_options({"tool_result_cache_type": "ephemeral"})
    )
    assert by_option["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Tool output never rescues the caller from its own fifth mark.
    _refused(
        lambda r: _caller_budget(r).with_messages(
            [
                UserMessage("q").with_provider_options(_mark()),
                AssistantMessage(
                    "found", additional_content={"content_blocks": _searched(_five_marks())}
                ),
                UserMessage("n").with_provider_options(_mark()),
                AssistantMessage("r"),
                UserMessage("again").with_provider_options(_mark()),
            ]
        ),
        "cache_breakpoint_conflict",
    )


def test_a_cache_api_mark_on_a_turn_ending_in_server_tool_output_stays() -> None:
    stored = _searched(_five_marks())[:2]
    before = json.loads(json.dumps(stored))
    history = [
        UserMessage("q"),
        AssistantMessage("", additional_content={"content_blocks": stored}).with_provider_options(
            _mark()
        ),
        UserMessage("n"),
    ]

    body = _send(lambda r: r.with_messages(history))

    _assert_anthropic_would_accept(body)
    assert body["messages"][1]["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert len(_every_mark(body)) == 1
    assert stored == before


def test_a_stripped_tool_output_mark_reaches_the_consumer_at_the_tool_result_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The ruling: stripped marks are recorded out of band, counted and REPORTED.
    # The consumer's channel here is the "prism" logger: one record per
    # tool-result block with its count (a tool chooses how many marks it
    # returns, and must not choose how many log lines), named at the block.
    history = [
        UserMessage("q"),
        AssistantMessage("found", additional_content={"content_blocks": _searched(_five_marks())}),
        UserMessage("n"),
    ]
    with caplog.at_level("WARNING", logger="prism"):
        _send(lambda r: r.with_messages(history))

    lines = [record.getMessage() for record in caplog.records]
    assert lines == [
        'Prism: dropped 5 tool_output cache breakpoint(s) from "web_search_tool_result" '
        '"srvtoolu_1" (tool output is data and never places a breakpoint).'
    ]


def test_tool_output_nested_100k_levels_deep_is_refused_at_once() -> None:
    import time

    from prism.providers.anthropic.cache import settle_breakpoints

    deep: dict[str, Any] = {"type": "web_search_result", "cache_control": {"type": "ephemeral"}}
    for _ in range(100_000):
        deep = {"type": "wrapper", "content": [deep]}
    stored = [{"type": "web_search_tool_result", "tool_use_id": "s", "content": [deep]}]
    body = {"messages": [{"role": "assistant", "content": stored}]}

    started = time.monotonic()
    with pytest.raises(PrismError) as refused:
        settle_breakpoints(body)
    assert refused.value.code == "invalid_tool_output"
    assert time.monotonic() - started < 5


def test_content_nested_100k_levels_deep_beside_tool_output_is_walked_in_linear_time() -> None:
    import time

    from prism.providers.anthropic.cache import StrippedToolOutputMark, settle_breakpoints

    deep: dict[str, Any] = {"type": "web_search_result", "cache_control": {"type": "ephemeral"}}
    deep = {"type": "wrapper", "content": [deep]}
    other: dict[str, Any] = {"leaf": "x"}
    for _ in range(100_000):
        other = {"nested": [other]}
    stored = [
        {"type": "web_search_tool_result", "tool_use_id": "s", "content": [deep]},
        {"type": "container_upload", "file_id": "f", "extra": other},
    ]
    body = {
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": stored}]
    }

    started = time.monotonic()
    dropped = settle_breakpoints(body)
    # A path built at every level is quadratic: minutes at this depth.
    assert time.monotonic() - started < 5
    assert dropped == [StrippedToolOutputMark("web_search_tool_result", "s")]
