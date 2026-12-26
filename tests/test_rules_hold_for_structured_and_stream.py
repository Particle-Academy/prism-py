"""What a text request refuses, a structured and a streamed request refuse too.

Each row has its conversation from the tests of the rule, which drive it as a
text request. It is refused with the same code, and nothing is sent. A tool
call a structured reply holds must name its tool, as in a text reply.

Assertions read only the refusal code and the request count.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from tests import test_answers_that_record_an_arguments_error as answers
from tests import test_fallback_calls as fallback
from tests import test_replay_guards_wire as wire
from tests import test_stored_call_key_order_anthropic as anthropic_call
from tests import test_stored_call_key_order_openai as openai_call
from tests import test_stored_calls_held as held
from tests import test_stored_fallback_turn_replay as switched
from tests.fallback_shapes import DECLINED, T2, answered, parse
from tests.name_fakes import ABSENT, Reply
from tests.replay_wire import _MODELS, _SCHEMA, ROUTES, _config, send
from tests.test_an_id_used_again_in_a_later_step import as_stored, pairs
from tests.test_tool_names_at_receipt import FINISH

from prism import AssistantMessage, Prism, ToolCall, ToolResultMessage, UserMessage
from prism.errors import PrismError
from prism.value_objects.messages import Message

both_entries = pytest.mark.parametrize("entry", ["structured", "stream"])


def refused(route: str, messages: list[Message], entry: str) -> tuple[str | None, int]:
    outcome = send(route, messages, entry=entry)
    return outcome.refused, outcome.requests


# ---------------------------------------------------------------------------
# Ids
# ---------------------------------------------------------------------------


@both_entries
@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_an_id_two_turns_of_one_step_share_is_sent_as_stored(route: str, entry: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", [wire._call("call_0", "{bad")]),
        UserMessage("skip"),
        AssistantMessage("", [wire._call("call_0")]),
        ToolResultMessage([wire._result("call_0")]),
        UserMessage("x"),
    ]
    assert pairs(route, send(route, messages, entry=entry)) == as_stored(messages)


@both_entries
@pytest.mark.parametrize("route", ["chat_completions", "mistral"])
def test_an_id_two_calls_of_a_turn_share_is_sent_as_stored(route: str, entry: str) -> None:
    calls = [wire._call("call_0", "{bad"), wire._call("call_0")]
    messages = wire._turn(calls, [wire._result("call_0")])
    assert pairs(route, send(route, messages, entry=entry)) == as_stored(messages)


@both_entries
@pytest.mark.parametrize(
    "ids",
    [
        pytest.param({"id": "fc_1"}, id="absent-call-id"),
        pytest.param({"id": "fc_1", "call_id": None}, id="null-call-id"),
        pytest.param({"id": "fc_1", "call_id": 3}, id="numeric-call-id"),
        pytest.param({"id": "fc_1", "call_id": "c" + wire.HIGH}, id="surrogate-call-id"),
        pytest.param({"id": "fc" + wire.LOW, "call_id": "c"}, id="surrogate-item-id"),
    ],
)
def test_openai_a_stored_function_call_whose_ids_cannot_be_sent_is_refused(
    ids: dict[str, Any], entry: str
) -> None:
    item = {"type": "function_call", **ids, "name": "f", "arguments": "{}"}
    call, result = wire._call("fc_1", result_id="call_1"), wire._result("fc_1", "call_1")
    messages = wire._turn([call], [result], {"output_items": [item]})
    assert refused("openai", messages, entry) == ("invalid_tool_call_id", 0)


@both_entries
@pytest.mark.parametrize(
    "ids",
    [
        pytest.param({}, id="absent"),
        pytest.param({"id": None}, id="null"),
        pytest.param({"id": ""}, id="empty"),
        pytest.param({"id": 1}, id="number"),
        pytest.param({"id": "t" + wire.HIGH}, id="surrogate"),
    ],
)
def test_anthropic_a_stored_tool_use_whose_id_cannot_be_sent_is_refused(
    ids: dict[str, Any], entry: str
) -> None:
    block = {"type": "tool_use", **ids, "name": "f", "input": {}}
    messages = wire._turn([wire._call("a")], [wire._result("a")], {"content_blocks": [block]})
    assert refused("anthropic", messages, entry) == ("invalid_tool_call_id", 0)


# ---------------------------------------------------------------------------
# Stored content that holds no call of its turn
# ---------------------------------------------------------------------------

UNREPLAYABLE = ("unreplayable_stored_content", 0)
MALFORMED_TOOL_USE = {"type": "tool_use", "id": "toolu_x", "name": "f", "input": "{bad"}


@both_entries
def test_anthropic_a_stored_malformed_tool_use_nothing_answers_is_refused(entry: str) -> None:
    stored = {"content_blocks": [MALFORMED_TOOL_USE]}
    messages = [UserMessage("q"), AssistantMessage("", [], stored), UserMessage("x")]
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
def test_anthropic_a_stored_malformed_tool_use_no_call_holds_is_refused_though_answered(
    entry: str,
) -> None:
    stored = {"content_blocks": [MALFORMED_TOOL_USE]}
    result = ToolResultMessage([wire._result("toolu_x")])
    messages = [UserMessage("q"), AssistantMessage("", [], stored), result]
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
def test_a_stored_tool_use_no_call_holds_is_refused_whatever_answers_it(entry: str) -> None:
    _, result = answers.pair("anthropic", 1, "lookup", "{bad", answers.NOT_JSON("lookup"))
    messages = [
        UserMessage("q"),
        AssistantMessage("", [], answers.stored_content("anthropic")),
        ToolResultMessage([result]),
        UserMessage("e"),
    ]
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
def test_openai_a_stored_malformed_function_call_nothing_answers_is_refused(entry: str) -> None:
    item = {
        "type": "function_call",
        "id": "fc_x",
        "call_id": "call_x",
        "name": "f",
        "arguments": "{bad",
    }
    stored = {"output_items": [item]}
    messages = [UserMessage("q"), AssistantMessage("", [], stored), UserMessage("x")]
    assert refused("openai", messages, entry) == UNREPLAYABLE


@both_entries
@pytest.mark.parametrize(
    "block",
    [
        pytest.param({"type": "tool_use", "id": "toolu_9", "name": "f", "input": {}}, id="call"),
        pytest.param({"type": "text", "text": "t"}, id="text"),
        pytest.param(
            {"type": "thinking", "thinking": "t", "signature": "s", "SIGNATURE": "z"},
            id="two-signatures",
        ),
        pytest.param("not a block", id="not-a-block"),
    ],
)
def test_anthropic_thinking_blocks_hold_only_thinking(block: Any, entry: str) -> None:
    stored = {"thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "s"}, block]}
    messages = wire._turn([wire._call("toolu_1")], [wire._result("toolu_1")], stored)
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_a_stored_copy_of_the_call_with_an_ordinary_answer_goes_with_no_arguments(
    route: str, entry: str
) -> None:
    pairs = [answers.pair(route, 1, "lookup", "{bad", "r")]
    messages = answers.turn(pairs, answers.stored_content(route))
    outcome = send(route, messages, entry=entry)
    assert answers.sent(route, outcome) == ([{}], ["r"])


# ---------------------------------------------------------------------------
# A stored call that is not the turn's call
# ---------------------------------------------------------------------------


@both_entries
@pytest.mark.parametrize(
    ("route", "messages", "code"),
    [
        pytest.param(
            "anthropic",
            lambda stored, given: anthropic_call.turn(anthropic_call.stored_call(stored), given),
            "duplicate_tool_call_id",
            id="anthropic",
        ),
        pytest.param(
            "openai",
            lambda stored, given: openai_call.turn(openai_call.stored_call(stored), given),
            "unreplayable_stored_content",
            id="openai",
        ),
    ],
)
@pytest.mark.parametrize(
    ("stored", "given"),
    [
        pytest.param({"l": [2, 1]}, {"l": [1, 2]}, id="a-list-in-another-order"),
        pytest.param({"b": 2, "a": 2}, {"a": 2, "b": 1}, id="a-different-value"),
        pytest.param({"b": 1, "a": 2, "c": 0}, {"a": 2, "b": 1}, id="a-key-more"),
        pytest.param({"a": True}, {"a": 1}, id="true-against-1"),
        pytest.param({"a": False}, {"a": 0}, id="false-against-0"),
        pytest.param({"a": "1"}, {"a": 1}, id="text-against-a-number"),
        pytest.param({"a": 2, "b": None}, {"a": 2}, id="null-against-a-missing-key"),
        pytest.param(
            {"o": {"l": [2, 1]}}, {"o": {"l": [1, 2]}}, id="a-nested-list-in-another-order"
        ),
    ],
)
def test_a_stored_call_whose_arguments_differ_is_not_the_turns_call_and_is_refused(
    stored: dict[str, Any],
    given: dict[str, Any],
    route: str,
    messages: Callable[[dict[str, Any], dict[str, Any]], list[Message]],
    code: str,
    entry: str,
) -> None:
    assert refused(route, messages(stored, given), entry) == (code, 0)


@both_entries
def test_a_stored_function_call_carrying_another_items_id_for_a_call_with_a_result_id_is_refused(
    entry: str,
) -> None:
    call = ToolCall("fc_1", "lookup", {"q": "a"}, "call_1")
    messages = held.turn(call, [held.stored("fc_2", "call_1", '{"q":"a"}')])
    assert refused("openai", messages, entry) == UNREPLAYABLE


def _another_stored_call(call: ToolCall) -> list[Message]:
    first = ToolCall("x", "lookup", {"q": "a"})
    items = [held.stored("fc_x", "x", '{"q":"a"}'), held.stored("fc_x")]
    return [
        held.user(),
        AssistantMessage("", [first, call], {"output_items": items}),
        ToolResultMessage([held.answer(first), held.answer(call)]),
        held.user("e"),
    ]


REASONING = {"type": "reasoning", "summary": []}
MESSAGE = {
    "type": "message",
    "id": "msg_0",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "a"}],
}


@both_entries
@pytest.mark.parametrize("call", held.NO_ITEM)
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            lambda call: held.two_calls(call, [held.stored("fc_1")]), id="another-calls-id"
        ),
        pytest.param(
            lambda call: held.two_calls(call, [held.stored("call_1")]),
            id="another-calls-result-id",
        ),
        pytest.param(
            lambda call: held.two_calls(call, [{**REASONING, "id": "rs_1"}, held.stored("rs_1")]),
            id="a-reasoning-item-of-the-turn",
        ),
        pytest.param(_another_stored_call, id="another-stored-call-of-the-turn"),
        pytest.param(
            lambda call: held.turn(
                call,
                [
                    {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                    held.stored("ws_1"),
                ],
            ),
            id="a-provider-run-item-of-the-turn",
        ),
        pytest.param(
            lambda call: (
                held.earlier([{**REASONING, "id": "rs_0"}]) + held.turn(call, [held.stored("rs_0")])
            ),
            id="an-earlier-reasoning-item",
        ),
        pytest.param(
            lambda call: held.earlier([MESSAGE]) + held.turn(call, [held.stored("msg_0")]),
            id="an-earlier-message-item",
        ),
    ],
)
def test_an_item_id_the_request_uses_elsewhere_holds_no_call_that_names_no_item(
    messages: Callable[[ToolCall], list[Message]], call: ToolCall, entry: str
) -> None:
    assert refused("openai", messages(call), entry) == UNREPLAYABLE


# ---------------------------------------------------------------------------
# A turn another model took over
# ---------------------------------------------------------------------------


@both_entries
def test_a_stored_turn_claiming_a_call_whose_tool_use_sits_before_the_fallback_is_refused(
    entry: str,
) -> None:
    message = parse(DECLINED).messages[-1]
    calls = [ToolCall("toolu_1", "lookup", {"q": "a"}), *message.tool_calls]
    stored = {**message.additional_content, "content_blocks": DECLINED}
    messages = answered(AssistantMessage(message.content, calls, stored))
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
def test_a_stored_reply_that_does_not_say_which_model_made_a_call_is_refused(entry: str) -> None:
    messages = switched._stored(switched.FALLBACK)
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
@pytest.mark.parametrize(
    "results",
    [
        pytest.param(["toolu_1", "toolu_2"], id="beside-the-serving-result"),
        pytest.param(["toolu_1"], id="alone-serving-call-kept"),
    ],
)
def test_a_stored_turn_that_switched_models_is_refused_whatever_answers_it(
    results: list[str], entry: str
) -> None:
    messages = fallback._stored_by_earlier_versions(["toolu_2"], results)
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
def test_a_result_for_the_declined_call_is_refused_and_never_sent(entry: str) -> None:
    messages = fallback._stored_by_earlier_versions([], ["toolu_1"])
    assert refused("anthropic", messages, entry) == ("unresolved_tool_result", 0)


def _dropped(block: dict[str, Any]) -> list[Message]:
    blocks = [block, {"type": "fallback"}, {"type": "text", "text": "again"}, T2]
    return fallback._turn_with(blocks, ToolCall("toolu_2", "lookup", {"q": "b"}))


@both_entries
@pytest.mark.parametrize(
    ("kind", "name"),
    [
        pytest.param("tool_use", "other", id="tool-use"),
        pytest.param("server_tool_use", "web_search", id="provider-run"),
    ],
)
def test_a_dropped_call_reusing_a_call_id_of_the_step_is_refused(
    kind: str, name: str, entry: str
) -> None:
    messages = _dropped({"type": kind, "id": "toolu_2", "name": name, "input": {}})
    assert refused("anthropic", messages, entry) == UNREPLAYABLE


@both_entries
@pytest.mark.parametrize(
    "block_id",
    [
        pytest.param("", id="empty"),
        pytest.param("\u200b", id="U+200B"),
        pytest.param(5, id="number"),
    ],
)
def test_a_dropped_tool_use_must_carry_a_usable_id(block_id: Any, entry: str) -> None:
    messages = _dropped({"type": "tool_use", "id": block_id, "name": "lookup", "input": {}})
    assert refused("anthropic", messages, entry) == ("invalid_tool_call_id", 0)


# ---------------------------------------------------------------------------
# A received call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(ABSENT, id="absent"),
        pytest.param(None, id="null"),
        pytest.param(5, id="number"),
        pytest.param(["lookup"], id="list"),
        pytest.param("", id="empty"),
        pytest.param("\u200b", id="U+200B"),
        pytest.param("\u200b\u00a0 ", id="mixed-invisible"),
    ],
)
def test_a_call_with_no_usable_name_in_a_structured_reply_is_refused(route: str, name: Any) -> None:
    provider = "openai" if route == "chat_completions" else route
    config = _config(route, Reply(route, name, FINISH[route]))  # type: ignore[arg-type]
    pending = Prism.structured().with_schema(_SCHEMA)
    pending.using(provider, _MODELS[route], config).with_prompt("p")
    with pytest.raises(PrismError) as raised:
        pending.as_structured()
    assert raised.value.code == "invalid_tool_call_id"
