"""A stored tool call with no name and no arguments is left out of the request, with its result.

Read from the body of the request that follows. The conversation given is not changed.
"""

from __future__ import annotations

import json
from itertools import permutations
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    Message,
    Prism,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.schema import ObjectSchema, StringSchema
from prism.structured import StructuredPendingRequest
from prism.value_objects.replayable_messages import replayable_messages

SCHEMA = ObjectSchema("output", "The output", (StringSchema("result", "Result"),), ("result",))
ROUTES = ["anthropic", "mistral", "chat", "responses"]
ASK, NEXT = UserMessage("ask"), UserMessage("next")
PAY = ToolCall("call00001", "pay", '{"v": 1}', "call00001")
PAID = ToolResult("call00001", "pay", {"v": 1}, "paid", "call00001")


def empty(call_id: str = "", arguments: Any = "") -> ToolCall:
    return ToolCall(call_id, "", arguments)


def unnamed(call_id: str = "") -> ToolResult:
    return ToolResult(call_id, "", {}, "nothing")


class RequestRecordedError(Exception):
    """The request is recorded, and goes no further."""


class RecordingTransport:
    def __init__(self) -> None:
        self.sent: list[HttpRequest] = []

    def send(self, request: HttpRequest) -> Any:
        self.sent.append(request)
        raise RequestRecordedError

    stream = send


def flat(item: dict[str, Any]) -> list[list[Any]]:
    """One message or item of a request: who says what, each call, each result."""
    if item.get("type") == "function_call":
        return [["call", item["call_id"], item["name"]]]
    if item.get("type") == "function_call_output":
        return [["result", item["call_id"], item["output"]]]
    if item["role"] == "tool":
        return [["result", item["tool_call_id"], item["content"]]]
    content = item.get("content") or []
    parts = [{"text": content}] if isinstance(content, str) else content
    said: list[list[Any]] = []
    for part in parts:
        if part.get("type") == "tool_use":
            said.append(["call", part["id"], part["name"]])
        elif part.get("type") == "tool_result":
            said.append(["result", part["tool_use_id"], part["content"]])
        else:
            said.append([item["role"], part.get("text", part.get("type"))])
    for call in item.get("tool_calls") or []:
        said.append(["call", call["id"], call["function"]["name"]])
    return said or [[item["role"], ""]]


def sent(route: str, *messages: Message, more: bool = True, way: str = "text") -> list[list[Any]]:
    transport = RecordingTransport()
    config: dict[str, Any] = {"api_key": "k", "transport": transport, "stream_transport": transport}
    if route == "chat":
        config["api_format"] = "chat_completions"
    provider = "openai" if route in ("chat", "responses") else route
    asked = (
        (Prism.structured().with_schema(SCHEMA) if way == "structured" else Prism.text())
        .using(provider, "m", config)
        .with_messages([ASK, *messages, *[NEXT][: int(more)]])
    )
    with pytest.raises(RequestRecordedError):
        if isinstance(asked, StructuredPendingRequest):
            asked.as_structured()
        elif way == "stream":
            list(asked.as_stream())
        else:
            asked.as_text()
    [request] = transport.sent
    body = json.loads(request.body or b"")
    return [line for item in body.get("messages") or body["input"] for line in flat(item)]


@pytest.mark.parametrize("call_id", ["", "made00001"], ids=["no id", "an id"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_call_without_a_name_and_arguments_is_left_out(route: str, call_id: str) -> None:
    assert sent(route, AssistantMessage("hello", [empty(call_id)])) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("call_id", ["", "made00001"], ids=["no id", "an id"])
@pytest.mark.parametrize("route", ROUTES)
def test_its_result_goes_with_it_and_another_call_keeps_its_own(route: str, call_id: str) -> None:
    turn = AssistantMessage("", [empty(call_id), PAY, empty("made00002")])
    results = ToolResultMessage([unnamed(call_id), PAID, unnamed("made00002")])
    assert sent(route, turn, results) == [
        ["user", "ask"],
        ["call", "call00001", "pay"],
        ["result", "call00001", "paid"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("arguments", [None, "{}", {}], ids=repr)
def test_no_arguments_in_another_spelling(arguments: Any) -> None:
    turn = AssistantMessage("hello", [empty(arguments=arguments)])
    assert sent("anthropic", turn) == [["user", "ask"], ["assistant", "hello"], ["user", "next"]]


@pytest.mark.parametrize(
    ("route", "call_id", "result_id"),
    [
        ("anthropic", "toolu_01B1QKSKsPNbnNZUvseVk81J", None),
        ("chat", "call_Rt3Lq9Mn2Op7Yw4Xc8Ad1Ze6", None),
        ("responses", "fc_0d2e3f4a5b6c7d8e9f0a1b2c", "call_Rt3Lq9Mn2Op7Yw4Xc8Ad1Ze6"),
    ],
)
def test_an_id_from_the_provider_does_not_keep_it(
    route: str, call_id: str, result_id: str | None
) -> None:
    turn = AssistantMessage("hello", [ToolCall(call_id, "", "{}", result_id)])
    results = ToolResultMessage([ToolResult(call_id, "", {}, "nothing", result_id)])
    assert sent(route, turn, results) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["user", "next"],
    ]


def test_only_a_message_emptied_here_is_left_out() -> None:
    before: list[Message] = [AssistantMessage(""), ToolResultMessage([])]
    turn = [AssistantMessage("", [empty()]), ToolResultMessage([unnamed()])]
    assert replayable_messages([ASK, *before, *turn, NEXT]) == [ASK, *before, NEXT]


def test_a_message_that_holds_nothing_else_is_left_out() -> None:
    for route in ROUTES:
        turn = AssistantMessage("", [empty()])
        assert sent(route, turn, ToolResultMessage([unnamed()])) == [
            ["user", "ask"],
            ["user", "next"],
        ]


@pytest.mark.parametrize("route", ROUTES)
def test_a_message_without_text_keeps_what_else_is_sent_of_it(route: str) -> None:
    held = {"thinking": "Hm.", "thinking_signature": "c2ln"}
    assert sent(route, AssistantMessage("", [empty()], held)) == [
        ["user", "ask"],
        *([["assistant", "thinking"]] if route == "anthropic" else []),
        ["user", "next"],
    ]


def test_a_result_that_arrives_after_a_later_step_is_left_out() -> None:
    later = [AssistantMessage("", [PAY]), ToolResultMessage([PAID]), ToolResultMessage([unnamed()])]
    assert sent("anthropic", AssistantMessage("hello", [empty()]), *later) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", "call00001", "pay"],
        ["result", "call00001", "paid"],
        ["user", "next"],
    ]


SHARED: dict[str, tuple[list[tuple[str, str]], int]] = {
    # the tool each result names and its text, how many named calls
    "only the named result": ([("pay", "paid")], 1),
    "no result": ([], 1),
    "both results": ([("", "nothing"), ("pay", "paid")], 1),
    "both results, the named one first": ([("pay", "paid"), ("", "nothing")], 1),
    "only the nameless result": ([("", "nothing")], 1),
    "a result of another tool": ([("refund", "refunded")], 1),
    "two named calls": ([("pay", "paid")], 2),
    "two named results": ([("pay", "paid"), ("pay", "again")], 1),
    "two named calls and results": ([("pay", "paid"), ("pay", "again")], 2),
}


@pytest.mark.parametrize("call_id", ["", "call00001"], ids=["no id", "an id"])
@pytest.mark.parametrize("swap", [False, True], ids=["", "calls swapped"])
@pytest.mark.parametrize("case", SHARED)
def test_with_the_id_of_a_named_call_everything_stays(case: str, swap: bool, call_id: str) -> None:
    given, named = SHARED[case]
    calls = [empty(call_id), *[ToolCall(call_id, "pay", '{"v": 1}')] * named]
    calls = calls[::-1] if swap else calls
    results = [ToolResult(call_id, tool, {}, text) for tool, text in given]
    messages = [AssistantMessage("hello", calls), *([ToolResultMessage(results)] if given else [])]
    assert sent("anthropic", *messages) == [
        ["user", "ask"],
        ["assistant", "hello"],
        *(["call", call_id, call.name] for call in calls),
        *(["result", call_id, text] for _, text in given),
        ["user", "next"],
    ]


@pytest.mark.parametrize("of", ["a named call", "a named result"])
def test_beside_an_empty_call_that_stays_another_one_goes(of: str) -> None:
    named = [ToolCall("call00001", "pay", '{"v": 1}')] if of == "a named call" else []
    turn = AssistantMessage("hello", [empty("call00001"), *named, empty("made00002")])
    assert sent("anthropic", turn, ToolResultMessage([PAID, unnamed("made00002")])) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", "call00001", ""],
        *(["call", "call00001", "pay"] for _ in named),
        ["result", "call00001", "paid"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("ids", [("", ""), ("made00001", "made00002")], ids=["no id", "an id"])
@pytest.mark.parametrize("answered", [True, False], ids=["answered", "not answered"])
@pytest.mark.parametrize("route", ROUTES)
def test_across_several_turns(route: str, answered: bool, ids: tuple[str, str]) -> None:
    one, two = ids
    nothing = [[unnamed(call_id)] if answered else [] for call_id in ids]
    turns = [
        AssistantMessage("", [empty(one), PAY]),
        ToolResultMessage([*nothing[0], PAID]),
        AssistantMessage("hello", [empty(one), empty(two)] if one == two else [empty(two)]),
        *([ToolResultMessage(nothing[0] + nothing[1] if one == two else nothing[1])] * answered),
    ]
    assert sent(route, *turns) == [
        ["user", "ask"],
        ["call", "call00001", "pay"],
        ["result", "call00001", "paid"],
        ["assistant", "hello"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("way", ["stream", "structured"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_streamed_and_a_structured_request_are_sent_without_it(route: str, way: str) -> None:
    turn = AssistantMessage("hello", [empty("made00001")])
    request = sent(route, turn, ToolResultMessage([unnamed("made00001")]), way=way)
    assert [line for line in request if line[0] in ("assistant", "call", "result")] == [
        ["assistant", "hello"]
    ]


@pytest.mark.parametrize("order", ["alone", "first", "last"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_result_of_a_named_tool_stays_and_so_does_the_call(route: str, order: str) -> None:
    results = {
        "alone": [ToolResult("made00001", "pay", {}, "paid")],
        "first": [ToolResult("made00001", "pay", {}, "paid"), unnamed("made00001")],
        "last": [unnamed("made00001"), ToolResult("made00001", "pay", {}, "paid")],
    }[order]
    turn = AssistantMessage("", [empty("made00001")])
    assert sent(route, turn, ToolResultMessage(results)) == [
        ["user", "ask"],
        ["call", "made00001", ""],
        *(["result", "made00001", result.result] for result in results),
        ["user", "next"],
    ]


@pytest.mark.parametrize(
    "call",
    [
        empty(arguments='{"v": 1}'),
        empty(arguments="{broken"),
        empty(arguments="[]"),
        empty(arguments=[]),
        ToolCall("", "pay", ""),
    ],
    ids=["arguments", "unreadable arguments", "empty list text", "empty list", "name"],
)
def test_a_call_with_a_name_or_arguments_stays_with_its_result(call: ToolCall) -> None:
    turn = AssistantMessage("hello", [empty("made00001"), call])
    results = ToolResultMessage([ToolResult("", call.name, {}, "kept"), unnamed("made00001")])
    assert sent("anthropic", turn, results) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", "", call.name],
        ["result", "", "kept"],
        ["user", "next"],
    ]


@pytest.mark.parametrize(
    "call",
    [ToolCall("made00001", "", '{"v": 1}'), ToolCall("made00001", "pay", "")],
    ids=["arguments", "name"],
)
def test_a_call_with_a_name_or_arguments_stays_without_a_result(call: ToolCall) -> None:
    assert sent("anthropic", AssistantMessage("hello", [call])) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", "made00001", call.name],
        ["user", "next"],
    ]


@pytest.mark.parametrize("of_result", ["", None, "missing"], ids=["empty", "none", "missing"])
@pytest.mark.parametrize("of_call", ["", None, "missing"], ids=["empty", "none", "missing"])
def test_every_missing_id_is_the_same(of_call: str | None, of_result: str | None) -> None:
    call, result = empty(), unnamed()
    if of_call != "missing":
        call.id = of_call  # type: ignore[assignment]
    else:
        del call.id
    if of_result != "missing":
        result.tool_call_id = of_result  # type: ignore[assignment]
    else:
        del result.tool_call_id
    turn = AssistantMessage("hello", [call])
    try:
        given: Any = sent("anthropic", turn, ToolResultMessage([result]))
    except AttributeError as error:
        given = error
    assert given == [["user", "ask"], ["assistant", "hello"], ["user", "next"]]


@pytest.mark.parametrize("call_id", [["a"], {"a": 1}], ids=["a list", "a map"])
def test_an_id_that_is_no_text_goes_out_as_before(call_id: Any) -> None:
    turn = AssistantMessage("hello", [empty(), ToolCall(call_id, "pay", '{"v": 1}')])
    try:
        given: Any = sent("anthropic", turn)
    except TypeError as error:
        given = error
    assert given == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", call_id, "pay"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("order", list(permutations(range(3))), ids=lambda order: str(order))
def test_calls_that_share_ids_in_a_chain_are_sent_as_stored(order: tuple[int, ...]) -> None:
    calls = [
        ToolCall("a", "pay", '{"v": 1}'),
        ToolCall("a", "", "", "b"),
        ToolCall("c", "", "", "b"),
    ]
    results = [unnamed("a"), ToolResult("b", "", {}, "nothing"), unnamed("c")]
    turn = AssistantMessage("", [calls[at] for at in order])
    assert sent("anthropic", turn, ToolResultMessage([results[at] for at in order])) == [
        ["user", "ask"],
        *(["call", calls[at].id, calls[at].name] for at in order),
        *(["result", results[at].tool_call_id, "nothing"] for at in order),
        ["user", "next"],
    ]


def test_a_result_that_stays_may_come_in_a_later_message() -> None:
    turn = AssistantMessage("hello", [empty("made00001")])
    later = ToolResultMessage([ToolResult("made00001", "pay", {}, "paid")])
    assert sent("anthropic", turn, ToolResultMessage([unnamed("made00001")]), later) == [
        ["user", "ask"],
        ["assistant", "hello"],
        ["call", "made00001", ""],
        ["result", "made00001", "nothing"],
        ["result", "made00001", "paid"],
        ["user", "next"],
    ]


@pytest.mark.parametrize("name", ["pay", ""], ids=["named", "not named"])
def test_a_result_id_can_be_shared_as_an_id_can(name: str) -> None:
    turn = AssistantMessage(
        "", [ToolCall("", "", "", "call00001"), ToolCall("fc_1", "pay", '{"v": 1}', "call00001")]
    )
    result = ToolResult("fc_1", name, {}, "paid", "call00001")
    assert sent("responses", turn, ToolResultMessage([result])) == [
        ["user", "ask"],
        ["call", "call00001", ""],
        ["call", "call00001", "pay"],
        ["result", "call00001", "paid"],
        ["user", "next"],
    ]


def test_when_a_result_would_be_left_without_its_call_everything_stays() -> None:
    other = [
        AssistantMessage("one", [empty("made00001")]),
        ToolResultMessage([unnamed("made00001")]),
    ]
    turn = AssistantMessage("two", [empty("made00002")])
    result = ToolResult("made00003", "", {}, "nothing", "made00002")
    assert sent("anthropic", *other, turn, ToolResultMessage([result])) == [
        ["user", "ask"],
        ["assistant", "one"],
        ["call", "made00001", ""],
        ["result", "made00001", "nothing"],
        ["assistant", "two"],
        ["call", "made00002", ""],
        ["result", "made00003", "nothing"],
        ["user", "next"],
    ]


def test_without_a_new_message_the_request_ends_with_the_text() -> None:
    turn = AssistantMessage("hello", [empty()])
    assert sent("anthropic", turn, more=False) == [["user", "ask"], ["assistant", "hello"]]


def test_with_the_id_of_a_later_named_call_everything_stays() -> None:
    later = AssistantMessage("two", [ToolCall("", "pay", '{"v": 1}')])
    result = ToolResultMessage([ToolResult("", "", {}, "paid")])
    assert sent("anthropic", AssistantMessage("one", [empty()]), later, result) == [
        ["user", "ask"],
        ["assistant", "one"],
        ["call", "", ""],
        ["assistant", "two"],
        ["call", "", "pay"],
        ["result", "", "paid"],
        ["user", "next"],
    ]


def test_the_conversation_given_is_not_changed() -> None:
    turn = [AssistantMessage("", [empty(), PAY]), ToolResultMessage([unnamed(), PAID])]
    before = [message.to_dict() for message in turn]
    assert len(sent("anthropic", *turn)) == 4
    assert [message.to_dict() for message in turn] == before


@pytest.mark.parametrize("name", ["", "pay"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_call_kept_in_the_providers_own_items_keeps_its_result(route: str, name: str) -> None:
    """Anthropic and OpenAI Responses are sent those items as they are stored."""
    own: dict[str, Any] = (
        {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": name,
                    "arguments": "{}",
                }
            ]
        }
        if route != "anthropic"
        else {"content_blocks": [{"type": "tool_use", "id": "call_1", "name": name, "input": {}}]}
    )
    request = sent(
        route,
        AssistantMessage("hi", [empty("call_1")], own),
        ToolResultMessage([unnamed("call_1")]),
    )
    calls = [part[1] for part in request if part[0] == "call"]
    results = [part[1] for part in request if part[0] == "result"]

    assert calls == results == ([] if route in ("chat", "mistral") else ["call_1"])


def test_an_empty_call_that_stays_keeps_its_result_when_another_empty_call_has_its_id() -> None:
    """The first stays for the id it shares with the named call, so its result does too."""
    calls = [
        ToolCall("a", "", "", "b"),
        ToolCall("c", "pay", '{"v": 1}', "b"),
        ToolCall("d", "", "", "a"),
    ]
    messages = [
        AssistantMessage("hi", calls),
        ToolResultMessage([unnamed("a"), ToolResult("c", "pay", {"v": 1}, "paid", "b")]),
    ]

    assert replayable_messages(messages) == messages
