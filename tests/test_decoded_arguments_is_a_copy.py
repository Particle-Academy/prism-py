"""A tool may change the arguments it was given without changing the call.

An app runs a tool with ``decoded_arguments()``, the tool changes what it got,
and the app sends the call back with its result. The request must hold what the
model wrote. Every expected value is written out here, never read back from the
call. Assertions read the arguments in the body sent, and what a caller of
``decoded_arguments()`` is given.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import ROUTES, send

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.streaming.events import ToolCallEvent

WRITTEN = {"path": "a.txt", "options": {"force": False}, "tags": ["x"]}
USAGE = {
    "input_tokens": 1,
    "output_tokens": 1,
    "prompt_tokens": 1,
    "completion_tokens": 1,
    "total_tokens": 2,
}


def add_a_value(given: dict[str, Any]) -> None:
    given["root"] = "/"


def change_a_nested_map(given: dict[str, Any]) -> None:
    given["options"]["force"] = True


def add_to_a_nested_list(given: dict[str, Any]) -> None:
    given["tags"].append("y")


def add_a_value_json_cannot_hold(given: dict[str, Any]) -> None:
    given["handle"] = object()


class Server:
    """Answers with one call whose arguments are ``WRITTEN``, sent as an object."""

    def __init__(self, route: str) -> None:
        arguments = copy.deepcopy(WRITTEN)
        function = {"name": "remove", "arguments": arguments}
        message = {"content": "ok", "tool_calls": [{"id": "call_1", "function": function}]}
        chat = {
            "id": "r1",
            "model": "m",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": USAGE,
        }
        self.item = {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "remove",
            "arguments": arguments,
        }
        text = {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
        bodies: dict[str, dict[str, Any]] = {
            "anthropic": {
                "id": "r1",
                "model": "m",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "remove", "input": arguments}
                ],
                "stop_reason": "end_turn",
                "usage": USAGE,
            },
            "openai": {
                "id": "r1",
                "model": "m",
                "status": "completed",
                "output": [self.item, text],
                "usage": USAGE,
            },
            "chat_completions": chat,
            "mistral": chat,
        }
        self.body = bodies[route]

    def send(self, request: HttpRequest) -> HttpResponse:
        return HttpResponse(status=200, headers={}, body=json.dumps(self.body).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        payloads: list[dict[str, Any]]
        if "output" in self.body:
            payloads = [
                {"type": "response.output_item.done", "item": self.item},
                {"type": "response.completed", "response": self.body},
            ]
        else:
            block = {**self.body["content"][0], "input": {}}
            written = {"type": "input_json_delta", "partial_json": json.dumps(WRITTEN)}
            payloads = [
                {"type": "message_start", "message": {"id": "r1", "model": "m", "usage": USAGE}},
                {"type": "content_block_start", "index": 0, "content_block": block},
                {"type": "content_block_delta", "index": 0, "delta": written},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": USAGE},
                {"type": "message_stop"},
            ]
        chunks = iter([f"data: {json.dumps(payload)}\n\n" for payload in payloads])
        return HttpStreamResponse(status=200, headers={}, chunks=chunks)


def received(route: str, streamed: bool = False) -> ToolCall:
    server = Server(route)
    config: dict[str, Any] = {"api_key": "k", "transport": server, "stream_transport": server}
    if route == "chat_completions":
        config |= {"api_format": "chat_completions", "url": "https://llm.example.test/v1"}
    provider = "openai" if route == "chat_completions" else route
    pending = Prism.text().using(provider, "m", config).with_prompt("q")
    if streamed:
        calls = [e.tool_call for e in pending.as_stream() if isinstance(e, ToolCallEvent)]
    else:
        calls = list(pending.as_text().tool_calls)
    [call] = calls
    assert call is not None
    return call


def arguments_sent(
    route: str, call: ToolCall, entry: str = "text", turn: AssistantMessage | None = None
) -> Any:
    """The arguments the next request holds for the call, read as JSON."""
    result = ToolResult(call.id, call.name, {}, "done", call.result_id)
    turn = turn or AssistantMessage("", [call])
    outcome = send(
        route,
        [UserMessage("q"), turn, ToolResultMessage([result]), UserMessage("e")],
        entry=entry,
    )
    assert outcome.refused is None and outcome.body is not None, outcome.refused
    if route == "openai":
        [text] = [i["arguments"] for i in outcome.body["input"] if i.get("type") == "function_call"]
        return json.loads(text)
    [assistant] = [m for m in outcome.body["messages"] if m["role"] == "assistant"]
    if route == "anthropic":
        [block] = [b for b in assistant["content"] if b["type"] == "tool_use"]
        return block["input"]
    [sent] = assistant["tool_calls"]
    return json.loads(sent["function"]["arguments"])


# ---------------------------------------------------------------------------
# The tool changes what it was given
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [add_a_value, change_a_nested_map, add_to_a_nested_list, add_a_value_json_cannot_hold],
)
def test_a_received_call_is_sent_back_as_the_model_wrote_it(
    change: Callable[[dict[str, Any]], None],
) -> None:
    call = received("anthropic")
    change(call.decoded_arguments())
    assert arguments_sent("anthropic", call) == WRITTEN


@pytest.mark.parametrize("entry", ["structured", "stream"])
def test_the_same_holds_when_the_next_request_is_structured_or_streamed(entry: str) -> None:
    call = received("anthropic")
    change_a_nested_map(call.decoded_arguments())
    assert arguments_sent("anthropic", call, entry) == WRITTEN


def test_the_same_holds_for_a_turn_stored_with_its_provider_content() -> None:
    server = Server("anthropic")
    server.body["content"].insert(0, {"type": "fallback"})
    config = {"api_key": "k", "transport": server}
    turn = Prism.text().using("anthropic", "m", config).with_prompt("q").as_text().messages[-1]
    assert isinstance(turn, AssistantMessage)
    [call] = turn.tool_calls
    change_a_nested_map(call.decoded_arguments())
    assert arguments_sent("anthropic", call, turn=turn) == WRITTEN


@pytest.mark.parametrize("change", [add_a_value, change_a_nested_map])
@pytest.mark.parametrize(
    ("route", "streamed"),
    [
        pytest.param("openai", False, id="openai"),
        pytest.param("openai", True, id="openai-streamed"),
        pytest.param("chat_completions", False, id="chat_completions"),
        pytest.param("mistral", False, id="mistral"),
    ],
)
def test_the_same_holds_where_a_server_sends_an_object_instead_of_text(
    route: str, streamed: bool, change: Callable[[dict[str, Any]], None]
) -> None:
    call = received(route, streamed)
    change(call.decoded_arguments())
    assert arguments_sent(route, call) == WRITTEN


@pytest.mark.parametrize("route", ROUTES)
def test_the_same_holds_for_a_stored_call_with_object_arguments(route: str) -> None:
    record = json.loads(json.dumps(ToolCall("call_1", "remove", WRITTEN).to_dict()))
    call = ToolCall.from_dict(record)
    change_a_nested_map(call.decoded_arguments())
    assert arguments_sent(route, call) == WRITTEN


def test_a_streamed_call_is_sent_back_as_the_model_wrote_it() -> None:
    call = received("anthropic", streamed=True)
    change_a_nested_map(call.decoded_arguments())
    assert arguments_sent("anthropic", call) == WRITTEN


# ---------------------------------------------------------------------------
# The app changes the call itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", ROUTES)
def test_a_change_the_app_makes_to_the_call_itself_is_sent(route: str) -> None:
    call = ToolCall("call_1", "remove", {"path": "a.txt"})
    assert call.decoded_arguments() == {"path": "a.txt"}
    assert isinstance(call.arguments, dict)
    call.arguments["path"] = "b.txt"
    assert arguments_sent(route, call) == {"path": "b.txt"}


def test_reading_the_arguments_leaves_the_call_holding_its_own_value() -> None:
    given = {"path": "a.txt"}
    call = ToolCall("call_1", "remove", given)
    call.decoded_arguments()
    assert call.arguments is given


# ---------------------------------------------------------------------------
# What a tool is given
# ---------------------------------------------------------------------------


def nested(levels: int) -> dict[str, Any]:
    value: Any = 1
    for _ in range(levels):
        value = {"a": value}
    assert isinstance(value, dict)
    return value


def refusal(arguments: dict[str, Any]) -> str:
    with pytest.raises(PrismError) as raised:
        ToolCall("call_1", "remove", arguments).decoded_arguments()
    return raised.value.code


def test_a_whole_decimal_stays_a_decimal() -> None:
    given = ToolCall("call_1", "remove", {"n": [2.0]}).decoded_arguments()
    assert repr(given) == "{'n': [2.0]}"


def test_the_keys_keep_their_order() -> None:
    given = ToolCall("call_1", "remove", {"b": 1, "a": {"d": 1, "c": 2}}).decoded_arguments()
    assert json.dumps(given) == '{"b": 1, "a": {"d": 1, "c": 2}}'


def test_a_tuple_is_given_as_a_list() -> None:
    given = ToolCall("call_1", "remove", {"n": (1, (2,))}).decoded_arguments()
    assert repr(given) == "{'n': [1, [2]]}"


class Text(str):
    """Text of an app's own type, which prints as something else."""

    def __str__(self) -> str:
        return "printed"


@pytest.mark.parametrize("route", ROUTES)
def test_a_value_of_an_own_text_type_is_sent_as_the_text_it_holds(route: str) -> None:
    call = ToolCall("call_1", "remove", {"path": Text("a.txt"), "tags": [Text("x")]})
    assert call.decoded_arguments() == {"path": "a.txt", "tags": ["x"]}
    assert arguments_sent(route, call) == {"path": "a.txt", "tags": ["x"]}


class Changing(dict[str, Any]):
    """A map that holds something else each time it is read."""

    reads = 0

    def items(self) -> Any:
        self.reads += 1
        return {"read": self.reads, "again": [self.reads]}.items()


def test_arguments_that_change_between_two_reads_are_read_once() -> None:
    outer, inner = Changing(path="a"), Changing(path="a")
    assert ToolCall("call_1", "remove", outer).decoded_arguments() == {"read": 1, "again": [1]}
    given = ToolCall("call_1", "remove", {"inner": inner}).decoded_arguments()
    assert given == {"inner": {"read": 1, "again": [1]}}
    assert (outer.reads, inner.reads) == (1, 1)


def test_500_levels_are_given() -> None:
    given: Any = ToolCall("call_1", "remove", nested(500)).decoded_arguments()
    levels = 0
    while isinstance(given, dict):
        given, levels = given["a"], levels + 1
    assert (given, levels) == (1, 500)


def test_501_levels_are_refused() -> None:
    assert refusal(nested(501)) == "malformed_tool_call_arguments"


def test_arguments_that_contain_themselves_are_refused() -> None:
    arguments: dict[str, Any] = {"a": 1}
    arguments["b"] = [arguments]
    assert refusal(arguments) == "malformed_tool_call_arguments"


def test_two_keys_with_the_same_text_are_refused() -> None:
    class Key(str):
        """Equal to nothing but itself, so a map can hold its text twice."""

        __hash__ = object.__hash__

        def __eq__(self, other: object) -> bool:
            return self is other

    assert refusal({Key("path"): "a", Key("path"): "b"}) == "malformed_tool_call_arguments"
