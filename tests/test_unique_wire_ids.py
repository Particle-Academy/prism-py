"""Every tool call in a request reaches the provider under an id of its own.

Driven by the shared wire-id vectors (tests/fixtures/wire-id-vectors.json, a
byte copy pinned by hash), through the public send, on every map that carries
tool-call ids. Every assertion reads the request SENT.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    HttpRequest,
    HttpResponse,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    canonical,
)
from prism.http import UrllibTransport
from prism.providers.openai.maps import received_function_call
from prism.value_objects import Message

VECTORS_PATH = Path(__file__).parent / "fixtures" / "wire-id-vectors.json"
#: The shared vectors, pinned by hash.
VECTORS_SHA256 = "b52c6d9e4b8c6b7bba116597b92aa535dc2690831629927f75aa80b6e6d2a40c"
VECTORS = json.loads(VECTORS_PATH.read_bytes().decode("utf-8"))

REFUSAL_TEXT = (
    "Two tool calls or two tool results in this request would be sent with the same id,"
    " so they could not be told apart."
)

OPENAI_OK: dict[str, Any] = {
    "id": "resp_1",
    "model": "m",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok"}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
CHAT_OK: dict[str, Any] = {
    "id": "c",
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}
ANTHROPIC_OK: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}

#: (name, provider, model, per-call config, reply)
ROUTES = [
    ("anthropic", "anthropic", "claude-sonnet-5-5", {}, ANTHROPIC_OK),
    ("openai-responses", "openai", "gpt-test", {}, OPENAI_OK),
    ("openai-chat", "openai", "gpt-test", {"api_format": "chat_completions"}, CHAT_OK),
    ("mistral", "mistral", "mistral-large-latest", {}, CHAT_OK),
]
GENERIC = [route for route in ROUTES if route[0] != "mistral"]
ROUTE = {route[0]: route for route in ROUTES}

DIGITS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Recorder:
    def __init__(self) -> None:
        self.requests: list[HttpRequest] = []
        self.reply: dict[str, Any] = CHAT_OK

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        return HttpResponse(status=200, body=canonical.encode(self.reply).encode("utf-8"))


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    recording = Recorder()

    def send(self: UrllibTransport, request: HttpRequest) -> HttpResponse:
        return recording.send(request)

    monkeypatch.setattr(UrllibTransport, "send", send)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    yield recording


def _send(
    recorder: Recorder,
    route: Any,
    messages: list[Message],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(messages)
    if options is not None:
        pending = pending.with_provider_options(options)
    pending.as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    decoded: dict[str, Any] = json.loads(body.decode("utf-8"))
    return decoded


def _refused(
    recorder: Recorder,
    route: Any,
    messages: list[Message],
    options: dict[str, Any] | None = None,
) -> PrismError:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(messages)
    if options is not None:
        pending = pending.with_provider_options(options)
    with pytest.raises(PrismError) as raised:
        pending.as_text()
    assert recorder.requests == []
    return raised.value


# ---------------------------------------------------------------------------
# vectors as core messages, and the wire read back
# ---------------------------------------------------------------------------


def _messages(vector_messages: list[dict[str, Any]], *, responses: bool) -> list[Message]:
    """A vector's abstract messages as core messages, after one user turn.

    A Responses call with no ``call_id`` is given its id as its call id (a call
    whose result id equals its id keeps the two equal), and on Responses a
    result names its call by that call id.
    """
    messages: list[Message] = [UserMessage("q")]
    for message in vector_messages:
        if message["role"] == "assistant":
            calls = [
                ToolCall(
                    call["id"],
                    call["name"],
                    dict(call["arguments"]),
                    result_id=call.get("call_id", call["id"] if responses else None),
                )
                for call in message["tool_calls"]
            ]
            extra = (
                {"content_blocks": [dict(block) for block in message["content_blocks"]]}
                if "content_blocks" in message
                else {}
            )
            messages.append(AssistantMessage("", tool_calls=calls, additional_content=extra))
        else:
            results = [
                ToolResult(
                    result["id"],
                    result.get("name", ""),
                    dict(result.get("arguments", {})),
                    result["content"],
                    tool_call_result_id=result["id"] if responses else None,
                )
                for result in message["results"]
            ]
            messages.append(ToolResultMessage(results))
    return messages


def _expected(vector: dict[str, Any], route_name: str) -> list[tuple[Any, ...]]:
    """The vector's expected wire ids, in order, as the route sends them."""
    out: list[tuple[Any, ...]] = []
    for message in vector["expected"]["sent"]:
        if message["role"] == "assistant":
            calls = message["tool_calls"]
            if route_name == "anthropic" and "content_blocks" in message:
                calls = message["content_blocks"]
            for call in calls:
                if route_name == "openai-responses":
                    # An item id is sent only apart from the call id.
                    call_id = call.get("call_id", call["id"])
                    item_id = call["id"] if call["id"] != call_id else None
                    out.append(("call", call_id, item_id))
                else:
                    out.append(("call", call["id"]))
        else:
            for result in message["results"]:
                if route_name == "openai-responses":
                    out.append(("result", result.get("call_id", result["id"]), result["content"]))
                else:
                    out.append(("result", result["id"], result["content"]))
    return out


def _sent(body: dict[str, Any], route_name: str) -> list[tuple[Any, ...]]:
    """Every call and result id the body carries, in order: on Responses a
    call's call id, then its item id (None when none is sent)."""
    out: list[tuple[Any, ...]] = []
    if route_name == "anthropic":
        for turn in body["messages"]:
            for block in turn["content"] if isinstance(turn["content"], list) else []:
                if block.get("type") == "tool_use":
                    out.append(("call", block["id"]))
                elif block.get("type") == "tool_result":
                    out.append(("result", block["tool_use_id"], block["content"]))
    elif route_name == "openai-responses":
        for item in body["input"]:
            if item.get("type") == "function_call":
                out.append(("call", item["call_id"], item.get("id")))
            elif item.get("type") == "function_call_output":
                out.append(("result", item["call_id"], item["output"]))
    else:
        for turn in body["messages"]:
            if turn["role"] == "assistant":
                out.extend(("call", call["id"]) for call in turn.get("tool_calls", []))
            elif turn["role"] == "tool":
                out.append(("result", turn["tool_call_id"], turn["content"]))
    return out


def _for_route(vector: dict[str, Any], route_name: str) -> None:
    """A vector whose calls carry a call id names them by it: Responses only."""
    if route_name != "openai-responses" and any(
        "call_id" in call
        for message in vector["messages"]
        for call in message.get("tool_calls", [])
    ):
        pytest.skip("a Responses call id; results name the call by it")


def _ids(sent: list[tuple[Any, ...]], kind: str) -> list[Any]:
    return [entry[1] for entry in sent if entry[0] == kind]


SENT = [vector for vector in VECTORS["vectors"] if "sent" in vector["expected"]]
REFUSED = [vector for vector in VECTORS["vectors"] if "refused" in vector["expected"]]


def test_the_vectors_are_the_pinned_copy() -> None:
    assert hashlib.sha256(VECTORS_PATH.read_bytes()).hexdigest() == VECTORS_SHA256
    assert VECTORS["format"] == "harness-wire-ids-v1"
    assert len(SENT) + len(REFUSED) == len(VECTORS["vectors"])
    assert {vector["id"] for vector in REFUSED} >= {
        "fewer-results-than-calls",
        "more-results-than-calls",
        "late-result",
    }


@pytest.mark.parametrize("vector", SENT, ids=[vector["id"] for vector in SENT])
@pytest.mark.parametrize("route", GENERIC, ids=[route[0] for route in GENERIC])
def test_every_vector_is_sent_under_its_wire_ids(
    recorder: Recorder, route: Any, vector: dict[str, Any]
) -> None:
    _for_route(vector, route[0])
    responses = route[0] == "openai-responses"
    body = _send(recorder, route, _messages(vector["messages"], responses=responses))
    sent = _sent(body, route[0])

    assert sent == _expected(vector, route[0])
    calls = _ids(sent, "call")
    assert len(calls) == len(set(calls))


@pytest.mark.parametrize("vector", REFUSED, ids=[vector["id"] for vector in REFUSED])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_ambiguous_pairing_is_refused_and_nothing_is_sent(
    recorder: Recorder, route: Any, vector: dict[str, Any]
) -> None:
    _for_route(vector, route[0])
    responses = route[0] == "openai-responses"
    error = _refused(recorder, route, _messages(vector["messages"], responses=responses))

    assert error.code == vector["expected"]["refused"]
    if error.code == "duplicate_tool_call_id":
        assert error.message == REFUSAL_TEXT
    for leaked in ("c1", "c2", "Paris", "Rome", "weather"):
        assert leaked not in str(error)


# ---------------------------------------------------------------------------
# Mistral: nine characters of [a-zA-Z0-9] for a renamed id
# ---------------------------------------------------------------------------


def _mistral_candidate(original: str, n: int) -> str:
    digest = hashlib.sha256((original + "\n" + str(n)).encode("utf-8")).digest()
    return "".join(DIGITS[digest[i] % 62] for i in range(9))


def test_the_mistral_candidates_are_the_pinned_ones() -> None:
    pinned = VECTORS["mistral"]
    assert pinned["alphabet"] == DIGITS
    for each in pinned["candidates"]:
        assert _mistral_candidate(each["id"], each["n"]) == each["candidate"]


@pytest.mark.parametrize("vector", SENT, ids=[vector["id"] for vector in SENT])
def test_every_vector_reaches_mistral_with_unique_ids_it_accepts(
    recorder: Recorder, vector: dict[str, Any]
) -> None:
    _for_route(vector, "mistral")
    body = _send(recorder, ROUTE["mistral"], _messages(vector["messages"], responses=False))
    sent = _sent(body, "mistral")
    expected = _expected(vector, "openai-chat")

    # The same pairing as every other map, under Mistral's own renamed form.
    assert [entry[0] for entry in sent] == [entry[0] for entry in expected]
    assert [entry[2:] for entry in sent] == [entry[2:] for entry in expected]
    to_mistral: dict[Any, Any] = {}
    originals = {
        call["id"] for message in vector["messages"] for call in message.get("tool_calls", [])
    }
    for got, want in zip(sent, expected, strict=True):
        assert to_mistral.setdefault(want[1], got[1]) == got[1]
        if want[1] in originals and got[0] == "call" and got[1] == want[1]:
            continue
        if got[1] != want[1]:
            assert len(got[1]) == 9
            assert all(char in DIGITS for char in got[1])
    calls = _ids(sent, "call")
    assert len(calls) == len(set(calls))
    assert len(set(to_mistral.values())) == len(to_mistral)


def test_the_pinned_mistral_bump_vector(recorder: Recorder) -> None:
    """The bump pins the renamed call ids; each call is answered, as a call
    no result answers is refused."""
    bump = VECTORS["mistral"]["bump"]
    asked = [call for message in bump["messages"] for call in message.get("tool_calls", [])]
    answered = [
        *bump["messages"],
        {
            "role": "tool_results",
            "results": [
                {"id": call["id"], "content": f"Sunny in {call['arguments']['city']}"}
                for call in asked
            ],
        },
    ]
    body = _send(recorder, ROUTE["mistral"], _messages(answered, responses=False))
    want = [call["id"] for call in bump["expected"]["sent"][0]["tool_calls"]]

    assert _ids(_sent(body, "mistral"), "call") == want


def _turns(ids: list[list[str]], *, responses: bool = False) -> list[Message]:
    """One assistant message per list of call ids, each answered in order.

    On Responses each call's call id is its id, and its result names it so.
    """
    rid = (lambda each: each) if responses else (lambda each: None)
    messages: list[Message] = [UserMessage("q")]
    for turn, calls in enumerate(ids):
        messages.append(
            AssistantMessage(
                "",
                tool_calls=[
                    ToolCall(each, "weather", {"turn": turn, "at": at}, result_id=rid(each))
                    for at, each in enumerate(calls)
                ],
            )
        )
        messages.append(
            ToolResultMessage(
                [
                    ToolResult(each, "weather", {}, f"r{turn}.{at}", tool_call_result_id=rid(each))
                    for at, each in enumerate(calls)
                ]
            )
        )
    return messages


@pytest.mark.parametrize(
    ("ids", "want"),
    [
        ([["c1", "c1", "c1"]], ["c1", "DoITu53LA", "W9CblLicv"]),
        ([["0"], ["0"], ["0"]], ["0", "utbLqBbFY", "W2VmybhF4"]),
        ([["call.x"], ["call.x"]], ["call.x", "7SRjhKwqp"]),
    ],
)
def test_mistral_renames_a_repeat_to_its_nine_character_form(
    recorder: Recorder, ids: list[list[str]], want: list[str]
) -> None:
    sent = _sent(_send(recorder, ROUTE["mistral"], _turns(ids)), "mistral")

    assert _ids(sent, "call") == want
    assert _ids(sent, "result") == want


def test_two_long_ids_sharing_a_prefix_reach_mistral_as_distinct_ids(recorder: Recorder) -> None:
    first = "x" * 40 + "_first"
    other = "x" * 40 + "_other"
    sent = _sent(
        _send(recorder, ROUTE["mistral"], _turns([[first, other], [first, other]])), "mistral"
    )
    calls = _ids(sent, "call")

    assert calls[:2] == [first, other]
    assert calls[2] == _mistral_candidate(first, 1)
    assert calls[3] == _mistral_candidate(other, 1)
    assert len(set(calls)) == 4
    assert _ids(sent, "result") == calls


# ---------------------------------------------------------------------------
# provider shapes: the xAI "0" pattern, call_0 per turn, same-message pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", GENERIC, ids=[route[0] for route in GENERIC])
def test_every_call_id_zero_reaches_the_provider_under_its_own_id(
    recorder: Recorder, route: Any
) -> None:
    responses = route[0] == "openai-responses"
    messages = _turns([["0", "0"], ["0"], ["0", "0"]], responses=responses)
    sent = _sent(_send(recorder, route, messages), route[0])
    calls = _ids(sent, "call")

    assert calls == ["0", "0_1", "0_2", "0_3", "0_4"]
    assert _ids(sent, "result") == calls
    # Each result is its own call's, in order.
    assert [entry[-1] for entry in sent if entry[0] == "result"] == [
        "r0.0",
        "r0.1",
        "r1.0",
        "r2.0",
        "r2.1",
    ]


@pytest.mark.parametrize("route", GENERIC, ids=[route[0] for route in GENERIC])
def test_call_0_on_every_turn_is_renamed_per_turn(recorder: Recorder, route: Any) -> None:
    responses = route[0] == "openai-responses"
    messages = _turns([["call_0"], ["call_0"], ["call_0"]], responses=responses)
    sent = _sent(_send(recorder, route, messages), route[0])

    assert _ids(sent, "call") == ["call_0", "call_0_1", "call_0_2"]
    assert _ids(sent, "result") == ["call_0", "call_0_1", "call_0_2"]


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_call_no_result_answers_is_refused_last(recorder: Recorder, route: Any) -> None:
    """A client call is sent only with its result: one nothing answers, anywhere
    in the request, is refused once every other check has passed."""
    messages: list[Message] = [
        *_turns([["c1"]]),
        AssistantMessage("", tool_calls=[ToolCall("c1", "weather", {"city": "Rome"})]),
    ]
    assert _refused(recorder, route, messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_two_results_for_one_unseen_id_are_refused(recorder: Recorder, route: Any) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        ToolResultMessage(
            [ToolResult("c9", "weather", {}, "a"), ToolResult("c9", "weather", {}, "b")]
        ),
    ]
    error = _refused(recorder, route, messages)

    assert error.code == "duplicate_tool_call_id"
    assert "c9" not in str(error)


# ---------------------------------------------------------------------------
# stored provider content
# ---------------------------------------------------------------------------


def test_a_replayed_responses_item_takes_its_wire_ids(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "", tool_calls=[ToolCall("fc_1", "weather", {"city": "Paris"}, result_id="call_1")]
        ),
        ToolResultMessage(
            [ToolResult("fc_1", "weather", {}, "Sunny", tool_call_result_id="call_1")]
        ),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("fc_1", "weather", {"city": "Rome"}, result_id="call_1")],
            additional_content={
                "output_items": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "weather",
                        "arguments": '{"city":"Rome"}',
                    }
                ]
            },
        ),
        ToolResultMessage(
            [ToolResult("fc_1", "weather", {}, "Rainy", tool_call_result_id="call_1")]
        ),
    ]
    stored = json.dumps(messages[3].additional_content)  # type: ignore[attr-defined]
    sent = _sent(_send(recorder, ROUTE["openai-responses"], messages), "openai-responses")

    assert sent == [
        ("call", "call_1", "fc_1"),
        ("result", "call_1", "Sunny"),
        ("call", "call_1_1", "fc_1_1"),
        ("result", "call_1_1", "Rainy"),
    ]
    # Only the copy sent changes.
    assert json.dumps(messages[3].additional_content) == stored  # type: ignore[attr-defined]


def test_a_server_tool_result_in_a_replayed_turn_keeps_its_call(recorder: Recorder) -> None:
    blocks = [
        {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"q": "a"}},
        {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
        {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"q": "b"}},
        {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []},
        {"type": "text", "text": "done"},
    ]
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("done", additional_content={"content_blocks": blocks}),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["anthropic"], messages)
    content = body["messages"][1]["content"]

    assert [block.get("id") or block.get("tool_use_id") for block in content[:4]] == [
        "s1",
        "s1",
        "s1_1",
        "s1_1",
    ]
    assert blocks[2]["id"] == "s1"


# ---------------------------------------------------------------------------
# prefix stability and idempotence
# ---------------------------------------------------------------------------


def _section(body: dict[str, Any], route_name: str) -> list[Any]:
    return list(body["input"] if route_name == "openai-responses" else body["messages"])


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_request_k_is_sent_again_unchanged_inside_request_k_plus_1(
    recorder: Recorder, route: Any
) -> None:
    history = _turns(
        [["0", "0"], ["0"], ["c1", "0"], ["c1"]], responses=route[0] == "openai-responses"
    )
    previous: list[Any] | None = None
    for end in range(3, len(history) + 1, 2):
        section = _section(_send(recorder, route, history[:end]), route[0])
        if previous is not None:
            assert section[: len(previous)] == previous
        previous = section


@pytest.mark.parametrize("vector", SENT, ids=[vector["id"] for vector in SENT])
@pytest.mark.parametrize("route", GENERIC, ids=[route[0] for route in GENERIC])
def test_ids_already_unique_are_sent_unchanged(
    recorder: Recorder, route: Any, vector: dict[str, Any]
) -> None:
    """The wire ids, stored as they were sent, are sent again byte for byte."""
    _for_route(vector, route[0])
    responses = route[0] == "openai-responses"
    first = _send(recorder, route, _messages(vector["messages"], responses=responses))

    # Stored as sent: each result found by its content, wherever the step's
    # results were placed.
    by_content: dict[str, deque[dict[str, Any]]] = {}
    for given in json.loads(json.dumps(vector["messages"])):
        for result in given["results"] if given["role"] != "assistant" else ():
            by_content.setdefault(result["content"], deque()).append(result)
    rewired: list[dict[str, Any]] = []
    for given, sent in zip(vector["messages"], vector["expected"]["sent"], strict=True):
        copy = json.loads(json.dumps(given))
        if given["role"] == "assistant":
            for call, wire in zip(copy["tool_calls"], sent["tool_calls"], strict=True):
                call["id"] = wire["id"]
                if "call_id" in call:
                    call["call_id"] = wire["call_id"]
            for block, wire in zip(
                copy.get("content_blocks", []), sent.get("content_blocks", []), strict=True
            ):
                block["id"] = wire["id"]
        else:
            copy["results"] = []
            for wire in sent["results"]:
                result = by_content[wire["content"]].popleft()
                result["id"] = wire.get("call_id", wire["id"]) if responses else wire["id"]
                copy["results"].append(result)
        rewired.append(copy)

    again = _send(recorder, route, _messages(rewired, responses=responses))

    assert canonical.encode(again) == canonical.encode(first)


def test_a_responses_call_id_is_renamed_before_its_item_id(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("p", "weather", {"at": 1}, result_id="p")]),
        ToolResultMessage([ToolResult("p", "weather", {}, "one", tool_call_result_id="p")]),
        AssistantMessage("", tool_calls=[ToolCall("p", "weather", {"at": 2}, result_id="p_1")]),
        ToolResultMessage([ToolResult("p", "weather", {}, "two", tool_call_result_id="p_1")]),
    ]
    sent = _sent(_send(recorder, ROUTE["openai-responses"], messages), "openai-responses")

    assert sent == [
        ("call", "p", None),
        ("result", "p", "one"),
        ("call", "p_1", "p_2"),
        ("result", "p_1", "two"),
    ]


def test_a_server_result_after_a_paused_turn_answers_its_renamed_call(
    recorder: Recorder,
) -> None:
    def search(query: str) -> dict[str, Any]:
        return {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"q": query}}

    found = {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []}
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("a", additional_content={"content_blocks": [search("a"), found]}),
        UserMessage("again"),
        AssistantMessage("", additional_content={"content_blocks": [search("b")]}),
        AssistantMessage(
            "b", additional_content={"content_blocks": [found, {"type": "text", "text": "b"}]}
        ),
    ]
    body = _send(recorder, ROUTE["anthropic"], messages)
    ids = [
        block.get("id") or block.get("tool_use_id")
        for turn in body["messages"]
        for block in turn["content"]
        if isinstance(block, dict) and block.get("type") != "text"
    ]

    assert ids == ["s1", "s1", "s1_1", "s1_1"]


# ---------------------------------------------------------------------------
# Responses: consecutive calls with no output between them are one turn
# ---------------------------------------------------------------------------


def _call(call_id: str, at: int) -> AssistantMessage:
    return AssistantMessage(
        "", tool_calls=[ToolCall(call_id, "weather", {"at": at}, result_id=call_id)]
    )


def _answers(*ids: str) -> ToolResultMessage:
    return ToolResultMessage(
        [
            ToolResult(each, "weather", {}, f"r{at}", tool_call_result_id=each)
            for at, each in enumerate(ids)
        ]
    )


def test_responses_calls_with_no_output_between_them_are_answered_as_one_turn(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        _call("c1", 0),
        _call("c2", 1),
        _answers("c1", "c2"),
    ]
    sent = _sent(_send(recorder, ROUTE["openai-responses"], messages), "openai-responses")

    assert sent == [
        ("call", "c1", None),
        ("call", "c2", None),
        ("result", "c1", "r0"),
        ("result", "c2", "r1"),
    ]


def test_responses_same_id_calls_in_one_run_are_answered_in_order(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        _call("c1", 0),
        _call("c1", 1),
        _answers("c1", "c1"),
    ]
    sent = _sent(_send(recorder, ROUTE["openai-responses"], messages), "openai-responses")

    assert sent == [
        ("call", "c1", None),
        ("call", "c1_1", None),
        ("result", "c1", "r0"),
        ("result", "c1_1", "r1"),
    ]


def test_responses_a_run_with_fewer_results_than_same_id_calls_is_refused(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [UserMessage("q"), _call("c1", 0), _call("c1", 1), _answers("c1")]
    error = _refused(recorder, ROUTE["openai-responses"], messages)

    assert error.code == "duplicate_tool_call_id"


def test_responses_an_output_ends_the_run(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        _call("c1", 0),
        _answers("c1"),
        _call("c2", 1),
        _answers("c2", "c1"),
    ]
    error = _refused(recorder, ROUTE["openai-responses"], messages)

    assert error.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("route", ["anthropic", "openai-chat", "mistral"])
def test_other_maps_answer_only_the_latest_message(recorder: Recorder, route: str) -> None:
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("c1", "weather", {"at": 0})]),
        AssistantMessage("", tool_calls=[ToolCall("c2", "weather", {"at": 1})]),
        ToolResultMessage(
            [ToolResult("c1", "weather", {}, "r0"), ToolResult("c2", "weather", {}, "r1")]
        ),
    ]
    error = _refused(recorder, ROUTE[route], messages)

    assert error.code == "duplicate_tool_call_id"


def test_a_stored_responses_item_whose_id_is_its_call_id_keeps_them_equal_when_renamed(
    recorder: Recorder,
) -> None:
    def turn(at: int) -> AssistantMessage:
        item = {
            "type": "function_call",
            "id": "x",
            "call_id": "x",
            "name": "weather",
            "arguments": '{"at":' + str(at) + "}",
        }
        return AssistantMessage(
            "",
            tool_calls=[ToolCall("x", "weather", {"at": at}, result_id="x")],
            additional_content={"output_items": [item]},
        )

    messages: list[Message] = [UserMessage("q"), turn(0), _answers("x"), turn(1), _answers("x")]
    sent = _sent(_send(recorder, ROUTE["openai-responses"], messages), "openai-responses")

    assert sent == [
        ("call", "x", "x"),
        ("result", "x", "r0"),
        ("call", "x_1", "x_1"),
        ("result", "x_1", "r0"),
    ]


# ---------------------------------------------------------------------------
# the vectors' raw Responses items, through the public send
# ---------------------------------------------------------------------------

RESPONSES = VECTORS["responses"]["vectors"]


def _response_turns(items: list[dict[str, Any]], *, stored: bool) -> list[Message]:
    """Raw Responses items as core messages, after one user turn.

    Outputs in a row are one tool-result message, each naming its call by call
    id. The items between outputs are either one assistant message replaying
    them as stored (``stored``), or one assistant message per call or text item.
    """
    messages: list[Message] = [UserMessage("q")]
    pending: list[dict[str, Any]] = []
    outputs: list[ToolResult] = []

    def flush_calls() -> None:
        if not pending:
            return
        if stored:
            messages.append(
                AssistantMessage(
                    "", additional_content={"output_items": [dict(i) for i in pending]}
                )
            )
        for item in [] if stored else pending:
            if item["type"] == "function_call":
                # The call as core records it on receipt: its item id kept apart.
                messages.append(
                    AssistantMessage("", tool_calls=[received_function_call(dict(item))])
                )
            else:
                text = "".join(part["text"] for part in item["content"])
                messages.append(AssistantMessage(text))
        pending.clear()

    def flush_outputs() -> None:
        if outputs:
            messages.append(ToolResultMessage(list(outputs)))
            outputs.clear()

    for item in items:
        if item["type"] == "function_call_output":
            flush_calls()
            outputs.append(
                ToolResult(
                    item["call_id"],
                    "weather",
                    {},
                    item["output"],
                    tool_call_result_id=item["call_id"],
                )
            )
        else:
            flush_outputs()
            pending.append(item)
    flush_calls()
    flush_outputs()
    return messages


def _plain(item: dict[str, Any], *, stored: bool) -> dict[str, Any]:
    """An item as compared: a built text turn carries no ``type``, a stored one does."""
    if item.get("type") == "message" and not stored:
        return {key: value for key, value in item.items() if key != "type"}
    return item


@pytest.mark.parametrize("stored", [False, True], ids=["calls", "stored-items"])
@pytest.mark.parametrize("vector", RESPONSES, ids=[vector["id"] for vector in RESPONSES])
def test_every_responses_vector_is_sent_as_pinned(
    recorder: Recorder, vector: dict[str, Any], stored: bool
) -> None:
    messages = _response_turns(vector["items"], stored=stored)
    route = ROUTE["openai-responses"]

    if "refused" in vector["expected"]:
        error = _refused(recorder, route, messages)
        assert error.code == vector["expected"]["refused"] == "duplicate_tool_call_id"
        assert error.message == REFUSAL_TEXT
        return

    body = _send(recorder, route, messages)
    sent = [item for item in body["input"] if item.get("role") != "user"]

    assert sent == [_plain(item, stored=stored) for item in vector["expected"]["items"]]


BUILT = VECTORS["responses"]["built"]["vectors"]


def _built_turns(vector_messages: list[dict[str, Any]]) -> list[Message]:
    """Plain text turns, so core builds every input item itself."""
    built: list[Message] = []
    for message in vector_messages:
        if message["role"] == "user":
            built.append(UserMessage(message["content"]))
        else:
            built.append(AssistantMessage(message["content"]))
    return built


@pytest.mark.parametrize("vector", BUILT, ids=[vector["id"] for vector in BUILT])
def test_every_built_responses_turn_is_sent_as_pinned(
    recorder: Recorder, vector: dict[str, Any]
) -> None:
    body = _send(recorder, ROUTE["openai-responses"], _built_turns(vector["messages"]))

    assert body["input"] == vector["expected"]["items"]


# ---------------------------------------------------------------------------
# the vectors' core section: bodies core builds, stored content replayed
# ---------------------------------------------------------------------------

CORE = VECTORS["core"]["vectors"]


class _Literal:
    """A number as the vectors file writes it."""

    def __init__(self, text: str) -> None:
        self.text = text

    def respelled(self) -> bool:
        """Whether this port's encoder would write the number otherwise."""
        value: Any = float(self.text) if any(c in self.text for c in ".eE") else int(self.text)
        try:
            return canonical.encode(value) != self.text
        except ValueError:
            return True


#: The core vectors once more, each number kept as its literal.
CORE_LITERALS = json.loads(
    VECTORS_PATH.read_bytes().decode("utf-8"), parse_float=_Literal, parse_int=_Literal
)["core"]["vectors"]


def _holds_respelled(value: Any) -> bool:
    if isinstance(value, _Literal):
        return value.respelled()
    if isinstance(value, dict):
        return any(_holds_respelled(item) for item in value.values())
    if isinstance(value, list):
        return any(_holds_respelled(item) for item in value)
    return False


def _exact_text(value: Any) -> str:
    """``value`` as JSON text, each number as its literal in the vectors file."""
    if isinstance(value, _Literal):
        return value.text
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(k)}:{_exact_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_exact_text(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def _recorded_call(call: dict[str, Any], literal: dict[str, Any]) -> ToolCall:
    """A vector's call as core reads a stored call record.

    Arguments holding a number this port would write otherwise are handed on
    as their exact text, as a provider sends them; absent arguments stay absent.
    """
    record: dict[str, Any] = {
        "id": call["id"],
        "name": call["name"],
        "result_id": call.get("call_id"),
        "reasoning_id": call.get("reasoning_id"),
        "reasoning_summary": [] if call.get("reasoning_id") else None,
    }
    if "arguments" in call:
        given = literal["arguments"]
        record["arguments"] = (
            _exact_text(given)
            if _holds_respelled(given)
            else json.loads(json.dumps(call["arguments"]))
        )
    if "provider_item_id" in call:
        record["provider_item_id"] = call["provider_item_id"]
    return ToolCall.from_dict(record)


def _core_messages(
    vector_messages: list[dict[str, Any]], literal_messages: list[dict[str, Any]] | None = None
) -> list[Message]:
    """A core vector's messages as core messages.

    A result's name and arguments are those it records, none when absent.
    """
    built: list[Message] = []
    literals = vector_messages if literal_messages is None else literal_messages
    for message, literal in zip(vector_messages, literals, strict=True):
        if message["role"] == "user":
            built.append(UserMessage(message["content"]))
        elif message["role"] == "assistant":
            stored = {
                key: json.loads(json.dumps(message[key]))
                for key in ("content_blocks", "output_items")
                if key in message
            }
            calls = [
                _recorded_call(call, literal_call)
                for call, literal_call in zip(
                    message.get("tool_calls", []), literal.get("tool_calls", []), strict=True
                )
            ]
            built.append(AssistantMessage("", tool_calls=calls, additional_content=stored))
        else:
            built.append(
                ToolResultMessage(
                    [
                        ToolResult(
                            result["id"],
                            result.get("name", ""),
                            dict(result.get("arguments", {})),
                            result["content"],
                            tool_call_result_id=result.get("call_id"),
                        )
                        for result in message["results"]
                    ]
                )
            )
    return built


_CORE_PROVIDERS = ("openai-responses", "openai-chat", "mistral", "anthropic")


class _UnreadableCoreRowError(AssertionError):
    """A core vector row this runner cannot read: the run fails rather than passing it unread."""


def _read_core_row(row: Any) -> dict[str, Any]:
    """Reads one core vector row, failing the run on a row this runner cannot read."""
    ident = row.get("id") if type(row) is dict and type(row.get("id")) is str else "?"

    def unreadable(why: str) -> AssertionError:
        return _UnreadableCoreRowError(f"Unreadable core vector row {ident}: {why}")

    def only_keys(value: dict[str, Any], allowed: tuple[str, ...], where: str) -> None:
        extra = [key for key in value if key not in allowed]
        if extra:
            raise unreadable(
                f"{where} carries {', '.join(map(str, extra))}, which this runner does not read"
            )

    def a_list(value: Any, where: str) -> list[Any]:
        if type(value) is not list:
            raise unreadable(f"{where} is not a list")
        return value

    if type(row) is not dict:
        raise unreadable("it is not an object")
    only_keys(
        row, ("id", "title", "provider", "provider_options", "messages", "expected"), "the row"
    )
    if type(row.get("id")) is not str or row["id"] == "" or type(row.get("title")) is not str:
        raise unreadable("it has no id or title")
    if row.get("provider") not in ROUTE or row["provider"] not in _CORE_PROVIDERS:
        raise unreadable(f"provider {row.get('provider')!r} is not one this runner sends to")
    if "provider_options" in row and type(row["provider_options"]) is not dict:
        raise unreadable("provider_options is not an object")
    message_keys = {
        "user": ("role", "content"),
        "assistant": ("role", "content", "tool_calls", "output_items", "content_blocks"),
        "tool_results": ("role", "results"),
    }
    entry_keys = {
        "tool_calls": ("id", "name", "arguments", "call_id", "reasoning_id", "provider_item_id"),
        "results": ("id", "call_id", "name", "arguments", "content"),
    }
    for index, message in enumerate(a_list(row.get("messages"), "messages")):
        if type(message) is not dict or message.get("role") not in message_keys:
            raise unreadable(f"message {index} has no role this runner reads")
        only_keys(message, message_keys[message["role"]], f"message {index}")
        for key in ("tool_calls", "output_items", "content_blocks", "results"):
            if key in message:
                entries = a_list(message[key], f"message {index} {key}")
                if key in entry_keys:
                    for at, entry in enumerate(entries):
                        if type(entry) is not dict:
                            raise unreadable(f"message {index} {key} {at} is not an object")
                        only_keys(entry, entry_keys[key], f"message {index} {key} {at}")
    expected = row.get("expected")
    if type(expected) is not dict:
        raise unreadable("expected is not an object")
    body = "items" if row["provider"] == "openai-responses" else "messages"
    only_keys(expected, (body, "refused"), "expected")
    columns = [key for key in (body, "refused") if key in expected]
    if len(columns) != 1:
        raise unreadable(
            f"expected names {'neither' if not columns else 'both'} {body} and refused"
        )
    if "refused" in expected and (
        type(expected["refused"]) is not str or expected["refused"] == ""
    ):
        raise unreadable("expected.refused is not a code")
    if body in expected:
        a_list(expected[body], f"expected.{body}")
    return row


def _run_core_row(recorder: Recorder, row: Any, literal: Any) -> None:
    vector = _read_core_row(row)
    route = ROUTE[vector["provider"]]
    messages = _core_messages(vector["messages"], literal["messages"])
    expected = vector["expected"]
    options = vector.get("provider_options")

    if "refused" in expected:
        assert _refused(recorder, route, messages, options).code == expected["refused"]
        return

    body = _send(recorder, route, messages, options)
    if "items" in expected:
        assert body["input"] == expected["items"]
    else:
        assert body["messages"] == _user_turns_joined(expected["messages"])


@pytest.mark.parametrize(
    ("vector", "literal"), list(zip(CORE, CORE_LITERALS, strict=True)), ids=[v["id"] for v in CORE]
)
def test_every_core_vector_is_sent_or_refused_as_pinned(
    recorder: Recorder, vector: dict[str, Any], literal: dict[str, Any]
) -> None:
    _run_core_row(recorder, vector, literal)


def _sample(provider: str, column: str) -> dict[str, Any]:
    for row in CORE:
        if row["provider"] == provider and column in row["expected"]:
            return json.loads(json.dumps(row))  # type: ignore[no-any-return]
    raise LookupError(f"no {provider} row with {column}")


def _with(provider: str, column: str, change: Any) -> dict[str, Any]:
    row = _sample(provider, column)
    change(row)
    return row


def _first(row: dict[str, Any], key: str) -> dict[str, Any]:
    return next(message for message in row["messages"] if key in message)  # type: ignore[no-any-return]


_UNREADABLE = [
    (
        "an unknown provider",
        _with("openai-chat", "messages", lambda r: r.update(provider="openai-chats")),
    ),
    ("no expected column", _with("openai-chat", "messages", lambda r: r.update(expected={}))),
    (
        "a chat row expecting Responses items",
        _with(
            "openai-chat",
            "messages",
            lambda r: r.update(expected={"items": r["expected"]["messages"]}),
        ),
    ),
    (
        "a mistral row with a misspelt expected column",
        _with(
            "mistral",
            "messages",
            lambda r: r.update(expected={"message": r["expected"]["messages"]}),
        ),
    ),
    (
        "a mistral row expecting both a body and a refusal",
        _with(
            "mistral", "messages", lambda r: r["expected"].update(refused="duplicate_tool_call_id")
        ),
    ),
    (
        "a chat row whose expected body is not a list",
        _with("openai-chat", "messages", lambda r: r["expected"].update(messages={})),
    ),
    (
        "a mistral row refused with an empty code",
        _with("mistral", "refused", lambda r: r["expected"].update(refused="")),
    ),
    (
        "a chat row refused with a code that is not text",
        _with("openai-chat", "refused", lambda r: r["expected"].update(refused=1)),
    ),
    (
        "an unknown message role",
        _with("openai-chat", "messages", lambda r: r["messages"][0].update(role="tool_result")),
    ),
    (
        "a message key the runner does not read",
        _with("mistral", "messages", lambda r: r["messages"][0].update(tool_call=[])),
    ),
    (
        "a row key the runner does not read",
        _with("openai-chat", "refused", lambda r: r.update(expect=r["expected"])),
    ),
    (
        "a row whose messages are not a list",
        _with("mistral", "refused", lambda r: r.update(messages={})),
    ),
    (
        "a call key the runner does not read",
        _with(
            "openai-chat",
            "messages",
            lambda r: _first(r, "tool_calls")["tool_calls"][0].update(callid="c"),
        ),
    ),
    (
        "a result key the runner does not read",
        _with(
            "mistral",
            "messages",
            lambda r: _first(r, "results")["results"][0].update(tool_call_id="c"),
        ),
    ),
    (
        "a call that is not an object",
        _with(
            "openai-chat", "messages", lambda r: _first(r, "tool_calls").update(tool_calls=["c"])
        ),
    ),
]


@pytest.mark.parametrize(
    "row", [row for _, row in _UNREADABLE], ids=[label for label, _ in _UNREADABLE]
)
def test_a_core_vector_row_the_runner_cannot_read_fails_the_run(
    recorder: Recorder, row: dict[str, Any]
) -> None:
    with pytest.raises(_UnreadableCoreRowError, match=r"^Unreadable core vector row"):
        _run_core_row(recorder, row, row)


def _all_tool_results(content: list[Any]) -> bool:
    return bool(content) and all(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in content
    )


def _user_turns_joined(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The expected Anthropic messages with adjacent user turns that hold only
    tool_result blocks joined into one, as this map sends consecutive
    tool-result messages; nothing else is changed, every block kept in order."""
    joined: list[dict[str, Any]] = []
    for message in messages:
        previous = joined[-1] if joined else None
        if (
            previous is not None
            and previous["role"] == "user" == message["role"]
            and isinstance(previous["content"], list)
            and isinstance(message["content"], list)
            and _all_tool_results(previous["content"])
            and _all_tool_results(message["content"])
        ):
            joined[-1] = {**previous, "content": [*previous["content"], *message["content"]]}
        else:
            joined.append(message)
    return joined


def _empty_id_cases() -> list[tuple[str, str, list[Message]]]:
    """(name, route, messages): an empty id on a call alone, a result alone, or stored content."""
    cases: list[tuple[str, str, list[Message]]] = []
    for route in ("anthropic", "openai-chat", "mistral"):
        cases.append(
            (
                f"call-{route}",
                route,
                [UserMessage("go"), AssistantMessage("", tool_calls=[ToolCall("", "probe", {})])],
            )
        )
        cases.append(
            (
                f"result-{route}",
                route,
                [UserMessage("go"), ToolResultMessage([ToolResult("", "probe", {}, "ok")])],
            )
        )
    cases.append(
        (
            "result-openai-responses",
            "openai-responses",
            [
                UserMessage("go"),
                ToolResultMessage([ToolResult("", "probe", {}, "ok", tool_call_result_id="")]),
            ],
        )
    )
    for kind, block in (
        ("stored-call", {"type": "tool_use", "id": "", "name": "probe", "input": {}}),
        ("stored-result", {"type": "tool_result", "tool_use_id": "", "content": "ok"}),
        (
            "stored-server-call",
            {"type": "server_tool_use", "id": "", "name": "web_search", "input": {}},
        ),
    ):
        cases.append(
            (
                f"{kind}-anthropic",
                "anthropic",
                [
                    UserMessage("go"),
                    AssistantMessage("", additional_content={"content_blocks": [block]}),
                    UserMessage("again"),
                ],
            )
        )
    return cases


@pytest.mark.parametrize(
    ("route_name", "messages"),
    [(route, messages) for _name, route, messages in _empty_id_cases()],
    ids=[name for name, _route, _messages in _empty_id_cases()],
)
def test_an_empty_id_is_no_id_and_is_refused_before_send(
    recorder: Recorder, route_name: str, messages: list[Message]
) -> None:
    assert _refused(recorder, ROUTE[route_name], messages).code == "invalid_tool_call_id"


def _step(responses: bool, calls: str, results: str) -> list[Message]:
    """One step: calls and results as space-separated ``id:name[:n]`` rows, in that order."""

    def row(text: str) -> tuple[str, str, int]:
        parts = text.split(":")
        return parts[0], parts[1], int(parts[2]) if len(parts) > 2 else 0

    def rid(call_id: str) -> str | None:
        return call_id if responses else None

    built_calls = [
        ToolCall(i, name, {"n": n}, result_id=rid(i))
        for i, name, n in (row(each) for each in calls.split())
    ]
    built_results = [
        ToolResult(i, name, {}, f"ok {i} {name} {n}", tool_call_result_id=rid(i))
        for i, name, n in (row(each) for each in results.split())
    ]
    return [
        UserMessage("go"),
        AssistantMessage("", tool_calls=built_calls),
        ToolResultMessage(built_results),
    ]


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_step_whose_every_result_is_placed_is_sent_in_call_order(
    recorder: Recorder, route: Any
) -> None:
    messages = _step(
        route[0] == "openai-responses", "c2:probe c1:gated c1:plain", "c1:plain c2:probe c1:gated"
    )
    stored = list(messages[2].tool_results) if isinstance(messages[2], ToolResultMessage) else []
    sent = _sent(_send(recorder, route, messages), route[0])

    calls = _ids(sent, "call")
    results = [row for row in sent if row[0] == "result"]
    assert [row[2] for row in results] == ["ok c2 probe 0", "ok c1 gated 0", "ok c1 plain 0"]
    assert [row[1] for row in results] == calls
    assert len(set(calls)) == 3
    # The stored message is not changed.
    assert isinstance(messages[2], ToolResultMessage)
    assert list(messages[2].tool_results) == stored


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_step_whose_shared_names_fill_their_calls_in_row_order_is_sent_in_call_order(
    recorder: Recorder, route: Any
) -> None:
    messages = _step(
        route[0] == "openai-responses",
        "c1:gated c1:plain c2:probe:1 c2:probe:2",
        "c1:plain c1:gated c2:probe:1 c2:probe:2",
    )
    sent = _sent(_send(recorder, route, messages), route[0])

    results = [row for row in sent if row[0] == "result"]
    assert [row[2] for row in results] == [
        "ok c1 gated 0",
        "ok c1 plain 0",
        "ok c2 probe 1",
        "ok c2 probe 2",
    ]
    assert [row[1] for row in results] == _ids(sent, "call")


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_step_with_distinct_ids_is_sent_in_row_order(recorder: Recorder, route: Any) -> None:
    messages = _step(route[0] == "openai-responses", "c1:probe c2:probe", "c2:probe c1:probe")
    sent = _sent(_send(recorder, route, messages), route[0])

    results = [row for row in sent if row[0] == "result"]
    assert [row[2] for row in results] == ["ok c2 probe 0", "ok c1 probe 0"]


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_results_sharing_an_id_and_a_name_fill_those_calls_in_row_order(
    recorder: Recorder, route: Any
) -> None:
    """b/free, b/echo, b/free answered free, free, echo: each result to its own call."""
    messages = _step(
        route[0] == "openai-responses",
        "b:free:1 b:echo b:free:2",
        "b:free:1 b:free:2 b:echo",
    )
    sent = _sent(_send(recorder, route, messages), route[0])

    results = [row for row in sent if row[0] == "result"]
    assert [row[2] for row in results] == ["ok b free 1", "ok b echo 0", "ok b free 2"]
    assert [row[1] for row in results] == _ids(sent, "call")
    assert len(set(_ids(sent, "call"))) == 3


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_same_name_results_whose_arguments_contradict_row_order_are_refused(
    recorder: Recorder, route: Any
) -> None:
    rid = "x" if route[0] == "openai-responses" else None
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[
                ToolCall("x", "echo", {"v": 1}, result_id=rid),
                ToolCall("x", "echo", {"v": 9}, result_id=rid),
            ],
        ),
        ToolResultMessage(
            [
                ToolResult("x", "echo", {"v": 9}, "r9", tool_call_result_id=rid),
                ToolResult("x", "echo", {"v": 1}, "r1", tool_call_result_id=rid),
            ]
        ),
    ]
    assert _refused(recorder, route, messages).code == "duplicate_tool_call_id"


# ---------------------------------------------------------------------------
# a call no stored content holds, and an item id that is no id
# ---------------------------------------------------------------------------


def _anthropic_turn(
    calls: list[ToolCall], blocks: list[dict[str, Any]], answered: bool = True
) -> list[Message]:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=calls, additional_content={"content_blocks": blocks}),
    ]
    if answered:
        messages.append(
            ToolResultMessage(
                [ToolResult(call.id, "", {}, f"ok {at}") for at, call in enumerate(calls)]
            )
        )
    return messages


def test_an_anthropic_call_no_stored_block_holds_is_sent_after_the_blocks(
    recorder: Recorder,
) -> None:
    calls = [ToolCall("t1", "probe", {"q": "a"}), ToolCall("t2", "probe", {"q": "b"})]
    blocks = [
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "t1", "name": "probe", "input": {"q": "a"}},
    ]
    body = _send(recorder, ROUTE["anthropic"], _anthropic_turn(calls, blocks))

    assert body["messages"][1]["content"] == [
        {"type": "text", "text": "looking"},
        {"type": "tool_use", "id": "t1", "name": "probe", "input": {"q": "a"}},
        {"type": "tool_use", "id": "t2", "name": "probe", "input": {"q": "b"}},
    ]
    assert [block["tool_use_id"] for block in body["messages"][2]["content"]] == ["t1", "t2"]


def test_an_appended_anthropic_call_whose_id_is_held_is_renamed(recorder: Recorder) -> None:
    calls = [ToolCall("t1", "probe", {"q": "a"}), ToolCall("t1", "probe", {"q": "b"})]
    blocks = [{"type": "tool_use", "id": "t1", "name": "probe", "input": {"q": "a"}}]
    body = _send(recorder, ROUTE["anthropic"], _anthropic_turn(calls, blocks))

    assert body["messages"][1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "probe", "input": {"q": "a"}},
        {"type": "tool_use", "id": "t1_1", "name": "probe", "input": {"q": "b"}},
    ]
    assert [block["tool_use_id"] for block in body["messages"][2]["content"]] == ["t1", "t1_1"]


def test_a_stored_block_under_its_calls_id_and_arguments_with_another_name_is_refused(
    recorder: Recorder,
) -> None:
    """The same id and arguments under another tool's name is not the call's record."""
    calls = [ToolCall("t1", "probe", {"q": "a"})]
    blocks = [{"type": "tool_use", "id": "t1", "name": "renamed", "input": {"q": "a"}}]
    refused = _refused(recorder, ROUTE["anthropic"], _anthropic_turn(calls, blocks))
    assert refused.code == "unreplayable_stored_content"


# ---------------------------------------------------------------------------
# a call whose arguments cannot be sent, by whether a result answers it and
# whether a stored entry claims its id
# ---------------------------------------------------------------------------

#: Stored content beside the call that claims none of its ids.
UNCLAIMING_LISTS = ["empty", "text", "other_calls"]


def _unclaiming(route_name: str, kind: str) -> tuple[list[ToolCall], list[dict[str, Any]]]:
    """Calls held by the list besides the call under test, and the list."""
    if kind == "empty":
        return [], []
    if kind == "text":
        if route_name == "anthropic":
            return [], [{"type": "text", "text": "looking"}]
        return [], [
            {
                "type": "message",
                "id": "msg_0",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "looking"}],
            }
        ]
    if route_name == "anthropic":
        return [ToolCall("c0", "p", {"q": "z"})], [
            {"type": "tool_use", "id": "c0", "name": "p", "input": {"q": "z"}}
        ]
    return [ToolCall("fc_0", "p", {"q": "z"}, result_id="call_0")], [
        {
            "type": "function_call",
            "id": "fc_0",
            "call_id": "call_0",
            "name": "p",
            "arguments": '{"q":"z"}',
        }
    ]


def _claiming(route_name: str, name: str, arguments: Any) -> dict[str, Any]:
    """A stored call under the id (on Responses, the call id) of the call under test."""
    if route_name == "anthropic":
        return {"type": "tool_use", "id": "c1", "name": name, "input": arguments}
    return {
        "type": "function_call",
        "id": "fc_s",
        "call_id": "call_1",
        "name": name,
        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
    }


def _unusable_turn(
    route_name: str,
    held: list[ToolCall],
    stored: list[dict[str, Any]],
    answered: bool,
    arguments: str = "]",
) -> list[Message]:
    responses = route_name == "openai-responses"
    call = (
        ToolCall("fc_1", "p", arguments, result_id="call_1")
        if responses
        else ToolCall("c1", "p", arguments)
    )
    key = "output_items" if responses else "content_blocks"
    calls = [*held, call]
    results = [
        ToolResult(c.id, "p", {}, f"ok {c.id}", tool_call_result_id=c.result_id)
        for c in (calls if answered else held)
    ]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=calls, additional_content={key: stored}),
    ]
    if results:
        messages.append(ToolResultMessage(results))
    messages.append(UserMessage("next"))
    return messages


def _sent_calls(route_name: str, body: dict[str, Any]) -> list[tuple[Any, ...]]:
    if route_name == "openai-responses":
        return [
            (item["type"], item.get("call_id"), item.get("arguments"))
            for item in body["input"]
            if item.get("type") in ("function_call", "function_call_output")
        ]
    return [
        (block["type"], block.get("id") or block.get("tool_use_id"), block.get("input"))
        for turn in body["messages"]
        if isinstance(turn["content"], list)
        for block in turn["content"]
        if block.get("type") in ("tool_use", "tool_result")
    ]


@pytest.mark.parametrize("kind", UNCLAIMING_LISTS)
@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_an_answered_call_with_unusable_arguments_no_stored_entry_claims_is_sent_with_none(
    recorder: Recorder, route_name: str, kind: str
) -> None:
    """Sent with no arguments beside its result, whatever else the stored list holds."""
    held, stored = _unclaiming(route_name, kind)
    body = _send(recorder, ROUTE[route_name], _unusable_turn(route_name, held, stored, True))
    sent = _sent_calls(route_name, body)
    if route_name == "anthropic":
        assert ("tool_use", "c1", {}) in sent
        assert sent.index(("tool_result", "c1", None)) > sent.index(("tool_use", "c1", {}))
    else:
        assert ("function_call", "call_1", "{}") in sent
        assert sent.index(("function_call_output", "call_1", None)) > sent.index(
            ("function_call", "call_1", "{}")
        )


@pytest.mark.parametrize("kind", UNCLAIMING_LISTS)
@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_an_unanswered_call_with_unusable_arguments_is_refused(
    recorder: Recorder, route_name: str, kind: str
) -> None:
    held, stored = _unclaiming(route_name, kind)
    messages = _unusable_turn(route_name, held, stored, False)
    assert _refused(recorder, ROUTE[route_name], messages).code == "malformed_tool_call_arguments"


#: A stored call claiming the call's id that is not its record: (tool name, arguments).
NOT_ITS_RECORD = [
    pytest.param("p", {"q": "a"}, id="same-name-readable-arguments"),
    pytest.param("other", {"q": "a"}, id="other-name-readable-arguments"),
    pytest.param("p", "{bad", id="same-name-other-unreadable-text"),
    pytest.param("other", "{bad", id="other-name-other-unreadable-text"),
    pytest.param("other", "]", id="other-name-same-unreadable-text"),
]


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "unanswered"])
@pytest.mark.parametrize(("name", "arguments"), NOT_ITS_RECORD)
@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_call_with_unusable_arguments_a_stored_entry_claims_is_refused_as_malformed(
    recorder: Recorder, route_name: str, name: str, arguments: Any, answered: bool
) -> None:
    """Unusable arguments are compared with nothing: the call is refused as itself."""
    stored = [_claiming(route_name, name, arguments)]
    messages = _unusable_turn(route_name, [], stored, answered)
    assert _refused(recorder, ROUTE[route_name], messages).code == "malformed_tool_call_arguments"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_call_with_unusable_arguments_claimed_in_another_message_is_refused(
    recorder: Recorder, route_name: str
) -> None:
    """Any stored entry in the request claiming the call's id is a claim."""
    responses = route_name == "openai-responses"
    key = "output_items" if responses else "content_blocks"
    earlier = (
        ToolCall("fc_s", "p", {"q": "a"}, result_id="call_1")
        if responses
        else ToolCall("c1", "p", {"q": "a"})
    )
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[earlier],
            additional_content={key: [_claiming(route_name, "p", {"q": "a"})]},
        ),
        ToolResultMessage(
            [ToolResult(earlier.id, "p", {}, "ok", tool_call_result_id=earlier.result_id)]
        ),
        *_unusable_turn(route_name, [], [], True)[1:],
    ]
    assert _refused(recorder, ROUTE[route_name], messages).code == "malformed_tool_call_arguments"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_call_with_unusable_arguments_held_by_its_identical_record_is_sent_with_none(
    recorder: Recorder, route_name: str
) -> None:
    """The same id, tool name and raw text is the provider's own record of the call."""
    stored = [_claiming(route_name, "p", "]")]
    body = _send(recorder, ROUTE[route_name], _unusable_turn(route_name, [], stored, True))
    sent = _sent_calls(route_name, body)
    if route_name == "anthropic":
        assert sent == [("tool_use", "c1", {}), ("tool_result", "c1", None)]
    else:
        assert sent == [("function_call", "call_1", "{}"), ("function_call_output", "call_1", None)]


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_an_answered_appended_call_with_unusable_arguments_is_sent_with_none(
    recorder: Recorder, route_name: str
) -> None:
    rid = "t2" if route_name == "openai-responses" else None
    calls = [
        ToolCall("t1", "probe", {"q": "a"}, result_id="t1" if rid else None),
        ToolCall("t2", "probe", "{not json", result_id=rid),
    ]
    if route_name == "anthropic":
        stored: dict[str, Any] = {
            "content_blocks": [
                {"type": "tool_use", "id": "t1", "name": "probe", "input": {"q": "a"}}
            ]
        }
    else:
        stored = {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "t1",
                    "call_id": "t1",
                    "name": "probe",
                    "arguments": '{"q":"a"}',
                }
            ]
        }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=calls, additional_content=stored),
        ToolResultMessage(
            [
                ToolResult("t1", "", {}, "ok", tool_call_result_id="t1" if rid else None),
                ToolResult("t2", "", {}, "ok", tool_call_result_id=rid),
            ]
        ),
    ]
    sent = _sent_calls(route_name, _send(recorder, ROUTE[route_name], messages))
    if route_name == "anthropic":
        assert sent == [
            ("tool_use", "t1", {"q": "a"}),
            ("tool_use", "t2", {}),
            ("tool_result", "t1", None),
            ("tool_result", "t2", None),
        ]
    else:
        assert sent == [
            ("function_call", "t1", '{"q":"a"}'),
            ("function_call", "t2", "{}"),
            ("function_call_output", "t1", None),
            ("function_call_output", "t2", None),
        ]


def test_a_responses_call_with_an_empty_item_id_is_sent_without_one(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", tool_calls=[ToolCall("", "probe", {"q": "a"}, result_id="c1")]),
        ToolResultMessage([ToolResult("", "", {}, "ok", tool_call_result_id="c1")]),
    ]
    body = _send(recorder, ROUTE["openai-responses"], messages)

    assert body["input"][1] == {
        "call_id": "c1",
        "type": "function_call",
        "name": "probe",
        "arguments": '{"q":"a"}',
    }
    assert body["input"][2]["call_id"] == "c1"


@pytest.mark.parametrize(
    "block",
    [
        {"type": "tool_use", "name": "probe", "input": {}},
        {"type": "tool_result", "content": "ok"},
        {"type": "web_search_tool_result", "content": []},
        {"type": "web_search_tool_result", "tool_use_id": None, "content": []},
        {"type": "mcp_tool_result", "content": []},
        {"type": "server_tool_use", "name": "web_search", "input": {}},
        {"type": "server_tool_use", "id": None, "name": "web_search", "input": {}},
        {"type": "mcp_tool_use", "id": None, "name": "x", "server_name": "s", "input": {}},
        {"type": "mcp_tool_use", "name": "x", "server_name": "s", "input": {}},
    ],
    ids=[
        "tool_use",
        "tool_result",
        "server result absent",
        "server result null",
        "mcp result absent",
        "server call absent",
        "server call null",
        "mcp call null",
        "mcp call absent",
    ],
)
def test_a_stored_call_or_result_block_with_no_id_is_refused(
    recorder: Recorder, block: dict[str, Any]
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", additional_content={"content_blocks": [block]}),
        UserMessage("again"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "invalid_tool_call_id"


# ---------------------------------------------------------------------------
# result blocks pair by kind; ids read as exact strings; each check on its own
# ---------------------------------------------------------------------------


def _blocks(body: dict[str, Any]) -> list[tuple[str, str]]:
    """Every Anthropic block that names a call, as (type, id), in body order."""
    return [
        (block["type"], block.get("id") or block.get("tool_use_id"))
        for message in body["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if "id" in block or "tool_use_id" in block
    ]


def test_a_server_call_and_a_client_call_under_one_id_in_one_message_are_refused(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("x", "a", {})],
            additional_content={
                "content_blocks": [
                    {"type": "tool_use", "id": "x", "name": "a", "input": {}},
                    {"type": "server_tool_use", "id": "x", "name": "web_search", "input": {}},
                    {"type": "web_search_tool_result", "tool_use_id": "x", "content": []},
                ]
            },
        ),
        ToolResultMessage([ToolResult("x", "", {}, "client output")]),
    ]

    assert _refused(recorder, ROUTE["anthropic"], messages).code == "duplicate_tool_call_id"


def test_a_client_result_naming_only_a_server_call_is_refused(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("t", "a", {})],
            additional_content={
                "content_blocks": [
                    {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
                    {"type": "tool_use", "id": "t", "name": "a", "input": {}},
                ]
            },
        ),
        ToolResultMessage([ToolResult("t", "a", {}, "ok"), ToolResult("s", "", {}, "late")]),
    ]

    assert _refused(recorder, ROUTE["anthropic"], messages).code == "duplicate_tool_call_id"


def test_a_stored_tool_result_block_naming_only_a_server_call_is_refused(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            additional_content={
                "content_blocks": [
                    {"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}},
                    {"type": "tool_result", "tool_use_id": "s", "content": "late"},
                ]
            },
        ),
    ]

    assert _refused(recorder, ROUTE["anthropic"], messages).code == "duplicate_tool_call_id"


class _NeverEqual(str):
    """A str whose equality never holds, so a set cannot find it."""

    def __eq__(self, other: object) -> bool:
        return False

    def __ne__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__


def _call_and_result_ids(route: str, body: dict[str, Any]) -> tuple[list[str], list[str]]:
    if route == "anthropic":
        pairs = _blocks(body)
        return (
            [i for kind, i in pairs if kind == "tool_use"],
            [i for kind, i in pairs if kind == "tool_result"],
        )
    if route == "openai-responses":
        return (
            [item["call_id"] for item in body["input"] if item.get("type") == "function_call"],
            [
                item["call_id"]
                for item in body["input"]
                if item.get("type") == "function_call_output"
            ],
        )
    return (
        [call["id"] for m in body["messages"] for call in m.get("tool_calls") or ()],
        [m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"],
    )


@pytest.mark.parametrize("route", [route[0] for route in ROUTES])
def test_an_id_whose_type_is_a_str_subclass_is_read_as_the_string_it_holds(
    recorder: Recorder, route: str
) -> None:
    responses = route == "openai-responses"
    odd = _NeverEqual("c")

    def rid(value: str) -> str | None:
        return value if responses else None

    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[
                ToolCall(odd, "t", {"n": 1}, result_id=rid(odd)),
                ToolCall("c", "t", {"n": 2}, result_id=rid("c")),
            ],
        ),
        ToolResultMessage(
            [
                ToolResult(odd, "t", {}, "1", tool_call_result_id=rid(odd)),
                ToolResult("c", "t", {}, "2", tool_call_result_id=rid("c")),
            ]
        ),
    ]

    body = _send(recorder, ROUTE[route], messages)

    calls, results = _call_and_result_ids(route, body)
    assert len(set(calls)) == 2
    assert calls[0] == "c"
    assert results == calls


def test_the_last_check_reads_an_id_whose_type_is_a_str_subclass_as_its_string() -> None:
    from prism.providers.wire_ids import refuse_repeated_wire_ids

    sent = [
        {"role": "tool", "tool_call_id": _NeverEqual("c")},
        {"role": "tool", "tool_call_id": "c"},
    ]
    with pytest.raises(PrismError) as raised:
        refuse_repeated_wire_ids(sent)
    assert raised.value.code == "duplicate_tool_call_id"


@pytest.fixture
def no_last_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final body check off, so the pairing is seen on its own."""
    import prism.providers.anthropic.maps as anthropic_maps
    import prism.providers.mistral.maps as mistral_maps
    import prism.providers.openai.chat_completions as chat_maps
    import prism.providers.openai.maps as responses_maps

    for module in (anthropic_maps, mistral_maps, chat_maps, responses_maps):
        monkeypatch.setattr(module, "refuse_repeated_wire_ids", lambda sent: None)


@pytest.mark.parametrize("route", [route[0] for route in ROUTES])
def test_more_results_than_calls_for_an_id_are_refused_by_the_pairing(
    recorder: Recorder, no_last_check: None, route: str
) -> None:
    responses = route == "openai-responses"

    def rid(value: str) -> str | None:
        return value if responses else None

    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[
                ToolCall("c", "t", {"n": 1}, result_id=rid("c")),
                ToolCall("c", "t", {"n": 2}, result_id=rid("c")),
            ],
        ),
        ToolResultMessage(
            [ToolResult("c", "t", {}, str(n), tool_call_result_id=rid("c")) for n in range(3)]
        ),
    ]

    assert _refused(recorder, ROUTE[route], messages).code == "duplicate_tool_call_id"


def test_a_server_result_carried_past_a_paused_turn_goes_under_its_calls_wire_id(
    recorder: Recorder, no_last_check: None
) -> None:
    def server(block_id: str) -> dict[str, Any]:
        return {"type": "server_tool_use", "id": block_id, "name": "web_search", "input": {}}

    def found(block_id: str) -> dict[str, Any]:
        return {"type": "web_search_tool_result", "tool_use_id": block_id, "content": []}

    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", additional_content={"content_blocks": [server("s"), found("s")]}),
        UserMessage("again"),
        # Paused: the search under way, its result in the next turn.
        AssistantMessage("", additional_content={"content_blocks": [server("s")]}),
        AssistantMessage(
            "", additional_content={"content_blocks": [found("s"), server("t"), found("t")]}
        ),
    ]

    body = _send(recorder, ROUTE["anthropic"], messages)

    assert _blocks(body) == [
        ("server_tool_use", "s"),
        ("web_search_tool_result", "s"),
        ("server_tool_use", "s_1"),
        ("web_search_tool_result", "s_1"),
        ("server_tool_use", "t"),
        ("web_search_tool_result", "t"),
    ]


def test_the_comparison_joins_only_adjacent_tool_result_turns() -> None:
    def results(*ids: str) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": i, "content": i} for i in ids],
        }

    text = {"role": "user", "content": [{"type": "text", "text": "t"}]}
    plain = {"role": "user", "content": "t"}
    assistant = {"role": "assistant", "content": [{"type": "text", "text": "a"}]}

    assert _user_turns_joined([results("a"), results("b")]) == [results("a", "b")]
    for unchanged in (
        [text, results("a")],
        [results("a"), text],
        [plain, results("a")],
        [results("a"), assistant, results("b")],
        [results("a"), {"role": "user", "content": []}],
        [text, text],
    ):
        assert _user_turns_joined(unchanged) == unchanged
    for vector in CORE:
        messages = vector["expected"].get("messages")
        if (
            messages is not None
            and vector["id"] != "core-results-split-over-two-messages-placed-together"
        ):
            assert _user_turns_joined(messages) == messages, vector["id"]


def test_a_step_whose_id_and_name_group_has_more_results_than_calls_keeps_row_order() -> None:
    from prism.value_objects.replayable_messages import results_in_call_order

    results = [
        ToolResult("z", "c", {}, "ok z"),
        ToolResult("x", "a", {}, "ok x a 1"),
        ToolResult("x", "a", {}, "ok x a 2"),
    ]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            tool_calls=[ToolCall("x", "a", {}), ToolCall("x", "b", {}), ToolCall("z", "c", {})],
        ),
        ToolResultMessage(results),
    ]

    ordered = results_in_call_order(messages)

    last = ordered[2]
    assert isinstance(last, ToolResultMessage)
    assert [result.result for result in last.tool_results] == ["ok z", "ok x a 1", "ok x a 2"]


def test_renaming_a_replayed_block_leaves_the_stored_block_unchanged() -> None:
    from prism.providers.wire_ids import apply_stored_ids

    stored = {"type": "tool_use", "id": "x", "name": "a", "input": {}}
    items: list[dict[str, Any]] = [stored]

    apply_stored_ids(items, {0: {"id": "x_1"}})

    assert items[0] == {"type": "tool_use", "id": "x_1", "name": "a", "input": {}}
    assert list(items[0]) == ["type", "id", "name", "input"]
    assert stored == {"type": "tool_use", "id": "x", "name": "a", "input": {}}


@pytest.mark.parametrize("stored_input", ["{worse", {"q": 1}], ids=["malformed", "readable"])
def test_a_stored_block_never_holds_a_call_whose_arguments_cannot_be_read(
    recorder: Recorder, stored_input: Any
) -> None:
    """Unreadable arguments are no arguments: the stored block holds no call, so
    the call is appended, and an appended call with unusable arguments is refused."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("c", "g", "{bad")],
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "c", "name": "g", "input": stored_input}
                ]
            },
        ),
        ToolResultMessage([ToolResult("c", "g", {}, "ok")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code in ("malformed_tool_call_arguments", "duplicate_tool_call_id")


def test_a_malformed_stored_block_never_holds_a_call_by_two_unreadable_arguments(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall("call_b", "g", "{bad"),
                ToolCall("call_a", "f", {}),
                ToolCall("call_b", "g", {"q": "0.2.0"}),
            ],
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "call_b", "name": "g", "input": "{worse"}
                ]
            },
        ),
        ToolResultMessage(
            [
                ToolResult("call_b", "g", {}, "g one"),
                ToolResult("call_a", "f", {}, "a"),
                ToolResult("call_b", "g", {"q": "0.2.0"}, "g two"),
            ]
        ),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code in ("malformed_tool_call_arguments", "duplicate_tool_call_id")


@pytest.mark.parametrize("stored_arguments", ["{worse", '{"q":1}'], ids=["malformed", "readable"])
def test_a_stored_item_never_holds_a_call_whose_arguments_cannot_be_read(
    recorder: Recorder, stored_arguments: str
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("fc", "g", "{bad", result_id="c")],
            {
                "output_items": [
                    {
                        "type": "function_call",
                        "id": "fc",
                        "call_id": "c",
                        "name": "g",
                        "arguments": stored_arguments,
                    }
                ]
            },
        ),
        ToolResultMessage([ToolResult("fc", "g", {}, "ok", tool_call_result_id="c")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code in ("malformed_tool_call_arguments", "duplicate_tool_call_id")


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_stored_record_of_a_malformed_call_holds_it_and_is_sent_empty_once_answered(
    recorder: Recorder, route_name: str
) -> None:
    """The provider's own record of a call whose arguments could not be read
    (same id, same tool name, same raw text) holds it: one call is sent, with
    {}, and its result pairs with it."""
    stored: dict[str, Any]
    if route_name == "anthropic":
        call = ToolCall("c", "g", "{bad")
        result = ToolResult("c", "g", {}, "failed")
        stored = {"content_blocks": [{"type": "tool_use", "id": "c", "name": "g", "input": "{bad"}]}
    else:
        call = ToolCall("fc", "g", "{bad", result_id="c")
        result = ToolResult("fc", "g", {}, "failed", tool_call_result_id="c")
        stored = {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc",
                    "call_id": "c",
                    "name": "g",
                    "arguments": "{bad",
                }
            ]
        }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([result]),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE[route_name], messages)
    if route_name == "anthropic":
        uses = [
            block
            for turn in body["messages"]
            if isinstance(turn["content"], list)
            for block in turn["content"]
            if block.get("type") == "tool_use"
        ]
        assert [(u["id"], u["name"], u["input"]) for u in uses] == [("c", "g", {})]
    else:
        calls = [item for item in body["input"] if item.get("type") == "function_call"]
        assert [(c["call_id"], c["name"], c["arguments"]) for c in calls] == [("c", "g", "{}")]
    assert _sent(body, route_name)[-1][1] == "c"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize(
    ("stored_name", "stored_text"),
    [("g", "{worse"), ("f", "{bad"), ("g", "{}")],
    ids=["other raw text", "other name", "placeholder"],
)
def test_a_stored_entry_holds_a_malformed_call_only_as_its_exact_record(
    recorder: Recorder, route_name: str, stored_name: str, stored_text: str
) -> None:
    """Another raw text, another tool name or a {} placeholder holds no malformed
    call, and is compared with nothing: the call is refused for its unusable
    arguments."""
    stored: dict[str, Any]
    if route_name == "anthropic":
        call = ToolCall("c", "g", "{bad")
        result = ToolResult("c", "g", {}, "failed")
        stored_input: Any = {} if stored_text == "{}" else stored_text
        stored = {
            "content_blocks": [
                {"type": "tool_use", "id": "c", "name": stored_name, "input": stored_input}
            ]
        }
    else:
        call = ToolCall("fc", "g", "{bad", result_id="c")
        result = ToolResult("fc", "g", {}, "failed", tool_call_result_id="c")
        stored = {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc",
                    "call_id": "c",
                    "name": stored_name,
                    "arguments": stored_text,
                }
            ]
        }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([result]),
        UserMessage("again"),
    ]
    assert _refused(recorder, ROUTE[route_name], messages).code == "malformed_tool_call_arguments"


def _function_calls(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in body["input"] if item.get("type") == "function_call"]


def _outputs(body: dict[str, Any]) -> dict[str, Any]:
    return {
        item["output"]: item["call_id"]
        for item in body["input"]
        if item.get("type") == "function_call_output"
    }


def test_a_result_with_an_empty_id_answers_no_malformed_call(recorder: Recorder) -> None:
    """An empty id is no id: a result naming "" answers no call whose own id is
    "", so a malformed call it seems to answer is still refused."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("", "f", "{bad", result_id="call_a")]),
        ToolResultMessage([ToolResult("", "f", {}, "failed", tool_call_result_id="b")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "malformed_tool_call_arguments"


def test_a_stored_record_with_an_empty_item_id_is_sent_without_one(recorder: Recorder) -> None:
    item = {"type": "function_call", "id": "", "call_id": "c", "name": "g", "arguments": "{bad"}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("", "g", "{bad", result_id="c")], {"output_items": [item]}),
        ToolResultMessage([ToolResult("", "g", {}, "failed", tool_call_result_id="c")]),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["openai-responses"], messages)
    assert _function_calls(body) == [
        {"type": "function_call", "call_id": "c", "name": "g", "arguments": "{}"}
    ]
    assert item["id"] == ""


def test_a_later_call_is_answered_before_an_earlier_stored_item_holding_none(
    recorder: Recorder,
) -> None:
    """Calls with no output between them are one Responses run; a result naming
    an id answers the run's tool call with it, not a stored item that holds no
    call and only shares its id."""
    stray = {
        "type": "function_call",
        "id": "c",
        "call_id": "call_a",
        "name": "f",
        "arguments": '{"d":1}',
    }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_b", "f", {"q": 1})], {"output_items": [stray]}),
        AssistantMessage("", [ToolCall("c", "f", {"q": 2})]),
        ToolResultMessage(
            [
                ToolResult("fc_b", "f", {}, "first"),
                ToolResult("c", "f", {"q": 2}, "second"),
                # The stored item, answered by its call id: stored content
                # carries no call of its own that nothing answers.
                ToolResult("ghost", "f", {}, "third", tool_call_result_id="call_a"),
            ]
        ),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["openai-responses"], messages)
    by_args = {item["arguments"]: item["call_id"] for item in _function_calls(body)}
    assert _outputs(body)["second"] == by_args['{"q":2}']
    assert _outputs(body)["second"] != "call_a"
    assert _outputs(body)["third"] == "call_a"


def test_a_result_naming_another_call_of_a_shared_call_id_is_refused(recorder: Recorder) -> None:
    """Two calls share a call id; the result found first by it names the other
    call by its own id, which is a contradiction, not an answer."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall("a", "g", {"q": 1}, result_id="b"),
                ToolCall("x", "g", {"q": 2}, result_id="b"),
            ],
        ),
        ToolResultMessage(
            [
                ToolResult("x", "g", {}, "for x", tool_call_result_id="b"),
                ToolResult("a", "g", {}, "for a", tool_call_result_id="b"),
            ]
        ),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "duplicate_tool_call_id"


def test_a_stored_item_under_a_calls_item_id_with_another_call_id_is_refused(
    recorder: Recorder,
) -> None:
    """A stored item under a call's item id, with a call id other than the
    call's own, contradicts the call: refused as stored content before pairing."""
    stray = {
        "type": "function_call",
        "id": "b",
        "call_id": "a",
        "name": "f",
        "arguments": '{"d":1}',
    }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "", [ToolCall("b", "f", {"q": 1}, result_id="c")], {"output_items": [stray]}
        ),
        ToolResultMessage([ToolResult("b", "f", {"q": 1}, "ok", tool_call_result_id="a")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "unreplayable_stored_content"


def test_a_concrete_result_against_an_entry_whose_arguments_cannot_be_read_is_refused(
    recorder: Recorder,
) -> None:
    """A stored block holding no call, with arguments that cannot be read, takes
    no surplus result carrying arguments: only absent or {} arguments make no
    claim, so the second same-id result contradicts it. (Wire property seed 2026,
    conversation 185.)"""
    messages: list[Message] = [
        UserMessage("q0"),
        AssistantMessage(
            "",
            [ToolCall("a", "f", {"q": "0.0.1"})],
            {
                "content_blocks": [
                    {"type": "thinking", "thinking": "Thinking.", "signature": "sig"},
                    {"type": "text", "text": "t"},
                    {"type": "tool_use", "id": "a", "name": "f", "input": "{bad"},
                ]
            },
        ),
        ToolResultMessage(
            [
                ToolResult("a", "f", {"q": "0.0.1"}, "stray"),
                ToolResult("a", "f", {"q": "0.0.1"}, "real"),
            ]
        ),
        UserMessage("end"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code == "duplicate_tool_call_id"


def test_a_concrete_result_against_a_stored_item_whose_arguments_cannot_be_read_is_refused(
    recorder: Recorder,
) -> None:
    item = {"type": "function_call", "id": "fc", "call_id": "zz", "name": "f", "arguments": "{bad"}
    messages: list[Message] = [
        UserMessage("q0"),
        AssistantMessage("", [ToolCall("fc", "f", {"q": "1"})], {"output_items": [item]}),
        ToolResultMessage(
            [
                ToolResult("fc", "f", {"q": "1"}, "stray"),
                ToolResult("fc", "f", {"q": "1"}, "real"),
            ]
        ),
        UserMessage("end"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize("args", [{}, None], ids=["empty", "absent"])
def test_an_answered_malformed_call_with_its_record_replays_when_the_result_claims_nothing(
    recorder: Recorder, route_name: str, args: Any
) -> None:
    stored: dict[str, Any]
    if route_name == "anthropic":
        call = ToolCall("c", "g", "{bad")
        result = ToolResult("c", "g", args, "failed")
        stored = {"content_blocks": [{"type": "tool_use", "id": "c", "name": "g", "input": "{bad"}]}
    else:
        call = ToolCall("fc", "g", "{bad", result_id="c")
        result = ToolResult("fc", "g", args, "failed", tool_call_result_id="c")
        stored = {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc",
                    "call_id": "c",
                    "name": "g",
                    "arguments": "{bad",
                }
            ]
        }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([result]),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE[route_name], messages)
    assert _sent(body, route_name)[-1][1] == "c"


@pytest.mark.parametrize("answered", [False, True], ids=["unanswered", "answered"])
def test_a_server_result_naming_only_a_client_call_is_refused(
    recorder: Recorder, answered: bool
) -> None:
    """Refused by kind itself: unanswered, nothing else on the request repeats the id."""
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "",
            [ToolCall("x", "a", {})],
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "x", "name": "a", "input": {}},
                    {"type": "web_search_tool_result", "tool_use_id": "x", "content": []},
                ]
            },
        ),
        ToolResultMessage([ToolResult("x", "a", {}, "out")]) if answered else UserMessage("next"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code == "duplicate_tool_call_id"


def test_two_responses_calls_with_empty_item_ids_are_both_sent_without_one(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall("", "f", {"q": 1}, result_id="c1"),
                ToolCall("", "f", {"q": 2}, result_id="c2"),
            ],
        ),
        ToolResultMessage(
            [
                ToolResult("", "f", {}, "one", tool_call_result_id="c1"),
                ToolResult("", "f", {}, "two", tool_call_result_id="c2"),
            ]
        ),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["openai-responses"], messages)
    sent = _function_calls(body)
    assert [item["call_id"] for item in sent] == ["c1", "c2"]
    assert all("id" not in item for item in sent), sent


def test_an_empty_result_name_places_no_result_where_an_id_repeats(recorder: Recorder) -> None:
    """An empty name is no name: where the id repeats, the result cannot be
    placed, the step keeps row order, and the contradiction that leaves is
    refused, even when a call of the step is named ""."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("b", "x", {"n": 1}), ToolCall("b", "", {"n": 2})]),
        ToolResultMessage([ToolResult("b", "", {}, "empty"), ToolResult("b", "x", {}, "x")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code == "duplicate_tool_call_id"


#: Stored entries holding no call that share an id with a call of their
#: message: they take no result, so a surplus result is a count mismatch.
SHARED_ID_STRAYS: list[dict[str, Any]] = [
    {
        "id": "core-anthropic-stored-block-holding-no-call-takes-no-result",
        "title": "a stored tool_use block holding no call, sharing its id with the call of its message, takes no result: the surplus result is refused",
        "provider": "anthropic",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "b", "name": "g", "arguments": {"q": 1}}],
                "content_blocks": [
                    {"type": "tool_use", "id": "b", "name": "g", "input": {"q": 1}},
                    {"type": "tool_use", "id": "b", "name": "g", "input": {"d": 1}},
                ],
            },
            {
                "role": "tool_results",
                "results": [
                    {"id": "b", "name": "g", "content": "first"},
                    {"id": "b", "name": "g", "content": "second"},
                ],
            },
            {"role": "user", "content": "again"},
        ],
        "expected": {"refused": "duplicate_tool_call_id"},
    },
    {
        "id": "core-anthropic-stored-record-and-stray-take-one-result",
        "title": "a malformed call held by its exact record beside a readable block holding no call with its id: the surplus result is refused",
        "provider": "anthropic",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "b", "name": "g", "arguments": "{bad"}],
                "content_blocks": [
                    {"type": "tool_use", "id": "b", "name": "g", "input": "{bad"},
                    {"type": "tool_use", "id": "b", "name": "g", "input": {"d": 1}},
                ],
            },
            {
                "role": "tool_results",
                "results": [
                    {"id": "b", "name": "g", "content": "first"},
                    {"id": "b", "name": "g", "content": "second"},
                ],
            },
            {"role": "user", "content": "again"},
        ],
        "expected": {"refused": "duplicate_tool_call_id"},
    },
    {
        "id": "core-responses-stored-item-holding-no-call-takes-no-result",
        "title": "a stored function_call holding no call, sharing its call id with the call of its message, takes no result: the surplus result is refused",
        "provider": "openai-responses",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "fc", "name": "g", "arguments": {"q": 1}, "call_id": "c"}],
                "output_items": [
                    {
                        "type": "function_call",
                        "id": "fc",
                        "call_id": "c",
                        "name": "g",
                        "arguments": '{"q":1}',
                    },
                    {
                        "type": "function_call",
                        "id": "fc2",
                        "call_id": "c",
                        "name": "g",
                        "arguments": '{"d":1}',
                    },
                ],
            },
            {
                "role": "tool_results",
                "results": [
                    {"id": "fc", "name": "g", "call_id": "c", "content": "first"},
                    {"id": "fc", "name": "g", "call_id": "c", "content": "second"},
                ],
            },
            {"role": "user", "content": "again"},
        ],
        "expected": {"refused": "duplicate_tool_call_id"},
    },
]


@pytest.mark.parametrize(
    "vector", SHARED_ID_STRAYS, ids=[vector["id"] for vector in SHARED_ID_STRAYS]
)
def test_a_stored_entry_holding_no_call_takes_no_result_where_a_call_has_its_id(
    recorder: Recorder, vector: dict[str, Any]
) -> None:
    refused = _refused(recorder, ROUTE[vector["provider"]], _core_messages(vector["messages"]))
    assert refused.code == vector["expected"]["refused"]


def test_a_stored_block_holding_no_call_whose_id_no_call_has_still_takes_its_result(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("b", "g", {"q": 1})],
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "b", "name": "g", "input": {"q": 1}},
                    {"type": "tool_use", "id": "z", "name": "g", "input": {"d": 1}},
                ]
            },
        ),
        ToolResultMessage([ToolResult("b", "g", {}, "first"), ToolResult("z", "g", {}, "z")]),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["anthropic"], messages)
    assert [entry for entry in _sent(body, "anthropic") if entry[0] == "result"] == [
        ("result", "b", "first"),
        ("result", "z", "z"),
    ]


def test_responses_calls_with_no_item_id_and_a_call_id_repeated_across_steps_are_sent(
    recorder: Recorder,
) -> None:
    """A result with no id and a call id pairs by its call id; a call id used
    in an earlier step is renamed, not refused."""
    messages: list[Message] = [UserMessage("go")]
    for step in range(2):
        messages += [
            AssistantMessage("", [ToolCall("", "f", {"q": step}, result_id="c")]),
            ToolResultMessage([ToolResult("", "f", {}, f"r{step}", tool_call_result_id="c")]),
            UserMessage(f"again {step}"),
        ]
    body = _send(recorder, ROUTE["openai-responses"], messages)
    calls = _function_calls(body)
    assert [item["call_id"] for item in calls] == ["c", "c_1"]
    assert all("id" not in item for item in calls), calls
    assert _outputs(body) == {"r0": "c", "r1": "c_1"}


def test_a_stored_item_holding_no_call_lends_no_call_id_across_a_run(recorder: Recorder) -> None:
    """A Responses run spans messages: an earlier message's item holding no call
    still gives a result naming a later call's id no other call id to use."""
    stray = {
        "type": "function_call",
        "id": "b",
        "call_id": "a",
        "name": "f",
        "arguments": '{"d":1}',
    }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"output_items": [stray]}),
        AssistantMessage("", [ToolCall("b", "f", {"q": 1}, result_id="c")]),
        ToolResultMessage([ToolResult("b", "f", {"q": 1}, "ok", tool_call_result_id="a")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "unresolved_tool_result"


@pytest.mark.parametrize(
    "result_id", ["fc_9", "ghost", ""], ids=["other id", "id naming no call", "empty id"]
)
def test_a_result_reaching_a_lone_call_by_call_id_under_another_tool_name_is_refused(
    recorder: Recorder, result_id: str
) -> None:
    """Found only through its call id, a result stating another tool's name
    contradicts the lone call it would answer."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_a", "delete", {"q": "1"}, result_id="call_a")]),
        ToolResultMessage([ToolResult(result_id, "lookup", {}, "r", tool_call_result_id="call_a")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("result_id", ["ghost", ""], ids=["id naming no call", "empty id"])
def test_a_result_reaching_a_lone_call_by_call_id_with_other_arguments_is_sent(
    recorder: Recorder, result_id: str
) -> None:
    """A lone call's arguments are never compared with its result's."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_a", "f", {"q": "1"}, result_id="call_a")]),
        ToolResultMessage(
            [ToolResult(result_id, "f", {"q": "2"}, "r", tool_call_result_id="call_a")]
        ),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["openai-responses"], messages)
    assert [item["call_id"] for item in _function_calls(body)] == ["call_a"]
    assert _outputs(body) == {"r": "call_a"}


def test_a_result_for_a_lone_call_stating_other_arguments_by_its_id_is_sent(
    recorder: Recorder,
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("a", "f", {"q": "1"})]),
        ToolResultMessage([ToolResult("a", "f", {"q": "2"}, "r")]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE["anthropic"], messages)


@pytest.mark.parametrize("args", [{}, {"q": 1}], ids=["no args", "first call's args"])
def test_two_host_built_calls_sharing_a_call_id_with_one_result_are_refused(
    recorder: Recorder, args: dict[str, Any]
) -> None:
    """Two calls share call_a and one result answers: which one it answers
    cannot be known, so the count mismatch is refused, not sent with a call
    left unanswered."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall("", "f", {"q": 1}, result_id="call_a"),
                ToolCall("", "f", {"q": 2}, result_id="call_a"),
            ],
        ),
        ToolResultMessage([ToolResult("", "f", args, "r", tool_call_result_id="call_a")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "duplicate_tool_call_id"


def _held_and_stray(stray_id: str, stray_call_id: str) -> list[dict[str, Any]]:
    return [
        {"type": "function_call", "id": "fc", "call_id": "c", "name": "g", "arguments": '{"q":1}'},
        {
            "type": "function_call",
            "id": stray_id,
            "call_id": stray_call_id,
            "name": "g",
            "arguments": '{"d":1}',
        },
    ]


@pytest.mark.parametrize(
    ("stray_id", "stray_call_id", "second", "code"),
    [
        ("fc", "c2", "c2", "unreplayable_stored_content"),
        ("c", "zz", "zz", "duplicate_tool_call_id"),
        ("fz", "c", "c", "duplicate_tool_call_id"),
    ],
    ids=[
        "shares the item id, own call id",
        "item id is the call's call id",
        "own item id, shares the call id",
    ],
)
def test_a_stored_item_holding_no_call_sharing_any_id_of_a_call_takes_no_result(
    recorder: Recorder, stray_id: str, stray_call_id: str, second: str, code: str
) -> None:
    """Having the call's call id as its item id, or sharing its call id, is
    sharing an id: the item takes no result, so a second result is refused.
    Under the call's item id with another call id it contradicts the call, and
    is refused as stored content before pairing."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("fc", "g", {"q": 1}, result_id="c")],
            {"output_items": _held_and_stray(stray_id, stray_call_id)},
        ),
        ToolResultMessage(
            [
                ToolResult("", "g", {}, "first", tool_call_result_id="c"),
                ToolResult("", "g", {}, "second", tool_call_result_id=second),
            ]
        ),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == code


_ANY_ROUTE = ["anthropic", "openai-chat", "mistral", "openai-responses"]

#: A later step's ids, each with an empty one somewhere: (call id, call result
#: id, result id, result's result id), and the routes that refuse it.
_LATER_EMPTY: list[tuple[str, tuple[str, str | None, str, str | None], list[str]]] = [
    ("both empty", ("", None, "", None), _ANY_ROUTE),
    ("call empty", ("", None, "x", None), _ANY_ROUTE),
    ("result empty", ("x", None, "", None), _ANY_ROUTE),
    # Named by a result id: usable only where results pair by it (Responses).
    ("both empty with a result id", ("", "c", "", "c"), ["anthropic", "openai-chat", "mistral"]),
]


@pytest.mark.parametrize(
    ("route_name", "later"),
    [(route_name, later) for _label, later, routes in _LATER_EMPTY for route_name in routes],
    ids=[
        f"{label}-{route_name}" for label, _later, routes in _LATER_EMPTY for route_name in routes
    ],
)
def test_an_empty_id_anywhere_is_refused_before_any_step_is_paired(
    recorder: Recorder, route_name: str, later: tuple[str, str | None, str, str | None]
) -> None:
    """The id check runs over the whole request first: a later step's empty id,
    on a call or on a result, is refused as invalid even when an earlier
    step's pairing is ambiguous."""
    call_id, call_result_id, result_id, result_result_id = later
    messages: list[Message] = [
        UserMessage("q"),
        AssistantMessage(
            "",
            [
                ToolCall("call_0", "g", {"q": "0.0.0"}),
                ToolCall("call_0", "f", {"q": "0.0.1"}),
                ToolCall("call_0", "g", {"q": "0.0.2"}),
            ],
        ),
        ToolResultMessage(
            [
                ToolResult("call_0", "g", {"q": "0.0.2"}, "res 0.0.2"),
                ToolResult("call_0", "f", {"q": "0.0.1"}, "res 0.0.1"),
                ToolResult("call_0", "g", {"q": "0.0.0"}, "res 0.0.0"),
            ]
        ),
        UserMessage("q0"),
        AssistantMessage("", [ToolCall(call_id, "f", {"q": "0.1.0"}, result_id=call_result_id)]),
        ToolResultMessage(
            [
                ToolResult(
                    result_id,
                    "f",
                    {"q": "0.1.0"},
                    "res 0.1.0",
                    tool_call_result_id=result_result_id,
                )
            ]
        ),
        UserMessage("q1"),
    ]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "invalid_tool_call_id"


@pytest.mark.parametrize(
    ("first_id", "second_id", "result_own_id"),
    [
        ("fc_1", "fc_2", ""),
        ("fc_1", "fc_2", "call_a"),
        ("", "x", ""),
        ("x", "", ""),
    ],
    ids=[
        "R1 empty result id",
        "R2 result id names no call",
        "Q1 empty item first",
        "Q2 empty item second",
    ],
)
def test_a_result_placed_by_a_shared_call_id_alone_needs_every_sharing_call_answered(
    recorder: Recorder, first_id: str, second_id: str, result_own_id: str
) -> None:
    """Placed by its call id alone, a result leaves another call with that call
    id unanswered: fewer results than such calls is refused, nothing sent."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall(first_id, "f", {"q": 1}, result_id="call_a"),
                ToolCall(second_id, "f", {"q": 2}, result_id="call_a"),
            ],
        ),
        ToolResultMessage([ToolResult(result_own_id, "f", {}, "r", tool_call_result_id="call_a")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "duplicate_tool_call_id"


def _other_tool_stored(route_name: str) -> tuple[ToolCall, ToolResult, dict[str, Any]]:
    if route_name == "anthropic":
        return (
            ToolCall("t1", "lookup", {"q": "x"}),
            ToolResult("t1", "lookup", {}, "found"),
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": "x"}},
                    {
                        "type": "tool_use",
                        "id": "toolu_X",
                        "name": "other_tool",
                        "input": {"q": "z"},
                    },
                ]
            },
        )
    return (
        ToolCall("fc_1", "lookup", {"q": "x"}, result_id="t1"),
        ToolResult("fc_1", "lookup", {}, "found", tool_call_result_id="t1"),
        {
            "output_items": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "t1",
                    "name": "lookup",
                    "arguments": '{"q":"x"}',
                },
                {
                    "type": "function_call",
                    "id": "fc_X",
                    "call_id": "toolu_X",
                    "name": "other_tool",
                    "arguments": '{"q":"z"}',
                },
            ]
        },
    )


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_stored_call_no_tool_call_holds_and_no_result_answers_is_refused(
    recorder: Recorder, route_name: str
) -> None:
    """Stored content may not carry a call of its own: one that no tool call
    of its message holds and no result answers is refused before sending."""
    call, result, stored = _other_tool_stored(route_name)
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([result]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "unreplayable_stored_content"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_stored_call_on_a_message_with_no_tool_calls_that_a_result_answers_is_sent(
    recorder: Recorder, route_name: str
) -> None:
    _call, _result, stored = _other_tool_stored(route_name)
    entries = next(iter(stored.values()))
    if route_name == "anthropic":
        result = ToolResult("toolu_X", "other_tool", {}, "ran")
    else:
        result = ToolResult("fc_X", "other_tool", {}, "ran", tool_call_result_id="toolu_X")
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {next(iter(stored)): entries[1:]}),
        ToolResultMessage([result]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


@pytest.mark.parametrize("route_name", ["anthropic", "openai-chat", "mistral", "openai-responses"])
@pytest.mark.parametrize(
    ("args", "name"),
    [({"q": "a"}, "probe"), ({}, "other")],
    ids=["other arguments", "other name"],
)
def test_a_result_contradicting_its_call_is_refused_where_the_id_repeats_in_another_step(
    recorder: Recorder, route_name: str, args: dict[str, Any], name: str
) -> None:
    """An id that repeats anywhere in the request, another step too, leaves a
    result's name and arguments compared with the call it pairs with."""
    responses = route_name == "openai-responses"
    rid = "c1" if responses else None
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "probe", {"q": "a"}, result_id=rid)]),
        ToolResultMessage([ToolResult("c1", "probe", {"q": "a"}, "ok a", tool_call_result_id=rid)]),
        AssistantMessage("", [ToolCall("c1", "probe", {"q": "b"}, result_id=rid)]),
        ToolResultMessage([ToolResult("c1", name, args, "again", tool_call_result_id=rid)]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-chat", "mistral", "openai-responses"])
@pytest.mark.parametrize("args", [{}, None], ids=["empty", "absent"])
def test_a_result_claiming_no_arguments_is_sent_where_the_id_repeats_in_another_step(
    recorder: Recorder, route_name: str, args: Any
) -> None:
    responses = route_name == "openai-responses"
    rid = "c1" if responses else None
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "probe", {"q": "a"}, result_id=rid)]),
        ToolResultMessage([ToolResult("c1", "probe", {"q": "a"}, "ok a", tool_call_result_id=rid)]),
        AssistantMessage("", [ToolCall("c1", "probe", {"q": "b"}, result_id=rid)]),
        ToolResultMessage([ToolResult("c1", "probe", args, "again", tool_call_result_id=rid)]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


def _stored_without_call(route_name: str) -> tuple[dict[str, Any], str, str | None]:
    """Stored content holding no call: the content, the id a result names it
    by, and on Responses the call id it shares."""
    if route_name == "anthropic":
        block = {"type": "tool_use", "id": "c1", "name": "probe", "input": {"q": "a"}}
        return {"content_blocks": [block]}, "c1", None
    item = {
        "type": "function_call",
        "id": "fc_s",
        "call_id": "call_x",
        "name": "probe",
        "arguments": '{"q":"a"}',
        "status": "completed",
    }
    return {"output_items": [item]}, "fc_s", "call_x"


def _stored_then_call(
    route_name: str, first: dict[str, Any] | None, second: dict[str, Any] | None
) -> list[Message]:
    """A stored call holding no call of its message, answered; then a step whose
    call shares its id (on Responses, its call id), answered."""
    stored, stored_id, rid = _stored_without_call(route_name)
    later = "c1" if rid is None else "fc_2"
    return [
        UserMessage("go"),
        AssistantMessage("", [], stored),
        ToolResultMessage([ToolResult(stored_id, "probe", first, "ok a", tool_call_result_id=rid)]),
        AssistantMessage("", [ToolCall(later, "probe", {"q": "b"}, result_id=rid)]),
        ToolResultMessage([ToolResult(later, "probe", second, "ok b", tool_call_result_id=rid)]),
        UserMessage("again"),
    ]


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize(
    ("first", "second"),
    [({}, {"q": "a"}), ({"q": "b"}, {}), ({"q": "b"}, {"q": "b"})],
    ids=["later step states the stored arguments", "own step states the later call's", "both"],
)
def test_stored_content_holding_no_call_counts_where_its_id_repeats(
    recorder: Recorder,
    route_name: str,
    first: dict[str, Any],
    second: dict[str, Any],
) -> None:
    """Stored content holding no call counts when finding the ids that repeat:
    a result it takes is compared with its stored name and arguments, and a
    later call sharing its id with the arguments that call was made with."""
    refused = _refused(recorder, ROUTE[route_name], _stored_then_call(route_name, first, second))
    assert refused.code == "duplicate_tool_call_id"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize(
    ("first", "second"),
    [({}, {"q": "b"}), ({"q": "a"}, {"q": "b"}), (None, None), ({}, {})],
    ids=["own arguments", "each its own", "absent", "empty"],
)
def test_stored_content_holding_no_call_whose_id_repeats_is_sent_when_results_agree(
    recorder: Recorder,
    route_name: str,
    first: dict[str, Any] | None,
    second: dict[str, Any] | None,
) -> None:
    _send(recorder, ROUTE[route_name], _stored_then_call(route_name, first, second))


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_stored_content_holding_no_call_with_an_id_of_its_own_leaves_its_result_uncompared(
    recorder: Recorder, route_name: str
) -> None:
    """An id appearing once in the whole request leaves its result's arguments uncompared."""
    stored, stored_id, rid = _stored_without_call(route_name)
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], stored),
        ToolResultMessage(
            [ToolResult(stored_id, "probe", {"q": "z"}, "ok a", tool_call_result_id=rid)]
        ),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


def _unheld_stored(route_name: str) -> dict[str, Any]:
    """Stored content carrying a call no tool call of its message holds."""
    if route_name == "anthropic":
        return {
            "content_blocks": [
                {"type": "tool_use", "id": "toolu_X", "name": "other_tool", "input": {}}
            ]
        }
    item = {
        "type": "function_call",
        "id": "fc_X",
        "call_id": "toolu_X",
        "name": "other_tool",
        "arguments": "{}",
    }
    return {"output_items": [item]}


def _answered_turn(route_name: str) -> list[Message]:
    rid = "c2" if route_name == "openai-responses" else None
    call = "fc_2" if rid else "t2"
    return [
        AssistantMessage("", [ToolCall(call, "f", {}, result_id=rid)]),
        ToolResultMessage([ToolResult(call, "f", {}, "r", tool_call_result_id=rid)]),
    ]


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize("where", ["earlier", "later"])
def test_an_unheld_unanswered_stored_call_is_refused_in_any_turn(
    recorder: Recorder, route_name: str, where: str
) -> None:
    """Every turn is checked, not only the first or the last: a stored call no
    tool call holds and no result answers is refused wherever it is."""
    stored = [AssistantMessage("", [], _unheld_stored(route_name)), UserMessage("q")]
    turn = _answered_turn(route_name)
    middle = [*stored, *turn] if where == "earlier" else [*turn, UserMessage("q"), *stored[:1]]
    messages: list[Message] = [UserMessage("go"), *middle, UserMessage("again")]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "unreplayable_stored_content"


def test_an_anthropic_stray_sharing_a_pending_calls_id_is_refused(recorder: Recorder) -> None:
    """A stored block sharing its id with a call of its message, under another
    name, takes no result and holds no call: it is refused, not sent beside it."""
    stray = {"type": "tool_use", "id": "t1", "name": "other_tool", "input": {"q": "z"}}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("t1", "lookup", {"q": "x"})], {"content_blocks": [stray]}),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["anthropic"], messages)
    assert refused.code == "unreplayable_stored_content"


def test_a_responses_stray_sharing_only_an_answered_calls_item_id_is_refused(
    recorder: Recorder,
) -> None:
    """A stored item sharing only its item id with an answered call, under a call
    id of its own, takes no result: the call's result does not answer it."""
    stray = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "zz",
        "name": "other_tool",
        "arguments": '{"q":"z"}',
    }
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("fc_1", "lookup", {"q": "x"}, result_id="t1")],
            {"output_items": [stray]},
        ),
        ToolResultMessage([ToolResult("fc_1", "lookup", {}, "found", tool_call_result_id="t1")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "unreplayable_stored_content"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize("args", ["]", '{"q":"b"}', ["q"]], ids=["unreadable", "text", "list"])
def test_result_arguments_that_are_no_mapping_make_no_claim_where_the_id_repeats(
    recorder: Recorder, route_name: str, args: Any
) -> None:
    """A result's arguments claim a call only as a mapping: a stored call whose
    arguments cannot be read, answered by a result carrying the same text, is
    sent although its id repeats in a later step."""
    responses = route_name == "openai-responses"
    rid = "call_1" if responses else None
    first = "fc_1" if responses else "c1"
    later = "fc_2" if responses else "c1"
    if responses:
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "p"}
        stored: dict[str, Any] = {
            "output_items": [{**item, "arguments": "]", "status": "completed"}]
        }
    else:
        stored = {"content_blocks": [{"type": "tool_use", "id": "c1", "name": "p", "input": "]"}]}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall(first, "p", "]", result_id=rid)], stored),
        ToolResultMessage([ToolResult(first, "p", args, "not run", tool_call_result_id=rid)]),
        AssistantMessage("", [ToolCall(later, "p", {"q": "b"}, result_id=rid)]),
        ToolResultMessage([ToolResult(later, "p", {"q": "b"}, "ok", tool_call_result_id=rid)]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


def _contradiction(route_name: str) -> list[Message]:
    """Two steps sharing an id, the second's result stating the first call's arguments."""
    rid = "call_x" if route_name == "openai-responses" else None
    first, second = ("fc_1", "fc_2") if rid else ("c1", "c1")
    return [
        AssistantMessage("", [ToolCall(first, "probe", {"q": "a"}, result_id=rid)]),
        ToolResultMessage([ToolResult(first, "probe", {"q": "a"}, "a", tool_call_result_id=rid)]),
        AssistantMessage("", [ToolCall(second, "probe", {"q": "b"}, result_id=rid)]),
        ToolResultMessage([ToolResult(second, "probe", {"q": "a"}, "b", tool_call_result_id=rid)]),
    ]


@pytest.mark.parametrize(
    ("route_name", "stored"),
    [
        (
            "anthropic",
            {"content_blocks": [{"type": "text", "text": "hi", "role": "user"}]},
        ),
        (
            "anthropic",
            {"thinking_blocks": [{"type": "text", "text": "not thinking"}]},
        ),
        (
            "openai-responses",
            {"output_items": [{"type": "message", "ID": "m1", "role": "assistant", "content": []}]},
        ),
    ],
    ids=["anthropic role key", "anthropic thinking blocks", "responses ambiguous key"],
)
@pytest.mark.parametrize("where", ["before", "after"])
def test_stored_content_that_cannot_be_read_is_refused_before_any_pairing(
    recorder: Recorder, route_name: str, stored: dict[str, Any], where: str
) -> None:
    """One refusal order over the whole request: stored content that cannot be
    read as checked is refused before a contradiction anywhere is judged."""
    unreadable: list[Message] = [AssistantMessage("x", [], stored), UserMessage("q")]
    steps = _contradiction(route_name)
    middle = [*unreadable, *steps] if where == "before" else [*steps, UserMessage("q"), *unreadable]
    messages: list[Message] = [UserMessage("go"), *middle, UserMessage("again")]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "unreplayable_stored_content"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize("where", ["before", "after"])
def test_a_stored_id_that_cannot_be_used_is_refused_before_any_pairing(
    recorder: Recorder, route_name: str, where: str
) -> None:
    if route_name == "anthropic":
        stored: dict[str, Any] = {
            "content_blocks": [{"type": "tool_result", "tool_use_id": "", "content": "x"}]
        }
    else:
        stored = {"output_items": [{"type": "function_call", "name": "p", "arguments": "{}"}]}
    unreadable: list[Message] = [AssistantMessage("", [], stored), UserMessage("q")]
    steps = _contradiction(route_name)
    middle = [*unreadable, *steps] if where == "before" else [*steps, UserMessage("q"), *unreadable]
    messages: list[Message] = [UserMessage("go"), *middle, UserMessage("again")]
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == "invalid_tool_call_id"


def _responses_steps(first: ToolCall, second: ToolCall, results: list[ToolResult]) -> list[Message]:
    return [
        UserMessage("go"),
        AssistantMessage("", [first]),
        ToolResultMessage([results[0]]),
        AssistantMessage("", [second]),
        ToolResultMessage([results[1]]),
        UserMessage("again"),
    ]


@pytest.mark.parametrize(
    ("first", "second", "results"),
    [
        (
            ToolCall("x", "p", {"q": "a"}),
            ToolCall("y", "p", {"q": "b"}, result_id="x"),
            [ToolResult("x", "p", {}, "1"), ToolResult("y", "p", {"q": "a"}, "2", "x")],
        ),
        (
            ToolCall("y", "p", {"q": "a"}, result_id="x"),
            ToolCall("x", "p", {"q": "b"}),
            [ToolResult("y", "p", {}, "1", "x"), ToolResult("x", "p", {"q": "a"}, "2")],
        ),
        (
            ToolCall("x", "p", {"q": "a"}),
            ToolCall("y", "other", {"q": "b"}, result_id="x"),
            [ToolResult("x", "p", {}, "1"), ToolResult("y", "p", {}, "2", "x")],
        ),
        (
            ToolCall("x", "p", {"q": "a"}),
            ToolCall("y", "p", {"q": "b"}, result_id="x"),
            [ToolResult("x", "p", {}, "1"), ToolResult("", "p", {"q": "a"}, "2", "x")],
        ),
        (
            ToolCall("x", "p", {"q": "a"}),
            ToolCall("y", "p", {"q": "b"}, result_id="x"),
            [ToolResult("x", "p", {}, "1"), ToolResult("x", "p", {"q": "a"}, "2", "x")],
        ),
    ],
    ids=["later names it", "earlier names it", "other name", "result id empty", "result id x"],
)
def test_a_responses_call_with_no_call_id_counts_under_its_own_id(
    recorder: Recorder, first: ToolCall, second: ToolCall, results: list[ToolResult]
) -> None:
    """A Responses call with no call id is sent under its own id as its call id,
    and that call id counts when finding the call ids that repeat."""
    refused = _refused(
        recorder, ROUTE["openai-responses"], _responses_steps(first, second, results)
    )
    assert refused.code == "duplicate_tool_call_id"


def test_a_responses_call_with_no_call_id_is_sent_when_each_result_states_its_own_call(
    recorder: Recorder,
) -> None:
    messages = _responses_steps(
        ToolCall("x", "p", {"q": "a"}),
        ToolCall("y", "p", {"q": "b"}, result_id="x"),
        [ToolResult("x", "p", {}, "1"), ToolResult("y", "p", {"q": "b"}, "2", "x")],
    )
    _send(recorder, ROUTE["openai-responses"], messages)


def test_a_responses_stored_item_with_no_call_id_is_refused_as_an_invalid_id(
    recorder: Recorder,
) -> None:
    item = {"type": "function_call", "id": "x", "name": "p", "arguments": '{"q":"a"}'}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"output_items": [item]}),
        ToolResultMessage([ToolResult("x", "p", {}, "1")]),
        AssistantMessage("", [ToolCall("y", "p", {"q": "b"}, result_id="x")]),
        ToolResultMessage([ToolResult("y", "p", {"q": "a"}, "2", "x")]),
        UserMessage("again"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "invalid_tool_call_id"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_ids_and_call_ids_are_counted_apart(recorder: Recorder, route_name: str) -> None:
    """An id one call of the request has stays uncompared, however many other
    calls carry it as their call id."""
    first_rid = "cx" if route_name == "openai-responses" else None
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("x", "p", {"q": "a"}, result_id=first_rid)]),
        ToolResultMessage([ToolResult("x", "p", {"q": "zz"}, "r", first_rid)]),
        AssistantMessage("", [ToolCall("a1", "p", {}, result_id="x")]),
        ToolResultMessage([ToolResult("a1", "p", {}, "1", "x")]),
        AssistantMessage("", [ToolCall("a2", "p", {}, result_id="x")]),
        ToolResultMessage([ToolResult("a2", "p", {}, "2", "x")]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


@pytest.mark.parametrize(
    ("route_name", "stored", "call"),
    [
        (
            "anthropic",
            {
                "content_blocks": [
                    {"type": "server_tool_use", "id": "c1", "name": "web_search", "input": {}},
                    {"type": "web_search_tool_result", "tool_use_id": "c1", "content": []},
                ]
            },
            ToolCall("c1", "p", {"q": "b"}),
        ),
        (
            "openai-responses",
            {"output_items": [{"type": "reasoning", "id": "fc_2", "summary": []}]},
            ToolCall("fc_2", "p", {"q": "b"}, result_id="call_2"),
        ),
    ],
    ids=["provider tool call", "reasoning item"],
)
def test_stored_content_that_is_no_client_call_does_not_count_as_a_repeat(
    recorder: Recorder, route_name: str, stored: dict[str, Any], call: ToolCall
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("x", [], stored),
        UserMessage("q"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult(call.id, "p", {"q": "zzz"}, "r", call.result_id)]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_stored_entry_holding_its_call_is_not_counted_beside_it(
    recorder: Recorder, route_name: str
) -> None:
    """A stored entry holding a call is that call: the id is still had once."""
    if route_name == "anthropic":
        stored: dict[str, Any] = {
            "content_blocks": [{"type": "tool_use", "id": "c1", "name": "p", "input": {"q": "a"}}]
        }
        call = ToolCall("c1", "p", {"q": "a"})
    else:
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "p"}
        stored = {"output_items": [{**item, "arguments": '{"q":"a"}'}]}
        call = ToolCall("fc_1", "p", {"q": "a"}, result_id="call_1")
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([ToolResult(call.id, "p", {"q": "zzz"}, "r", call.result_id)]),
        UserMessage("again"),
    ]
    _send(recorder, ROUTE[route_name], messages)


R1_SHAPES = [
    ("lookup", {"q": "a"}, "unreplayable_stored_content"),
    ("probe", {"q": "z"}, "duplicate_tool_call_id"),
    ("lookup", {"q": "z"}, "unreplayable_stored_content"),
]


def _stored_under_the_calls_id(
    route_name: str, name: str, args: dict[str, Any], tail: bool
) -> list[Message]:
    """A call probe({"q": "a"}), answered, whose message stores a call under its
    id (on Responses, its call id) with this name and these arguments."""
    if route_name == "anthropic":
        call = ToolCall("toolu_1", "probe", {"q": "a"})
        block = {"type": "tool_use", "id": "toolu_1", "name": name, "input": args}
        stored: dict[str, Any] = {"content_blocks": [block]}
    else:
        call = ToolCall("fc_1", "probe", {"q": "a"}, result_id="call_1")
        item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": name}
        arguments = json.dumps(args, separators=(",", ":"))
        stored = {"output_items": [{**item, "arguments": arguments, "status": "completed"}]}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], stored),
        ToolResultMessage([ToolResult(call.id, "probe", {"q": "a"}, "ok a", call.result_id)]),
    ]
    return [*messages, UserMessage("again")] if tail else messages


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
@pytest.mark.parametrize("tail", [False, True], ids=["last", "followed"])
@pytest.mark.parametrize(
    ("name", "args", "code"),
    R1_SHAPES,
    ids=["other name", "other arguments", "other name and arguments"],
)
def test_a_stored_call_under_a_calls_id_with_another_name_or_arguments_is_refused(
    recorder: Recorder, route_name: str, tail: bool, name: str, args: dict[str, Any], code: str
) -> None:
    """A stored call under a call's id names that call's tool: under another
    tool's name it is refused as stored content, whatever its arguments; under
    the same name with other arguments, which call a result answers is
    ambiguous."""
    messages = _stored_under_the_calls_id(route_name, name, args, tail)
    refused = _refused(recorder, ROUTE[route_name], messages)
    assert refused.code == code


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_a_stored_call_under_a_calls_id_name_and_arguments_holds_it(
    recorder: Recorder, route_name: str
) -> None:
    _send(
        recorder,
        ROUTE[route_name],
        _stored_under_the_calls_id(route_name, "probe", {"q": "a"}, True),
    )


def test_a_stored_block_holds_the_call_with_its_name_among_calls_sharing_its_id(
    recorder: Recorder,
) -> None:
    """Calls sharing an id and arguments, each its own tool: a stored block
    holds the call with its name, so each result goes under its own tool's id."""
    blocks = [
        {"type": "tool_use", "id": "t", "name": "second_tool", "input": {"q": "a"}},
        {"type": "tool_use", "id": "t", "name": "first_tool", "input": {"q": "a"}},
    ]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("t", "first_tool", {"q": "a"}), ToolCall("t", "second_tool", {"q": "a"})],
            {"content_blocks": blocks},
        ),
        ToolResultMessage(
            [ToolResult("t", "first_tool", {}, "one"), ToolResult("t", "second_tool", {}, "two")]
        ),
        UserMessage("again"),
    ]
    body = _send(recorder, ROUTE["anthropic"], messages)
    uses = {
        block["name"]: block["id"]
        for message in body["messages"]
        for block in message["content"]
        if isinstance(message["content"], list) and block.get("type") == "tool_use"
    }
    results = {
        block["content"]: block["tool_use_id"]
        for message in body["messages"]
        for block in message["content"]
        if isinstance(message["content"], list) and block.get("type") == "tool_result"
    }
    assert results["one"] == uses["first_tool"]
    assert results["two"] == uses["second_tool"]


# ---------------------------------------------------------------------------
# one refusal order over the whole request: a later step's refusal is never
# lost to an earlier step's, nor an earlier step's to a later one's
# ---------------------------------------------------------------------------


def _stored_blocks_of(*blocks: Any) -> dict[str, Any]:
    return {"content_blocks": list(blocks)}


def _stored_items_of(*items: dict[str, Any]) -> dict[str, Any]:
    return {"output_items": list(items)}


def _stored_fc(item_id: str, call_id: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": "p",
        "arguments": arguments,
    }


def _stored_use(block_id: str, arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": "p", "input": arguments}


#: (route, messages, the refusal) for steps each refused on its own.
REFUSAL_ACROSS_STEPS = [
    pytest.param(
        "anthropic",
        [
            UserMessage("hi"),
            AssistantMessage(
                "", [ToolCall("c1", "p", "{bad")], _stored_blocks_of(_stored_use("c1", "{bad"))
            ),
            UserMessage("q"),
            AssistantMessage("", [], _stored_blocks_of(_stored_use("x", {"q": 1}))),
            UserMessage("z"),
        ],
        "malformed_tool_call_arguments",
        id="unanswered-unusable-record-then-unanswered-stored-call",
    ),
    pytest.param(
        "anthropic",
        [
            UserMessage("hi"),
            AssistantMessage("", [], _stored_blocks_of(_stored_use("x", {"q": 1}))),
            UserMessage("q"),
            AssistantMessage(
                "", [ToolCall("c1", "p", "{bad")], _stored_blocks_of(_stored_use("c1", "{bad"))
            ),
            UserMessage("z"),
        ],
        "malformed_tool_call_arguments",
        id="unanswered-stored-call-then-unanswered-unusable-record",
    ),
    pytest.param(
        "openai-responses",
        [
            UserMessage("hi"),
            AssistantMessage(
                "",
                [ToolCall("fc_1", "p", "{bad", "k1")],
                _stored_items_of(_stored_fc("fc_1", "k1", "{bad")),
            ),
            UserMessage("q"),
            AssistantMessage("", [], _stored_items_of(_stored_fc("fc_x", "kx", '{"q":1}'))),
            UserMessage("z"),
        ],
        "malformed_tool_call_arguments",
        id="responses-unanswered-unusable-record-then-unanswered-stored-call",
    ),
    pytest.param(
        "anthropic",
        [
            UserMessage("hi"),
            AssistantMessage(
                "",
                [ToolCall("a", "p", {"q": 1})],
                _stored_blocks_of(_stored_use("a", {"q": 1}), _stored_use("x", {"q": 9})),
            ),
            ToolResultMessage([ToolResult("a", "p", {}, "r1")]),
            AssistantMessage("", [ToolCall("c2", "p", {"q": 2}), ToolCall("c2", "p", {"q": 3})]),
            ToolResultMessage([ToolResult("c2", "p", {}, "r2")]),
            UserMessage("z"),
        ],
        "duplicate_tool_call_id",
        id="unanswered-stored-call-then-fewer-results-than-calls",
    ),
    pytest.param(
        "openai-responses",
        [
            UserMessage("hi"),
            AssistantMessage(
                "",
                [ToolCall("fc_a", "p", {"q": 1}, "ka")],
                _stored_items_of(
                    _stored_fc("fc_a", "ka", '{"q":1}'), _stored_fc("fc_x", "kx", '{"q":9}')
                ),
            ),
            ToolResultMessage([ToolResult("fc_a", "p", {}, "r1", "ka")]),
            AssistantMessage(
                "",
                [ToolCall("fc_b", "p", {"q": 2}, "k2"), ToolCall("fc_c", "p", {"q": 3}, "k2")],
            ),
            ToolResultMessage([ToolResult("fc_b", "p", {}, "r2", "k2")]),
            UserMessage("z"),
        ],
        "duplicate_tool_call_id",
        id="responses-unanswered-stored-call-then-fewer-results-than-call-ids",
    ),
    pytest.param(
        "anthropic",
        [
            UserMessage("hi"),
            AssistantMessage("", [], _stored_blocks_of(5)),
            UserMessage("q"),
            AssistantMessage("", [], _stored_blocks_of(_stored_use("", {}))),
            UserMessage("z"),
        ],
        "invalid_tool_call_id",
        id="unreadable-stored-content-then-a-stored-call-with-no-id",
    ),
]


@pytest.mark.parametrize(("route_name", "messages", "code"), REFUSAL_ACROSS_STEPS)
def test_a_stored_call_nothing_holds_or_answers_is_refused_after_every_other_check(
    recorder: Recorder, route_name: str, messages: list[Message], code: str
) -> None:
    """Unusable ids first, then unreadable stored content, then pairing, then the
    check of the built body; a stored call nothing holds or answers is the last."""
    assert _refused(recorder, ROUTE[route_name], messages).code == code


# ---------------------------------------------------------------------------
# a result naming no call, a call nothing answers, and stored content that
# contradicts its call: each refused in its place in the one order
# ---------------------------------------------------------------------------


def _with_options(
    recorder: Recorder, route: Any, messages: list[Message], options: dict[str, Any]
) -> tuple[dict[str, Any] | None, PrismError | None]:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(messages)
    pending.with_provider_options(options)
    try:
        pending.as_text()
    except PrismError as error:
        assert recorder.requests == []
        return None, error
    body = recorder.requests[0].body
    assert body is not None
    return json.loads(body.decode("utf-8")), None


def _answered_turn(route_name: str) -> list[Message]:
    responses = route_name == "openai-responses"
    call = ToolCall("c1", "p", {"q": 1}, result_id="k1" if responses else None)
    return [
        UserMessage("go"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok", tool_call_result_id=call.result_id)]),
    ]


def _ghost(route_name: str) -> ToolResult:
    responses = route_name == "openai-responses"
    return ToolResult("ghost", "p", {}, "late", tool_call_result_id="kg" if responses else None)


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_result_naming_no_call_anywhere_is_refused_last(recorder: Recorder, route: Any) -> None:
    messages = [*_answered_turn(route[0]), ToolResultMessage([_ghost(route[0])]), UserMessage("z")]
    assert _refused(recorder, route, messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_result_before_any_assistant_turn_naming_no_call_is_refused(
    recorder: Recorder, route: Any
) -> None:
    messages: list[Message] = [UserMessage("go"), ToolResultMessage([_ghost(route[0])])]
    assert _refused(recorder, route, messages).code == "unreplayable_stored_content"


def test_a_stored_result_naming_no_call_anywhere_is_refused_last(recorder: Recorder) -> None:
    blocks = [{"type": "tool_result", "tool_use_id": "ghost", "content": "late"}]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"content_blocks": blocks}),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_result_naming_no_call_is_refused_after_a_duplicate_id(
    recorder: Recorder, route: Any
) -> None:
    """Pairing is judged before a result naming no call is refused."""
    responses = route[0] == "openai-responses"
    rid = "k1" if responses else None
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "", [ToolCall("c1", "p", {"q": 1}, rid), ToolCall("c1", "p", {"q": 2}, rid)]
        ),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok", tool_call_result_id=rid)]),
        ToolResultMessage([_ghost(route[0])]),
        UserMessage("z"),
    ]
    assert _refused(recorder, route, messages).code == "duplicate_tool_call_id"


CONTINUES = {"previous_response_id": "resp_0"}


def test_results_continuing_a_stored_response_are_sent(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        ToolResultMessage(
            [
                ToolResult("fc_a", "p", {}, "a", tool_call_result_id="ka"),
                ToolResult("fc_b", "p", {}, "b", tool_call_result_id="kb"),
            ]
        ),
        UserMessage("z"),
    ]
    body, refused = _with_options(recorder, ROUTE["openai-responses"], messages, CONTINUES)
    assert refused is None and body is not None
    assert [i["call_id"] for i in body["input"] if i.get("type") == "function_call_output"] == [
        "ka",
        "kb",
    ]


#: Results before any assistant turn of a request continuing a stored
#: response, and the refusal: (label, results, later messages, code).
NOT_CONTINUING: list[Any] = [
    pytest.param(
        [
            ToolResult("fc_a", "p", {}, "a", tool_call_result_id="ka"),
            ToolResult("fc_b", "p", {}, "b", tool_call_result_id="ka"),
        ],
        [],
        "unreplayable_stored_content",
        id="two-results-one-call-id",
    ),
    pytest.param(
        [ToolResult("fc_a", "p", {}, "a", tool_call_result_id="k1")],
        _answered_turn("openai-responses")[1:],
        "unreplayable_stored_content",
        id="sharing-a-call-id-with-a-call-of-the-body",
    ),
]


@pytest.mark.parametrize(("results", "later", "code"), NOT_CONTINUING)
def test_results_before_any_assistant_turn_that_cannot_continue_a_response_are_refused(
    recorder: Recorder, results: list[ToolResult], later: list[Message], code: str
) -> None:
    messages: list[Message] = [UserMessage("go"), ToolResultMessage(results), *later]
    body, refused = _with_options(recorder, ROUTE["openai-responses"], messages, CONTINUES)
    assert body is None and refused is not None
    assert refused.code == code


def test_a_result_after_an_assistant_turn_continuing_a_response_naming_no_call_is_refused(
    recorder: Recorder,
) -> None:
    messages = [
        *_answered_turn("openai-responses"),
        ToolResultMessage([_ghost("openai-responses")]),
    ]
    _body, refused = _with_options(recorder, ROUTE["openai-responses"], messages, CONTINUES)
    assert refused is not None and refused.code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_call_nothing_answers_in_an_earlier_step_is_refused_last(
    recorder: Recorder, route: Any
) -> None:
    responses = route[0] == "openai-responses"
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c0", "p", {"q": 0}, "k0" if responses else None)]),
        *_answered_turn(route[0])[1:],
        UserMessage("z"),
    ]
    assert _refused(recorder, route, messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_call_nothing_answers_is_refused_after_a_call_with_unusable_arguments(
    recorder: Recorder, route: Any
) -> None:
    """An unanswered call whose arguments cannot be read is refused as malformed first."""
    responses = route[0] == "openai-responses"
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [
                ToolCall("c0", "p", {"q": 0}, "k0" if responses else None),
                ToolCall("c2", "p", "{bad", "k2" if responses else None),
            ],
        ),
        UserMessage("z"),
    ]
    assert _refused(recorder, route, messages).code == "malformed_tool_call_arguments"


@pytest.mark.parametrize("output", ["running", {"status": "running"}, ""], ids=repr)
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_result_of_any_content_answers_its_call(
    recorder: Recorder, route: Any, output: Any
) -> None:
    responses = route[0] == "openai-responses"
    call = ToolCall("c1", "p", {"q": 1}, result_id="k1" if responses else None)
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call]),
        ToolResultMessage([ToolResult("c1", "p", {}, output, tool_call_result_id=call.result_id)]),
        UserMessage("z"),
    ]
    _send(recorder, route, messages)


@pytest.mark.parametrize("kind", ["server_tool_use", "mcp_tool_use"])
def test_a_providers_own_pending_call_is_sent(recorder: Recorder, kind: str) -> None:
    blocks = [{"type": kind, "id": "srv_1", "name": "web_search", "input": {"q": "x"}}]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"content_blocks": blocks}),
        UserMessage("z"),
    ]
    body = _send(recorder, ROUTE["anthropic"], messages)
    assert body["messages"][1]["content"][0]["type"] == kind


def test_an_empty_stored_call_id_beside_a_non_object_is_refused_as_an_invalid_id(
    recorder: Recorder,
) -> None:
    """Every object entry's id is checked first, whatever else the list holds."""
    blocks = [5, {"type": "tool_use", "id": "", "name": "f", "input": {}}]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"content_blocks": blocks}),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "invalid_tool_call_id"


@pytest.mark.parametrize("route_name", ["anthropic", "openai-responses"])
def test_an_answered_call_with_unusable_arguments_beside_a_non_object_is_never_sent(
    recorder: Recorder, route_name: str
) -> None:
    """A stored list holding a non-object claims nothing it can be read to claim:
    the call is not sent with no arguments."""
    responses = route_name == "openai-responses"
    call = ToolCall("c1", "p", "]", result_id="k1" if responses else None)
    key = "output_items" if responses else "content_blocks"
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [call], {key: [5]}),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok", tool_call_result_id=call.result_id)]),
        UserMessage("z"),
    ]
    expected = "malformed_tool_call_arguments" if responses else "unreplayable_stored_content"
    assert _refused(recorder, ROUTE[route_name], messages).code == expected


def _contradicting_item(arguments: Any) -> list[Message]:
    """A call fc_1 / k1 and a stored item under fc_1 with the call id k9."""
    item = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "k9",
        "name": "p",
        "arguments": '{"q":1}',
    }
    return [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_1", "p", arguments, "k1")], {"output_items": [item]}),
        ToolResultMessage([ToolResult("fc_1", "p", {}, "ok", tool_call_result_id="k1")]),
    ]


@pytest.mark.parametrize("arguments", [{"q": 1}, "]"], ids=["readable", "unusable"])
def test_a_stored_item_under_a_calls_item_id_with_another_call_id_is_refused_before_pairing(
    recorder: Recorder, arguments: Any
) -> None:
    """Refused as stored content before a later step's malformed arguments."""
    unreadable = {
        "type": "function_call",
        "id": "fc_x",
        "call_id": "kx",
        "name": "p",
        "arguments": "{bad",
    }
    messages: list[Message] = [
        *_contradicting_item(arguments),
        AssistantMessage("", [], {"output_items": [unreadable]}),
        UserMessage("z"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "unreplayable_stored_content"


# ---------------------------------------------------------------------------
# numbers in arguments as compared: a whole float within 2^53 is its integer
# ---------------------------------------------------------------------------

_TWO_53 = 2**53

#: (the call's arguments as JSON text, a stored block's input as JSON text, tied)
NUMBERS_COMPARED = [
    pytest.param('{"a":1}', '{"a":1.0}', True, id="1-is-1.0"),
    pytest.param('{"a":0}', '{"a":-0.0}', True, id="0-is-minus-0.0"),
    pytest.param('{"a":100}', '{"a":1e2}', True, id="100-is-1e2"),
    pytest.param(f'{{"a":{_TWO_53}}}', f'{{"a":{_TWO_53}.0}}', True, id="2^53-is-2^53.0"),
    pytest.param(f'{{"a":-{_TWO_53}}}', f'{{"a":-{_TWO_53}.0}}', True, id="minus-2^53"),
    pytest.param('{"a":[1,{"b":2}]}', '{"a":[1.0,{"b":2.0}]}', True, id="nested"),
    pytest.param(f'{{"a":{_TWO_53 + 1}}}', f'{{"a":{_TWO_53}}}', False, id="2^53+1-is-not-2^53"),
    pytest.param(
        f'{{"a":{_TWO_53 + 2}}}',
        f'{{"a":{_TWO_53 + 2}.0}}',
        False,
        id="int-beyond-2^53-is-no-float",
    ),
    pytest.param('{"a":true}', '{"a":1}', False, id="true-is-not-1"),
    pytest.param('{"a":1}', '{"a":1.5}', False, id="1-is-not-1.5"),
]


@pytest.mark.parametrize(("call_args", "stored_args", "tied"), NUMBERS_COMPARED)
def test_a_whole_float_within_2_53_is_compared_as_its_integer(
    recorder: Recorder, call_args: str, stored_args: str, tied: bool
) -> None:
    """A stored block holds its call when the arguments are the same numbers;
    under the call's id with other arguments it is refused as a duplicate."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("c1", "p", call_args)],
            {
                "content_blocks": [
                    {"type": "tool_use", "id": "c1", "name": "p", "input": json.loads(stored_args)}
                ]
            },
        ),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok")]),
        UserMessage("z"),
    ]
    if tied:
        sent = _send(recorder, ROUTE["anthropic"], messages)
        uses = [b for b in sent["messages"][1]["content"] if b["type"] == "tool_use"]
        assert [u["id"] for u in uses] == ["c1"]
    else:
        assert _refused(recorder, ROUTE["anthropic"], messages).code == "duplicate_tool_call_id"


@pytest.mark.parametrize("text", ['{"a":NaN}', '{"a":Infinity}', '{"a":1e400}'])
def test_a_number_that_is_not_finite_is_never_compared(recorder: Recorder, text: str) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "",
            [ToolCall("c1", "p", text)],
            {"content_blocks": [{"type": "tool_use", "id": "c1", "name": "p", "input": {"a": 1}}]},
        ),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok")]),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "malformed_tool_call_arguments"


# ---------------------------------------------------------------------------
# every stored call names its tool with text
# ---------------------------------------------------------------------------

_NO_NAME: list[Any] = [
    pytest.param({}, id="no-name"),
    pytest.param({"name": None}, id="null-name"),
    pytest.param({"name": 5}, id="number-name"),
]

_PROVIDER_CALLS = [
    ("server_tool_use", "web_search_tool_result"),
    ("mcp_tool_use", "mcp_tool_result"),
]


@pytest.mark.parametrize("name", _NO_NAME)
@pytest.mark.parametrize(("kind", "result_kind"), _PROVIDER_CALLS)
def test_a_stored_provider_call_without_a_text_name_is_refused(
    recorder: Recorder, kind: str, result_kind: str, name: dict[str, Any]
) -> None:
    blocks = [
        {"type": kind, "id": "s1", "input": {}, **name},
        {"type": result_kind, "tool_use_id": "s1", "content": []},
    ]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [], {"content_blocks": blocks}),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize(("kind", "result_kind"), _PROVIDER_CALLS)
def test_a_stored_provider_call_names_its_own_tool(
    recorder: Recorder, kind: str, result_kind: str
) -> None:
    """A provider's own call names a tool of the provider, not one of the request's."""
    blocks = [
        {"type": kind, "id": "s1", "name": "web_search", "input": {}},
        {"type": result_kind, "tool_use_id": "s1", "content": []},
        {"type": "tool_use", "id": "c1", "name": "p", "input": {"q": 1}},
    ]
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "p", {"q": 1})], {"content_blocks": blocks}),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok")]),
        UserMessage("z"),
    ]
    sent = _send(recorder, ROUTE["anthropic"], messages)
    assert [b.get("name") for b in sent["messages"][1]["content"] if "name" in b] == [
        "web_search",
        "p",
    ]


@pytest.mark.parametrize("name", _NO_NAME)
def test_a_stored_call_without_a_text_name_is_refused_before_pairing(
    recorder: Recorder, name: dict[str, Any]
) -> None:
    """Refused with the stored content that cannot be read: before a later call
    with unusable arguments nothing answers."""
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "", [], {"content_blocks": [{"type": "tool_use", "id": "x", "input": {}, **name}]}
        ),
        UserMessage("q"),
        AssistantMessage("", [ToolCall("c2", "p", "{bad")]),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize("name", _NO_NAME)
def test_a_stored_function_call_without_a_text_name_is_refused_before_its_calls_arguments(
    recorder: Recorder, name: dict[str, Any]
) -> None:
    item = {"type": "function_call", "id": "fc_1", "call_id": "k1", "arguments": "]", **name}
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_1", "p", "]", "k1")], {"output_items": [item]}),
        ToolResultMessage([ToolResult("fc_1", "p", {}, "ok", tool_call_result_id="k1")]),
        UserMessage("z"),
    ]
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "unreplayable_stored_content"


def test_a_stored_call_without_a_name_is_refused_after_an_empty_id(recorder: Recorder) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage(
            "", [], {"content_blocks": [{"type": "tool_use", "id": "x", "input": {}}]}
        ),
        UserMessage("q"),
        AssistantMessage("", [ToolCall("", "p", {"q": 1})]),
        UserMessage("z"),
    ]
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "invalid_tool_call_id"


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_result_naming_a_call_only_in_a_later_step_is_refused(
    recorder: Recorder, route: Any
) -> None:
    responses = route[0] == "openai-responses"
    later = ToolCall("c2", "p", {"q": 2}, "k2" if responses else None)
    messages: list[Message] = [
        *_answered_turn(route[0]),
        ToolResultMessage(
            [ToolResult("c2", "p", {}, "early", tool_call_result_id=later.result_id)]
        ),
        AssistantMessage("", [later]),
        UserMessage("z"),
    ]
    assert _refused(recorder, route, messages).code == "unreplayable_stored_content"


@pytest.mark.parametrize(
    "previous", ["", 5, None, ["resp_0"]], ids=["empty", "number", "null", "list"]
)
def test_results_before_any_assistant_turn_need_a_previous_response_id_of_text(
    recorder: Recorder, previous: Any
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        ToolResultMessage([ToolResult("fc_a", "p", {}, "a", tool_call_result_id="ka")]),
        UserMessage("z"),
    ]
    options = {"previous_response_id": previous}
    _body, refused = _with_options(recorder, ROUTE["openai-responses"], messages, options)
    assert refused is not None and refused.code == "unreplayable_stored_content"


def _unclaimed_beside_a_late_result(extra: dict[str, Any]) -> list[Message]:
    """A stored call block no call claims, in a turn whose call is answered twice."""
    blocks = [
        {"type": "tool_use", "id": "c1", "name": "p", "input": {"q": 1}},
        {"type": "tool_use", "id": "x", "input": {}, **extra},
    ]
    return [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "p", {"q": 1})], {"content_blocks": blocks}),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok")]),
        UserMessage("q"),
        ToolResultMessage([ToolResult("c1", "p", {}, "again")]),
        UserMessage("z"),
    ]


@pytest.mark.parametrize("name", _NO_NAME)
def test_an_unclaimed_stored_call_without_a_text_name_is_refused_before_a_late_result(
    recorder: Recorder, name: dict[str, Any]
) -> None:
    messages = _unclaimed_beside_a_late_result(name)
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "unreplayable_stored_content"


def test_an_unclaimed_stored_call_with_its_name_leaves_a_late_result_to_pairing(
    recorder: Recorder,
) -> None:
    messages = _unclaimed_beside_a_late_result({"name": "p"})
    assert _refused(recorder, ROUTE["anthropic"], messages).code == "duplicate_tool_call_id"


def _overflowing_item(call_args: str, stored_args: str) -> list[Message]:
    item = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "k1",
        "name": "p",
        "arguments": stored_args,
    }
    return [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("fc_1", "p", call_args, "k1")], {"output_items": [item]}),
        ToolResultMessage([ToolResult("fc_1", "p", {}, "ok", tool_call_result_id="k1")]),
        UserMessage("z"),
    ]


def test_arguments_beyond_a_finite_number_never_tie_a_stored_item_to_its_call(
    recorder: Recorder,
) -> None:
    messages = _overflowing_item('{"a":1e400}', '{"a":1e401}')
    refused = _refused(recorder, ROUTE["openai-responses"], messages)
    assert refused.code == "malformed_tool_call_arguments"


def test_a_stored_item_with_its_calls_own_unusable_text_is_sent_without_arguments(
    recorder: Recorder,
) -> None:
    """The provider's own record of an answered call whose arguments are unusable."""
    sent = _send(
        recorder, ROUTE["openai-responses"], _overflowing_item('{"a":1e400}', '{"a":1e400}')
    )
    calls = [i for i in sent["input"] if i.get("type") == "function_call"]
    assert [(c["call_id"], c["arguments"]) for c in calls] == [("k1", "{}")]


_NOT_FINITE: list[Any] = [
    pytest.param('{"a":1e400}', id="overflow-text"),
    pytest.param('{"a":-1e400}', id="negative-overflow-text"),
    pytest.param({"a": float("inf")}, id="infinite-mapping"),
    pytest.param({"a": [float("nan")]}, id="nan-mapping"),
]


@pytest.mark.parametrize("arguments", _NOT_FINITE)
def test_a_call_with_a_number_beyond_finite_is_unusable(arguments: Any) -> None:
    assert ToolCall("c1", "p", arguments).has_malformed_arguments()


@pytest.mark.parametrize("arguments", _NOT_FINITE)
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_an_unanswered_call_with_a_number_beyond_finite_is_refused_as_malformed(
    recorder: Recorder, route: Any, arguments: Any
) -> None:
    responses = route[0] == "openai-responses"
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "p", arguments, "k1" if responses else None)]),
        UserMessage("z"),
    ]
    assert _refused(recorder, route, messages).code == "malformed_tool_call_arguments"


@pytest.mark.parametrize("arguments", _NOT_FINITE)
def test_an_answered_call_with_a_number_beyond_finite_is_sent_without_its_arguments(
    recorder: Recorder, arguments: Any
) -> None:
    messages: list[Message] = [
        UserMessage("go"),
        AssistantMessage("", [ToolCall("c1", "p", arguments)]),
        ToolResultMessage([ToolResult("c1", "p", {}, "ok")]),
        UserMessage("z"),
    ]
    sent = _send(recorder, ROUTE["anthropic"], messages)
    uses = [b for b in sent["messages"][1]["content"] if b["type"] == "tool_use"]
    assert [(u["id"], u["input"]) for u in uses] == [("c1", {})]
