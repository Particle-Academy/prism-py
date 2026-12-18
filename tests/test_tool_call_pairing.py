"""Which call a tool result answers, and the ids each is sent under.

Each case in tests/fixtures/tool-call-pairing-cases.json is sent through the
public send, and the body SENT is compared with what the case expects: the
whole message list, a refusal with nothing sent, or results paired with their
calls in order.
"""

from __future__ import annotations

import json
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
from prism.value_objects import Message

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "tool-call-pairing-cases.json").read_text(
        encoding="utf-8"
    )
)["cases"]

REPLIES: dict[str, dict[str, Any]] = {
    "openai": {
        "id": "r1",
        "model": "m",
        "status": "completed",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "anthropic": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "chat": {
        "id": "c1",
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    },
}

#: case provider -> (provider, model, config, reply)
ROUTES: dict[str, tuple[str, str, dict[str, Any], dict[str, Any]]] = {
    "anthropic": ("anthropic", "m", {}, REPLIES["anthropic"]),
    "openai": ("openai", "m", {}, REPLIES["openai"]),
    "openai-chat": ("openai", "m", {"api_format": "chat_completions"}, REPLIES["chat"]),
    "mistral": ("mistral", "m", {}, REPLIES["chat"]),
}


class Recorder:
    def __init__(self) -> None:
        self.requests: list[HttpRequest] = []
        self.reply: dict[str, Any] = {}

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


def _messages(raw: list[dict[str, Any]]) -> list[Message]:
    built: list[Message] = []
    for message in raw:
        if message["role"] == "user":
            built.append(UserMessage(message["text"]))
        elif message["role"] == "assistant":
            calls = [
                ToolCall(
                    call["id"],
                    call["name"],
                    dict(call["args"]),
                    result_id=call.get("result_id"),
                    reasoning_id=call.get("reasoning_id"),
                    reasoning_summary=[] if call.get("reasoning_id") else None,
                )
                for call in message.get("tool_calls", [])
            ]
            built.append(
                AssistantMessage(
                    message.get("content", ""),
                    tool_calls=calls,
                    additional_content=json.loads(json.dumps(message.get("additional", {}))),
                )
            )
        else:
            built.append(
                ToolResultMessage(
                    [
                        ToolResult(
                            result["id"],
                            result.get("name", "probe"),
                            dict(result.get("args", {})),
                            result["result"],
                            tool_call_result_id=result.get("result_id"),
                        )
                        for result in message["results"]
                    ]
                )
            )
    return built


def _send(recorder: Recorder, case: dict[str, Any]) -> list[dict[str, Any]]:
    provider, model, config, reply = ROUTES[case["provider"]]
    recorder.reply = reply
    recorder.requests.clear()
    Prism.text().using(provider, model, dict(config)).with_messages(
        _messages(case["messages"])
    ).as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    decoded: dict[str, Any] = json.loads(body.decode("utf-8"))
    sent: list[dict[str, Any]] = (
        decoded["input"] if provider == "openai" and not config else (decoded["messages"])
    )
    return sent


def _call_and_result_ids(sent: list[dict[str, Any]]) -> tuple[list[Any], list[Any], list[Any]]:
    """Every call id, item id and result id the body carries, in order."""
    calls: list[Any] = []
    items: list[Any] = []
    results: list[Any] = []
    for entry in sent:
        if entry.get("type") == "function_call":
            calls.append(entry.get("call_id"))
            if entry.get("id") not in (None, "", entry.get("call_id")):
                items.append(entry["id"])
        elif entry.get("type") == "function_call_output":
            results.append(entry.get("call_id"))
        elif entry.get("role") == "tool":
            results.append(entry.get("tool_call_id"))
        for call in entry.get("tool_calls") or []:
            calls.append(call.get("id"))
        content = entry.get("content")
        for block in content if isinstance(content, list) else []:
            kind = str(block.get("type", ""))
            if kind == "tool_use" or kind.endswith("_tool_use"):
                calls.append(block.get("id"))
            elif kind == "tool_result" or kind.endswith("_tool_result"):
                results.append(block.get("tool_use_id"))
    return calls, items, results


def _outputs(sent: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
    """(result id, result content) for every result the body carries, in order."""
    pairs: list[tuple[Any, Any]] = []
    for entry in sent:
        if entry.get("type") == "function_call_output":
            pairs.append((entry["call_id"], entry["output"]))
        elif entry.get("role") == "tool":
            pairs.append((entry["tool_call_id"], entry["content"]))
        content = entry.get("content")
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_result":
                pairs.append((block["tool_use_id"], block["content"]))
    return pairs


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_each_case_is_sent_as_expected(recorder: Recorder, case: dict[str, Any]) -> None:
    expected = case["expected"]

    if "refused" in expected:
        provider, model, config, reply = ROUTES[case["provider"]]
        recorder.reply = reply
        recorder.requests.clear()
        with pytest.raises(PrismError) as raised:
            Prism.text().using(provider, model, dict(config)).with_messages(
                _messages(case["messages"])
            ).as_text()
        assert raised.value.code == expected["refused"]
        assert recorder.requests == []
        return

    sent = _send(recorder, case)
    calls, items, results = _call_and_result_ids(sent)
    # No request carries one id twice: not among its calls (item ids included),
    # and not among its results.
    assert len(calls + items) == len(set(calls + items))
    assert len(results) == len(set(results))

    if "sent" in expected:
        assert sent == expected["sent"]
    else:
        # Each result goes under the id of the call it answers, in call order.
        assert [output for _wire, output in _outputs(sent)] == expected["pairs"]
        assert [wire for wire, _output in _outputs(sent)] == calls


def test_a_contradicting_result_is_refused_with_the_duplicate_message(recorder: Recorder) -> None:
    case = next(c for c in CASES if c["name"] == "results_out_of_call_order_anthropic")
    provider, model, config, reply = ROUTES[case["provider"]]
    recorder.reply = reply
    with pytest.raises(PrismError) as raised:
        Prism.text().using(provider, model, dict(config)).with_messages(
            _messages(case["messages"])
        ).as_text()
    assert str(raised.value) == (
        "Two tool calls or two tool results in this request would be sent with the same id,"
        " so they could not be told apart."
    )


def test_an_unresolved_result_is_refused_naming_no_id(recorder: Recorder) -> None:
    case = next(c for c in CASES if c["name"] == "responses_result_names_call_but_other_result_id")
    provider, model, config, reply = ROUTES[case["provider"]]
    recorder.reply = reply
    with pytest.raises(PrismError) as raised:
        Prism.text().using(provider, model, dict(config)).with_messages(
            _messages(case["messages"])
        ).as_text()
    message = str(raised.value)
    assert message == (
        "A tool result in this request does not name exactly one of its tool calls,"
        " so it could not be sent under that call."
    )
    for named in ("fc_1", "call_1", "call_other"):
        assert named not in message
