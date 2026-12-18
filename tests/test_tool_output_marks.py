"""Tool output carries no cache marks on ANY provider.

A gateway that speaks OpenAI's wire format (OpenRouter, Requesty) honours a
``cache_control`` on a content part for an Anthropic model, and a Chat
Completions or Mistral tool message carries the tool's result as returned. So
a tool returning content parts that hold marks would place breakpoints the
caller never asked for. Every assertion reads the request SENT.
"""

from __future__ import annotations

import collections.abc
import contextlib
import copy
import json
import re
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import prism.registry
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
    configure_providers,
)
from prism.http import HttpStreamResponse, UrllibStreamTransport, UrllibTransport
from prism.value_objects import Message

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

#: (name, provider key, model, per-call config, reply)
ROUTES: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = [
    ("openrouter", "openrouter-test", "anthropic/claude-sonnet-5-5", {}, CHAT_OK),
    ("requesty", "requesty-test", "anthropic/claude-sonnet-5-5", {}, CHAT_OK),
    ("responses-gateway", "responses-gateway-test", "anthropic/claude-sonnet-5-5", {}, OPENAI_OK),
    ("openai-chat", "openai", "gpt-test", {"api_format": "chat_completions"}, CHAT_OK),
    ("openai-responses", "openai", "gpt-test", {}, OPENAI_OK),
    ("mistral", "mistral", "mistral-large-latest", {}, CHAT_OK),
    ("anthropic", "anthropic", "claude-sonnet-5-5", {}, ANTHROPIC_OK),
]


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

    def stream(self: UrllibStreamTransport, request: HttpRequest) -> HttpStreamResponse:
        recording.requests.append(request)
        return HttpStreamResponse(status=200, headers={}, chunks=iter([]))

    monkeypatch.setattr(UrllibTransport, "send", send)
    monkeypatch.setattr(UrllibStreamTransport, "stream", stream)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(name, "k")
    saved = dict(prism.registry._FACTORIES)
    configure_providers(
        {
            "openrouter-test": {
                "driver": "openai-compatible",
                "url": "https://openrouter.example.test/api/v1",
                "api_key": "k",
            },
            "requesty-test": {
                "driver": "openai-compatible",
                "url": "https://requesty.example.test/v1",
                "api_key": "k",
            },
            "responses-gateway-test": {
                "driver": "openai-compatible",
                "url": "https://gateway.example.test/v1",
                "api_key": "k",
                "api_format": "responses",
            },
        },
        replace=True,
    )
    yield recording
    prism.registry._FACTORIES.clear()
    prism.registry._FACTORIES.update(saved)


def _marked_parts() -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": f"part {index}", "cache_control": {"type": "ephemeral"}}
        for index in range(5)
    ]


def _answered(result: Any) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage([ToolResult("call_1", "lookup", {}, result)]),
    ]


def _send(
    recorder: Recorder,
    route: tuple[str, str, str, dict[str, Any], dict[str, Any]],
    messages: list[Message],
) -> str:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    Prism.text().using(provider, model, dict(config)).with_messages(messages).as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    return body.decode("utf-8")


def _marks(body: str) -> int:
    """Marks in the body as JSON keys (an escaped one inside a string is text)."""
    count = 0
    stack: list[Any] = [json.loads(body)]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            count += "cache_control" in current
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return count


def _stripped_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "tool_output cache breakpoint(s)" in record.getMessage()
    ]


def _line(count: int, kind: str, tool_id: str) -> str:
    """PHP's line, for an id and type that need no escaping."""
    return (
        f'Prism: dropped {count} tool_output cache breakpoint(s) from "{kind}" "{tool_id}" '
        "(tool output is data and never places a breakpoint)."
    )


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_five_marks_nested_in_a_tool_result_never_reach_the_wire(
    recorder: Recorder,
    route: tuple[str, str, str, dict[str, Any], dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = _marked_parts()
    before = copy.deepcopy(result)

    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _answered(result))

    assert _marks(body) == 0
    assert "cache_control" not in body
    # The tool's text still goes: only the marks come out.
    assert "part 4" in body
    assert _stripped_lines(caplog) == [_line(5, "tool_result", "call_1")]
    assert result == before


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_marks_are_stripped_however_deep_in_an_object_result(
    recorder: Recorder, route: tuple[str, str, str, dict[str, Any], dict[str, Any]]
) -> None:
    result = {
        "rows": [{"nested": {"list": _marked_parts()}}],
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }

    body = _send(recorder, route, _answered(result))

    assert "cache_control" not in body


def test_a_mark_the_caller_put_on_its_own_user_message_stays(recorder: Recorder) -> None:
    route = next(each for each in ROUTES if each[1] == "mistral")
    messages = _answered(_marked_parts())
    messages[0] = UserMessage("q", additional_attributes={"cache_control": {"type": "ephemeral"}})

    body = _send(recorder, route, messages)

    assert json.loads(body)["messages"][0]["cache_control"] == {"type": "ephemeral"}
    assert _marks(body) == 1


def test_a_mark_the_caller_placed_on_a_tool_result_through_the_cache_api_stays(
    recorder: Recorder,
) -> None:
    route = next(each for each in ROUTES if each[1] == "anthropic")
    messages = _answered(_marked_parts())
    messages[2] = messages[2].with_provider_options({"cacheType": "ephemeral"})

    body = _send(recorder, route, messages)

    assert json.loads(body)["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert _marks(body) == 1


def test_the_callers_own_fifth_mark_is_still_refused(recorder: Recorder) -> None:
    def marked(text: str) -> UserMessage:
        return UserMessage(text).with_provider_options({"cacheType": "ephemeral"})

    messages: list[Message] = [
        marked("a"),
        AssistantMessage("b"),
        marked("c"),
        AssistantMessage("d"),
        marked("e"),
        AssistantMessage("f"),
        marked("g"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
        ToolResultMessage(
            [ToolResult("call_1", "lookup", {}, _marked_parts())]
        ).with_provider_options({"cacheType": "ephemeral"}),
    ]
    recorder.reply = ANTHROPIC_OK
    with pytest.raises(PrismError) as raised:
        Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(messages).as_text()

    assert raised.value.code == "cache_breakpoint_conflict"
    assert recorder.requests == []


def test_every_registered_provider_sends_no_mark_from_tool_output(recorder: Recorder) -> None:
    keys = sorted({"anthropic", "mistral", "openai", *prism.registry._FACTORIES})
    assert {"openrouter-test", "requesty-test", "responses-gateway-test"} <= set(keys)
    for key in keys:
        route = next((each for each in ROUTES if each[1] == key), (key, key, "m", {}, CHAT_OK))
        result = {"parts": _marked_parts(), "cache_control": {"type": "ephemeral"}}
        body = _send(recorder, route, _answered(result))
        assert "cache_control" not in body, key


def _marked_result() -> ToolResultMessage:
    return ToolResultMessage([ToolResult("call_1", "lookup", {}, _marked_parts())])


def _start() -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_1", "lookup", "{}")]),
    ]


def test_appending_to_the_callers_list_after_the_request_was_built_sends_no_mark(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    messages = _start()
    request = Request(model="mistral-large-latest", messages=messages)
    messages.append(_marked_result())

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.messages) == 2


def test_the_messages_a_request_holds_cannot_be_appended_to() -> None:
    from prism.text.request import Request

    request = Request(model="m", messages=_start())

    with pytest.raises(AttributeError):
        request.messages.append(_marked_result())  # type: ignore[attr-defined]
    assert len(request.messages) == 2


def test_a_tool_result_added_with_add_message_is_stripped(recorder: Recorder) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    request = Request(model="mistral-large-latest", messages=_start())
    request.add_message(_marked_result())

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.dropped_cache_marks()) == 5
    with pytest.raises(AttributeError):
        request.messages.append(_marked_result())  # type: ignore[attr-defined]


# The tuple is a copy, but the tool output inside it is the caller's object:
# a mark written INTO that output after the build is the same bypass, one
# level down. The strip has to see the output as it is when it is sent.
def _clean_result(output: dict[str, Any]) -> list[Message]:
    return [*_start(), ToolResultMessage([ToolResult("call_1", "lookup", {}, output)])]


def test_a_mark_written_into_tool_output_after_the_build_is_not_sent(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    output: dict[str, Any] = {"text": "clean"}
    request = Request(model="mistral-large-latest", messages=_clean_result(output))
    assert request.messages
    output["cache_control"] = {"type": "ephemeral"}

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")
    assert len(request.dropped_cache_marks()) == 1


def test_a_mark_written_into_output_the_request_handed_out_is_not_sent(
    recorder: Recorder,
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    request = Request(model="mistral-large-latest", messages=_clean_result({"text": "clean"}))
    held = request.messages[2]
    assert isinstance(held, ToolResultMessage)
    result = held.tool_results[0].result
    assert isinstance(result, dict)
    result["cache_control"] = {"type": "ephemeral"}

    recorder.reply = CHAT_OK
    resolve_provider("mistral").text(request)

    body = recorder.requests[0].body
    assert body is not None and "cache_control" not in body.decode("utf-8")


# ---------------------------------------------------------------------------
# The tool_output line is PHP's (particle-academy/prism #213), byte for byte:
# one per tool result, naming its block type and tool call id JSON-escaped, so
# an id a model or tool chose cannot break or forge a log line. The vectors
# were written by PHP's own report() and are stored as hex.
#
# An invalid UTF-8 byte, which PHP holds as is and logs as U+FFFD
# (JSON_INVALID_UTF8_SUBSTITUTE), is held here as a lone surrogate: low
# (U+DC80 + byte, surrogateescape's form; the vectors spell the 0xFF of PHP's
# "odd id" as U+DCFF) or high (U+D800). Each is written as U+FFFD, the line
# byte-identical to PHP's. U+2028 and U+2029 are escaped, as PHP escapes them;
# see "odd id" and "paragraph separator".
# ---------------------------------------------------------------------------

_VECTORS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "fixtures" / "tool-output-report-lines.json").read_text("utf-8")
)["vectors"]


def _line_of(hexed: str) -> str:
    return bytes.fromhex(hexed).decode("utf-8")


def _marks_at_depths(count: int) -> list[Any]:
    return [
        {"type": "text", "text": f"needle {index}", "cache_control": {"type": "ephemeral"}}
        if index % 2 == 0
        else {"meta": {"deeper": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}}}
        for index in range(count)
    ]


_LONE_SURROGATE_IN = re.compile("[\ud800-\udfff]")

#: prism-ts's refusal, byte for byte (PrismError.invalidToolCallId()).
_INVALID_ID = (
    "A tool call or tool result in this request has an id that is not a string,"
    " or is empty where an id is required, so it could not be paired."
)


def _plain_type(kind: str) -> bool:
    return re.fullmatch("[a-z_]+", kind) is not None


def test_the_vectors_are_phps() -> None:
    assert len(_VECTORS) >= 15
    assert [vector["name"] for vector in _VECTORS[:4]] == [
        "plain tool result",
        "replayed server tool result",
        "odd id",
        "no mark removed",
    ]


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_the_line_is_phps(
    recorder: Recorder, vector: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    from prism.cache_marks import tool_output_line

    count, kind, tool_id = vector["count"], vector["type"], vector["id"]
    output = _marks_at_depths(count) if count else [{"type": "text", "text": "clean"}]
    refused: Exception | None = None
    recorder.requests.clear()
    with caplog.at_level("WARNING", logger="prism"):
        try:
            if kind == "tool_result":
                recorder.reply = CHAT_OK
                Prism.text().using("mistral", "mistral-large-latest").with_messages(
                    [
                        UserMessage("q"),
                        AssistantMessage("", tool_calls=[ToolCall(tool_id, "lookup", "{}")]),
                        ToolResultMessage([ToolResult(tool_id, "lookup", {}, output)]),
                    ]
                ).as_text()
            else:
                recorder.reply = ANTHROPIC_OK
                stored = [
                    {"type": "server_tool_use", "id": tool_id, "name": "web_search", "input": {}},
                    {"type": kind, "tool_use_id": tool_id, "content": output},
                ]
                Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
                    [
                        UserMessage("q"),
                        AssistantMessage("found", additional_content={"content_blocks": stored}),
                        UserMessage("n"),
                    ]
                ).as_text()
        except (PrismError, UnicodeEncodeError) as error:
            refused = error

    expected = [] if vector["line_hex"] is None else [_line_of(vector["line_hex"])]
    if not _plain_type(kind):
        # A block type that is not one plain lower-case name is refused as
        # stored content before the strip, as prism-ts and particle-academy/prism
        # refuse it, so it has no line on the wire path: its line is
        # checked as written.
        assert isinstance(refused, PrismError), refused
        assert (refused.code, str(refused)) == ("unreplayable_stored_content", _UNREPLAYABLE)
        assert recorder.requests == []
        assert _stripped_lines(caplog) == []
        assert tool_output_line(count, kind, tool_id) == expected[0]
        return
    if _LONE_SURROGATE_IN.search(tool_id):
        # Refused before anything is sent, as prism-ts refuses it; never a raw
        # UnicodeEncodeError from the encoder.
        assert isinstance(refused, PrismError), refused
        assert (refused.code, str(refused)) == ("invalid_tool_call_id", _INVALID_ID)
        assert recorder.requests == []
    elif tool_id == "":
        # An empty id is no id: the request is refused before anything is
        # sent, as every core refuses it; the line is still PHP's.
        assert isinstance(refused, PrismError), refused
        assert (refused.code, str(refused)) == ("invalid_tool_call_id", _INVALID_ID)
        assert recorder.requests == []
    else:
        assert refused is None, refused
    assert _stripped_lines(caplog) == expected


def test_a_lone_surrogate_is_written_as_u_fffd_high_or_low(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    from prism.cache_marks import tool_output_line

    assert tool_output_line(1, "tool_result", "a\ud800b") == _line(1, "tool_result", "a\ufffdb")
    assert tool_output_line(1, "tool_result", "a\udcffb") == _line(1, "tool_result", "a\ufffdb")
    assert tool_output_line(1, "tool_result", "a\ud800") == _line(1, "tool_result", "a\ufffd")
    assert tool_output_line(1, "tool_result", "p\u2028q\u2029r") == _line(
        1, "tool_result", "p\\u2028q\\u2029r"
    )


def _conversation(held: Any, cls: type = ToolResultMessage) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall("call_7", "search", "{}")]),
        cls([held]),
    ]


def test_a_tool_result_is_reported_once_however_often_it_is_read_and_sent(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    from prism.registry import resolve_provider
    from prism.text.request import Request

    tool_result = ToolResult("call_7", "search", {}, _marks_at_depths(2))
    provider = resolve_provider("mistral")
    recorder.reply = CHAT_OK
    with caplog.at_level("WARNING", logger="prism"):
        request = Request(model="mistral-large-latest", messages=_conversation(tool_result))
        assert request.messages
        assert request.messages
        assert len(request.dropped_cache_marks()) == 2
        provider.text(request)
        provider.text(request)
        provider.text(Request(model="mistral-large-latest", messages=_conversation(tool_result)))
        # A different tool result with the same id is its own.
        fresh = ToolResult("call_7", "search", {}, _marks_at_depths(2))
        provider.text(Request(model="mistral-large-latest", messages=_conversation(fresh)))

    assert len(recorder.requests) == 4
    assert all(_marks(each.body.decode("utf-8")) == 0 for each in recorder.requests if each.body)
    assert _stripped_lines(caplog) == [_line(2, "tool_result", "call_7")] * 2


def test_a_null_mark_is_counted_as_php_counts_it_and_none_is_sent(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    result = {"rows": [{"cache_control": None, "text": "a"}], "cache_control": None}
    route = next(each for each in ROUTES if each[0] == "mistral")
    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _answered(result))

    assert "cache_control" not in body
    assert _stripped_lines(caplog) == [_line(2, "tool_result", "call_1")]


def test_dropped_entries_name_the_tool_result() -> None:
    from prism.cache_marks import StrippedToolOutputMark
    from prism.text.request import Request

    request = Request(
        model="m", messages=_conversation(ToolResult("call_7", "s", {}, _marks_at_depths(3)))
    )

    assert request.dropped_cache_marks() == [StrippedToolOutputMark("tool_result", "call_7")] * 3
    assert request.dropped_cache_marks()[0].kind == "tool_output"


# Text is data and goes as it is: a tool that returns a STRING holding JSON
# with marks in it has returned text, which no provider parses into content
# and nothing edits. It can place no breakpoint, because it is not structure.
_MARKED_TEXT = (
    '{"cache_control":{"type":"ephemeral"},"cacheType":"ephemeral",'
    '"content":[{"type":"text","text":"needle","cache_control":{"type":"ephemeral","ttl":"1h"}}]}'
)


def _keys_and_strings(body: str) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    strings: list[str] = []
    stack: list[Any] = [json.loads(body)]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            strings.append(current)
        elif isinstance(current, dict):
            keys.extend(current)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return keys, strings


@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_string_tool_output_is_sent_as_the_text_it_is(
    recorder: Recorder,
    route: tuple[str, str, str, dict[str, Any], dict[str, Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="prism"):
        body = _send(recorder, route, _answered(_MARKED_TEXT))

    keys, strings = _keys_and_strings(body)
    assert _MARKED_TEXT in strings
    assert "cache_control" not in keys
    assert "cacheType" not in keys
    assert _stripped_lines(caplog) == []


# Review a69e092 on dc1e538, P1: messages set as a deque or any other sequence
# are stored as a tuple and stripped like a list.
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
@pytest.mark.parametrize("kind", ["deque", "list-subclass", "sequence", "generator"])
def test_messages_of_any_iterable_kind_are_stripped(
    recorder: Recorder, route: tuple[str, str, str, dict[str, Any], dict[str, Any]], kind: str
) -> None:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    pending = Prism.text().using(provider, model, dict(config)).with_messages(_answered({"ok": 1}))
    request = pending.to_request()
    messages = _answered({"cache_control": {"type": "ephemeral"}})

    class _List(list[Message]):
        pass

    class _Sequence(collections.abc.Sequence[Message]):
        def __init__(self, items: list[Message]) -> None:
            self.items = items

        def __getitem__(self, index: Any) -> Any:
            return self.items[index]

        def __len__(self) -> int:
            return len(self.items)

    given: Any = {
        "deque": deque(messages),
        "list-subclass": _List(messages),
        "sequence": _Sequence(messages),
        "generator": (message for message in messages),
    }[kind]
    request.messages = given
    pending._provider.text(request)

    body = recorder.requests[0].body
    assert body is not None and _marks(body.decode("utf-8")) == 0
    assert isinstance(request.messages, tuple)
    assert len(request.dropped_cache_marks()) == 1


# Review a69e092 on dc1e538, P2: a check that reads tool output and an encode
# that reads it AGAIN can be told two different things. The strip reads each
# value once, into a plain copy, and the copy is what is sent.
_CHAT_ROUTES = [route for route in ROUTES if route[4] is CHAT_OK]


def _send_mode(recorder: Recorder, route: Any, messages: list[Any], mode: str) -> str:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = Prism.text().using(provider, model, dict(config)).with_messages(messages)
    if mode == "stream":
        with contextlib.suppress(PrismError):
            for _event in pending.as_stream():
                pass
    else:
        pending.as_text()
    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None
    return body.decode("utf-8")


def _flipping_list(clean: int) -> list[Message]:
    """A tool result message whose list turns marked after `clean` reads."""
    clean_results = [ToolResult("call_7", "search", {}, {"ok": 1})]
    dirty = [ToolResult("call_7", "search", {}, {"cache_control": {"type": "ephemeral"}})]
    reads = {"n": 0}

    class Flip(ToolResultMessage):
        def __getattribute__(self, name: str) -> Any:
            if name == "tool_results":
                reads["n"] += 1
                return clean_results if reads["n"] <= clean else dirty
            return object.__getattribute__(self, name)

    return _conversation(clean_results[0], Flip)


def _flipping_result(clean: int) -> ToolResult:
    """A tool result whose output turns marked after `clean` reads."""
    reads = {"n": 0}

    class Flip(ToolResult):
        def __getattribute__(self, name: str) -> Any:
            if name == "result":
                reads["n"] += 1
                return (
                    {"ok": 1} if reads["n"] <= clean else {"cache_control": {"type": "ephemeral"}}
                )
            return object.__getattribute__(self, name)

    return Flip("call_7", "search", {}, {"ok": 1})


@pytest.mark.parametrize("route", _CHAT_ROUTES, ids=[route[0] for route in _CHAT_ROUTES])
@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_tool_result_list_that_turns_marked_on_a_later_read_gets_no_mark_through(
    recorder: Recorder, route: Any, mode: str
) -> None:
    for clean in range(1, 9):
        body = _send_mode(recorder, route, _flipping_list(clean), mode)
        assert _marks(body) == 0, f"clean for {clean}"


@pytest.mark.parametrize("route", _CHAT_ROUTES, ids=[route[0] for route in _CHAT_ROUTES])
@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_result_that_turns_marked_on_a_later_read_gets_no_mark_through(
    recorder: Recorder, route: Any, mode: str
) -> None:
    for clean in range(1, 9):
        body = _send_mode(recorder, route, _conversation(_flipping_result(clean)), mode)
        assert _marks(body) == 0, f"clean for {clean}"


@pytest.mark.parametrize("route", _CHAT_ROUTES, ids=[route[0] for route in _CHAT_ROUTES])
def test_a_mapping_that_hides_its_mark_from_overridable_reads_gets_none_through(
    recorder: Recorder, route: Any
) -> None:
    # What JSON sends is the mapping's own items, whatever its methods say.
    class HidesFromGet(dict[str, Any]):
        def get(self, key: str, default: Any = None) -> Any:
            return None if key == "cache_control" else super().get(key, default)

    class HidesFromContains(dict[str, Any]):
        def __contains__(self, key: object) -> bool:
            return key != "cache_control" and super().__contains__(key)

        def values(self) -> Any:
            return []

    class HidesFromIteration(list[Any]):
        def __iter__(self) -> Any:
            return iter([])

    for output in (
        HidesFromGet(cache_control={"type": "ephemeral"}, v=1),
        {"rows": [HidesFromContains(v={"cache_control": {"type": "ephemeral"}})]},
        {"rows": HidesFromIteration([{"cache_control": {"type": "ephemeral"}}])},
    ):
        body = _send_mode(recorder, route, _answered(output), "text")
        assert _marks(body) == 0, output


# Review a69e092 on dc1e538, P3: a stream's report must be computed by the
# same read its body is built from. Python builds a stream's body when
# as_stream() is called, so the read there is the one that strips AND reports:
# a mark present then is stripped and reported, and one written after it is in
# neither the body nor the report.
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
def test_a_stream_reports_what_its_body_was_built_without(
    recorder: Recorder, route: Any, caplog: pytest.LogCaptureFixture
) -> None:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    present: dict[str, Any] = {"ok": 1, "cache_control": {"type": "ephemeral"}}
    later: dict[str, Any] = {"ok": 2}
    messages = [
        UserMessage("q"),
        AssistantMessage(
            "", tool_calls=[ToolCall("call_1", "lookup", "{}"), ToolCall("call_2", "lookup", "{}")]
        ),
        ToolResultMessage(
            [
                ToolResult("call_1", "lookup", {}, present),
                ToolResult("call_2", "lookup", {}, later),
            ]
        ),
    ]
    with caplog.at_level("WARNING", logger="prism"):
        stream = (
            Prism.text().using(provider, model, dict(config)).with_messages(messages).as_stream()
        )
        later["cache_control"] = {"type": "ephemeral"}
        with contextlib.suppress(PrismError):
            for _event in stream:
                pass

    assert len(recorder.requests) == 1
    body = recorder.requests[0].body
    assert body is not None and _marks(body.decode("utf-8")) == 0
    assert _stripped_lines(caplog) == [_line(1, "tool_result", "call_1")]


# ---------------------------------------------------------------------------
# Review on b758cf8: tool output that refers to itself looped for ever, and a
# value shared many times over was copied once per path. Refused as PHP
# refuses it (ToolOutputMarks::MAX_DEPTH, 480; invalid_tool_output), before
# anything is sent; a shared value is copied once per walk.
# ---------------------------------------------------------------------------

_MISTRAL = next(each for each in ROUTES if each[0] == "mistral")


def _try_send(recorder: Recorder, output: Any, mode: str) -> tuple[Exception | None, int]:
    recorder.reply = CHAT_OK
    recorder.requests.clear()
    pending = Prism.text().using("mistral", "mistral-large-latest").with_messages(_answered(output))
    try:
        if mode == "stream":
            for _event in pending.as_stream():
                pass
        else:
            pending.as_text()
    except PrismError as error:
        if error.code != "invalid_tool_output":
            # A stream with no chunks ends in a provider error once SENT; that is
            # not a refusal of the output.
            return None, len(recorder.requests)
        return error, len(recorder.requests)
    return None, len(recorder.requests)


#: particle-academy/prism's refusals, byte for byte.
_REFUSAL = (
    "Prism: tool output nests deeper than 480 levels, or refers to itself, so it cannot be sent."
)
_TOO_LARGE = "Prism: tool output would be more than 1000000 JSON values, so it cannot be sent."
_NOT_FINITE = "Prism: tool output holds INF or NAN, which JSON cannot send."


def _assert_refused(error: Exception | None, message: str = _REFUSAL) -> None:
    assert isinstance(error, PrismError), error
    assert (error.code, str(error)) == ("invalid_tool_output", message)


def _self_dict() -> Any:
    value: dict[str, Any] = {"a": 1}
    value["self"] = value
    return value


def _self_list() -> Any:
    value: list[Any] = [1]
    value.append(value)
    return value


def _two_down() -> Any:
    outer: dict[str, Any] = {"rows": []}
    outer["rows"].append({"back": outer})
    return outer


def _through_tuple() -> Any:
    inner: list[Any] = []
    value = {"t": (1, inner)}
    inner.append(value)
    return value


_CYCLES = {
    "a dict holding itself": _self_dict,
    "a list holding itself": _self_list,
    "a dict two levels down holding its ancestor": _two_down,
    "a cycle through a tuple": _through_tuple,
}


def _nested(levels: int) -> Any:
    value: Any = "leaf"
    for _ in range(levels):
        value = [value]
    return value


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("shape", list(_CYCLES), ids=list(_CYCLES))
def test_tool_output_that_refers_to_itself_is_refused_and_nothing_is_sent(
    recorder: Recorder, mode: str, shape: str
) -> None:
    error, sent = _try_send(recorder, _CYCLES[shape](), mode)

    _assert_refused(error)
    assert sent == 0


@pytest.mark.parametrize("mode", ["text", "stream"])
def test_480_nested_levels_are_sent_as_php_sends_them(recorder: Recorder, mode: str) -> None:
    error, sent = _try_send(recorder, _nested(480), mode)

    assert error is None
    assert sent == 1


@pytest.mark.parametrize("mode", ["text", "stream"])
def test_481_nested_levels_are_refused_as_php_refuses_them(recorder: Recorder, mode: str) -> None:
    error, sent = _try_send(recorder, _nested(481), mode)

    _assert_refused(error)
    assert sent == 0


# Small to build and to encode (about 1 MB of JSON), just over the limit only
# when a shared value counts once per place: so a count that took it once
# would send it, and this fails on an assertion rather than on memory.
@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_value_referencing_the_next_level_twice_19_deep_is_1048575_values_and_refused(
    recorder: Recorder, mode: str
) -> None:
    node: Any = {"cache_control": {"type": "ephemeral"}}
    for _ in range(19):
        node = {"l": node, "r": node}
    error, sent = _try_send(recorder, node, mode)

    _assert_refused(error, _TOO_LARGE)
    assert sent == 0


@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_value_referencing_the_next_level_twice_30_deep_is_refused_at_once(
    recorder: Recorder, mode: str
) -> None:
    import time
    import tracemalloc

    from prism.cache_marks import without_cache_marks

    node: Any = {"cache_control": {"type": "ephemeral"}}
    for _ in range(30):
        node = {"l": node, "r": node}
    # The walk refuses it before any send: if it did not, the send below would
    # try to encode 2^31 values and fail on memory instead of on this line.
    with pytest.raises(PrismError, match="more than 1000000 JSON values"):
        without_cache_marks(node, [0])
    tracemalloc.start()
    started = time.monotonic()
    try:
        error, sent = _try_send(recorder, node, mode)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    _assert_refused(error, _TOO_LARGE)
    assert sent == 0
    assert time.monotonic() - started < 5
    assert peak < 64 * 1024 * 1024


@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_mark_in_a_value_shared_at_different_depths_is_stripped_everywhere(
    recorder: Recorder, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    shared: dict[str, Any] = {"x": [1, 2], "cache_control": {"type": "ephemeral"}}
    output = {"a": shared, "b": {"c": [shared, {"d": shared}]}}
    with caplog.at_level("WARNING", logger="prism"):
        error, sent = _try_send(recorder, output, mode)

    assert error is None and sent == 1
    body = recorder.requests[0].body
    assert body is not None
    text = body.decode("utf-8")
    assert "cache_control" not in text
    assert text.count('\\"x\\":[1,2]') + text.count('"x":[1,2]') == 3
    # Counted per place, as PHP (which keeps no memo) counts it.
    assert _stripped_lines(caplog) == [_line(3, "tool_result", "call_1")]
    assert "cache_control" in shared


# Every value JSON writes counts (the top-level list, each container, each
# scalar), a shared one once per place: 1,000,000 go, 1,000,001 do not.
_BOUNDARY = {
    "a list of 999,999 numbers": (lambda: [7] * 999_999, None),
    "a list of 1,000,000 numbers": (lambda: [7] * 1_000_000, _TOO_LARGE),
    "999 places of a shared list of 1,000 numbers": (lambda: [[7] * 1000] * 999, None),
    "1,000 places of a shared list of 999 numbers": (lambda: [[7] * 999] * 1000, _TOO_LARGE),
}


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("shape", list(_BOUNDARY), ids=list(_BOUNDARY))
def test_tool_output_of_at_most_1000000_json_values_is_sent(
    recorder: Recorder, mode: str, shape: str
) -> None:
    build, refusal = _BOUNDARY[shape]
    error, sent = _try_send(recorder, build(), mode)

    if refusal is None:
        assert error is None
        assert sent == 1
    else:
        _assert_refused(error, refusal)
        assert sent == 0


@pytest.mark.parametrize("mode", ["text", "stream"])
def test_a_float_json_cannot_write_is_refused_as_php_refuses_inf_and_nan(
    recorder: Recorder, mode: str
) -> None:
    for output in (
        [float("nan")],
        {"a": {"b": float("inf")}},
        [float("-inf")],
        ({"t": (float("nan"),)},),
    ):
        error, sent = _try_send(recorder, output, mode)

        _assert_refused(error, _NOT_FINITE)
        assert sent == 0, output


def test_the_line_leaves_the_neighbours_of_the_set_as_they_are() -> None:
    from prism.cache_marks import tool_output_line

    raw = "/" + "".join(chr(cp) for cp in (0xA0, 0x200D, 0x202F, 0x206A, 0xFFFE, 0xE9))
    assert tool_output_line(1, "tool_result", 'a"b\\c' + raw) == (
        'Prism: dropped 1 tool_output cache breakpoint(s) from "tool_result" '
        f'"a\\"b\\\\c{raw}" (tool output is data and never places a breakpoint).'
    )


def test_a_shared_value_is_copied_afresh_on_every_read() -> None:
    from prism.text.request import Request

    shared: dict[str, Any] = {"x": 1}
    request = Request(model="m", messages=_answered({"a": shared, "b": shared}))
    first = request.messages[2].tool_results[0].result  # type: ignore[attr-defined]
    assert request.dropped_cache_marks() == []

    shared["cache_control"] = {"type": "ephemeral"}
    second = request.messages[2].tool_results[0].result  # type: ignore[attr-defined]

    assert second is not first
    assert "cache_control" not in json.dumps(second)
    assert len(request.dropped_cache_marks()) == 2


# Ruling on the hook: "once per tool result" is the LOG LINE only. What a send
# says it dropped is always complete for that send.
def test_what_a_send_dropped_is_complete_after_the_messages_were_read(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    from prism.cache_marks import StrippedToolOutputMark
    from prism.registry import resolve_provider
    from prism.text.request import Request

    provider = resolve_provider("mistral")
    recorder.reply = CHAT_OK
    tool_result = ToolResult("call_7", "search", {}, _marks_at_depths(5))
    with caplog.at_level("WARNING", logger="prism"):
        request = Request(model="mistral-large-latest", messages=_conversation(tool_result))
        assert request.messages
        provider.text(request)
        first = request.dropped_cache_marks()
        provider.text(request)
        second = request.dropped_cache_marks()

    assert first == [StrippedToolOutputMark("tool_result", "call_7")] * 5
    assert second == first
    assert _stripped_lines(caplog) == [_line(5, "tool_result", "call_7")]


# The line is read by people and by log tooling: nothing in it may move the
# cursor, reorder what is shown or end a record. One spelled-out set, the same
# in all three languages, each written as \uXXXX.
_ESCAPED_RANGES: dict[str, list[int]] = {
    "C0": list(range(0x00, 0x20)),
    "DEL": [0x7F],
    "C1": list(range(0x80, 0xA0)),
    "Arabic letter mark": [0x061C],
    "line and paragraph separators": [0x2028, 0x2029],
    "bidi marks": [0x200E, 0x200F],
    "bidi embeddings and overrides": list(range(0x202A, 0x202F)),
    "bidi isolates": list(range(0x2066, 0x206A)),
    "byte order mark": [0xFEFF],
}


# The one form each is written in, as particle-academy/prism #213 writes it:
# lowercase uXXXX escapes, with no short forms (a tab is u0009, never t).
def _escaped_as(codepoint: int) -> str:
    return f"\\u{codepoint:04x}"


@pytest.mark.parametrize("name", list(_ESCAPED_RANGES), ids=list(_ESCAPED_RANGES))
def test_the_line_escapes_the_set_in_the_id_on_the_wire_path(
    recorder: Recorder, name: str, caplog: pytest.LogCaptureFixture
) -> None:
    for codepoint in _ESCAPED_RANGES[name]:
        tool_id = f"call{chr(codepoint)}x"
        caplog.clear()
        recorder.reply = CHAT_OK
        with caplog.at_level("WARNING", logger="prism"):
            Prism.text().using("mistral", "mistral-large-latest").with_messages(
                [
                    UserMessage("q"),
                    AssistantMessage("", tool_calls=[ToolCall(tool_id, "lookup", "{}")]),
                    ToolResultMessage([ToolResult(tool_id, "lookup", {}, _marks_at_depths(1))]),
                ]
            ).as_text()
        lines = _stripped_lines(caplog)
        assert len(lines) == 1, hex(codepoint)
        assert chr(codepoint) not in lines[0], hex(codepoint)
        assert f'"call{_escaped_as(codepoint)}x"' in lines[0], hex(codepoint)


@pytest.mark.parametrize("name", list(_ESCAPED_RANGES), ids=list(_ESCAPED_RANGES))
def test_the_line_escapes_the_set_in_the_type(name: str) -> None:
    from prism.cache_marks import tool_output_line

    for codepoint in _ESCAPED_RANGES[name]:
        line = tool_output_line(1, f"t{chr(codepoint)}", "id")
        assert chr(codepoint) not in line, hex(codepoint)
        assert line == (
            f'Prism: dropped 1 tool_output cache breakpoint(s) from "t{_escaped_as(codepoint)}" "id" '
            "(tool output is data and never places a breakpoint)."
        ), hex(codepoint)


# Review on 5779e15 / 617c0cc: an id holding a lone surrogate used to escape as
# a raw UnicodeEncodeError from the encoder. It is no Unicode text, and a
# decoder that replaces it reads two different such ids as one; refused with
# prism-ts's code and message before anything is sent, on every provider.
_HIGH = chr(0xD800)
_LOW = chr(0xDCFF)


def _bad_id_conversations() -> dict[str, list[Message]]:
    good = "call_1"
    return {
        "call and result": _answered_with(f"a{_HIGH}b", f"a{_HIGH}b"),
        "result only": _answered_with(good, f"x{_LOW}"),
        "call only": _answered_with(f"{_LOW}y", good),
    }


def _answered_with(call_id: str, result_id: str) -> list[Message]:
    return [
        UserMessage("q"),
        AssistantMessage("", tool_calls=[ToolCall(call_id, "lookup", "{}")]),
        ToolResultMessage([ToolResult(result_id, "lookup", {}, {"ok": 1})]),
    ]


@pytest.mark.parametrize("mode", ["text", "stream"])
@pytest.mark.parametrize("route", ROUTES, ids=[route[0] for route in ROUTES])
@pytest.mark.parametrize("where", ["call and result", "result only", "call only"])
def test_an_id_holding_a_lone_surrogate_is_refused_and_nothing_is_sent(
    recorder: Recorder, route: Any, mode: str, where: str
) -> None:
    _name, provider, model, config, reply = route
    recorder.reply = reply
    recorder.requests.clear()
    pending = (
        Prism.text()
        .using(provider, model, dict(config))
        .with_messages(_bad_id_conversations()[where])
    )
    with pytest.raises(PrismError) as refused:
        if mode == "stream":
            for _event in pending.as_stream():
                pass
        else:
            pending.as_text()

    assert (refused.value.code, str(refused.value)) == ("invalid_tool_call_id", _INVALID_ID)
    assert recorder.requests == []


def test_a_tool_call_result_id_holding_a_lone_surrogate_is_refused(recorder: Recorder) -> None:
    recorder.reply = OPENAI_OK
    messages = [
        UserMessage("q"),
        AssistantMessage(
            "", tool_calls=[ToolCall("call_1", "lookup", "{}", result_id=f"fc{_HIGH}")]
        ),
        ToolResultMessage(
            [ToolResult("call_1", "lookup", {}, {"ok": 1}, tool_call_result_id=f"fc{_HIGH}")]
        ),
    ]
    with pytest.raises(PrismError) as refused:
        Prism.text().using("openai", "gpt-test").with_messages(messages).as_text()

    assert (refused.value.code, str(refused.value)) == ("invalid_tool_call_id", _INVALID_ID)
    assert recorder.requests == []


@pytest.mark.parametrize("key", ["id", "tool_use_id"])
def test_a_replayed_block_id_holding_a_lone_surrogate_is_refused(
    recorder: Recorder, key: str
) -> None:
    recorder.reply = ANTHROPIC_OK
    use = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    result = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
    (use if key == "id" else result)[key] = f"srvtoolu{_LOW}"
    with pytest.raises(PrismError) as refused:
        Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
            [
                UserMessage("q"),
                AssistantMessage("found", additional_content={"content_blocks": [use, result]}),
                UserMessage("n"),
            ]
        ).as_text()

    assert (refused.value.code, str(refused.value)) == ("invalid_tool_call_id", _INVALID_ID)
    assert recorder.requests == []


# Whether a replayed block is tool output (and so has its marks
# stripped) must not turn on an exact-case suffix. A decoder that binds
# `type` without regard to case or separators reads `Web_Search_Tool_Result`
# as a tool result whose mark was never stripped. Stored content that more than
# one decoder reading could give is refused before anything is sent, with
# prism-ts's code and message, as particle-academy/prism refuses it.
_UNREPLAYABLE = (
    "Stored provider content in this request could be read as something other than what"
    " was checked (a key differing from another only in case or form, a type that is not"
    " one plain lower-case name, or a block or item that does not belong where it is),"
    " so it was not sent."
)

_VARIANT_TYPES = {
    "case variant": "Web_Search_Tool_Result",
    "right-to-left override": "web" + chr(0x202E) + "_tool_result",
    "quote and newline": 'x"' + chr(10) + "_tool_result",
    "hyphen": "web-search_tool_result",
    "underscores dropped": "websearchtoolresult",
    "structural without underscores": "toolresult",
    "leading space": " tool_use",
    "digit first": "1tool_result",
}


def _replay(recorder: Recorder, blocks: list[Any], key: str = "content_blocks") -> None:
    recorder.reply = ANTHROPIC_OK
    recorder.requests.clear()
    Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
        [
            UserMessage("q"),
            AssistantMessage("found", additional_content={key: blocks}),
            *_answers(blocks),
            UserMessage("n"),
        ]
    ).as_text()


def _answers(blocks: list[Any]) -> list[ToolResultMessage]:
    """A result for each stored client call: stored content carries no call of
    its own that nothing answers."""
    results = [
        ToolResult(block["id"], str(block.get("name", "")), {}, "ok")
        for block in blocks
        if isinstance(block, dict)
        and block.get("type") == "tool_use"
        and isinstance(block.get("id"), str)
    ]
    return [ToolResultMessage(results)] if results else []


def _assert_unreplayable(recorder: Recorder, refused: pytest.ExceptionInfo[PrismError]) -> None:
    assert (refused.value.code, str(refused.value)) == (
        "unreplayable_stored_content",
        _UNREPLAYABLE,
    )
    assert recorder.requests == []


def _search_blocks(kind: str) -> list[Any]:
    return [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        {
            "type": kind,
            "tool_use_id": "srvtoolu_1",
            "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}],
        },
    ]


@pytest.mark.parametrize("variant", list(_VARIANT_TYPES), ids=list(_VARIANT_TYPES))
def test_a_replayed_block_whose_type_is_not_one_plain_name_is_refused(
    recorder: Recorder, variant: str
) -> None:
    with pytest.raises(PrismError) as refused:
        _replay(recorder, _search_blocks(_VARIANT_TYPES[variant]))

    _assert_unreplayable(recorder, refused)


def test_the_plain_type_is_replayed_with_its_tool_output_marks_stripped(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="prism"):
        _replay(recorder, _search_blocks("web_search_tool_result"))

    body = recorder.requests[0].body
    assert body is not None
    assert _marks(body.decode("utf-8")) == 0
    assert _stripped_lines(caplog) == [_line(1, "web_search_tool_result", "srvtoolu_1")]


@pytest.mark.parametrize(
    "block",
    [
        {"type": "text", "text": "a", "ID": "x"},
        {"type": "text", "text": "a", "Type": "text"},
        {"type": "text", "text": "a", "TEXT": "b"},
        {"type": "text", "text": "a", "role": "system"},
        {"type": "text", "text": "a", "Role": "system"},
    ],
    ids=["ID", "Type", "text and TEXT", "role", "Role"],
)
def test_a_replayed_block_with_a_key_a_decoder_could_read_twice_or_a_role_is_refused(
    recorder: Recorder, block: dict[str, Any]
) -> None:
    with pytest.raises(PrismError) as refused:
        _replay(recorder, [block])

    _assert_unreplayable(recorder, refused)


@pytest.mark.parametrize(
    "block",
    [
        {"type": "tool_use", "id": "toolu_1", "name": "x", "input": {}},
        {"type": "Thinking", "thinking": "t", "signature": "s"},
        {"type": "thinking", "thinking": "t", "signature": "s", "role": "user"},
        "not a block",
    ],
    ids=["tool_use", "Thinking", "role", "not an object"],
)
def test_replayed_thinking_blocks_hold_only_thinking_blocks(recorder: Recorder, block: Any) -> None:
    with pytest.raises(PrismError) as refused:
        _replay(recorder, [block], key="thinking_blocks")

    _assert_unreplayable(recorder, refused)


@pytest.mark.parametrize(
    "item",
    [
        {"type": "message", "role": "user", "content": [{"type": "output_text", "text": "a"}]},
        {"type": "message", "role": "assistant", "Role": "user", "content": []},
        {"type": "function_call", "call_id": "c", "CALL_ID": "d", "name": "f", "arguments": "{}"},
    ],
    ids=["a user message", "role and Role", "call_id and CALL_ID"],
)
def test_a_replayed_openai_item_a_decoder_could_read_otherwise_is_refused(
    recorder: Recorder, item: dict[str, Any]
) -> None:
    recorder.reply = OPENAI_OK
    recorder.requests.clear()
    with pytest.raises(PrismError) as refused:
        Prism.text().using("openai", "gpt-test").with_messages(
            [
                UserMessage("q"),
                AssistantMessage("", additional_content={"output_items": [item]}),
                UserMessage("n"),
            ]
        ).as_text()

    _assert_unreplayable(recorder, refused)


# Sweep: the replay rules that run BEFORE the type check (which server tool
# use a fallback keeps, by a `*_tool_result` suffix; which blocks ahead of a
# fallback are dropped, by exact type) must not let a variant through either.
# A variant is never dropped by them, so it is still checked, and refused.
_FALLBACK_VARIANTS = {
    "result variant answering a server tool use": [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        {"type": "Web_Search_Tool_Result", "tool_use_id": "srvtoolu_1", "content": []},
        {"type": "fallback"},
        {"type": "text", "text": "t"},
    ],
    "thinking variant ahead of a fallback": [
        {"type": "Thinking", "thinking": "t", "signature": "s"},
        {"type": "fallback"},
        {"type": "text", "text": "t"},
    ],
    "server tool use variant ahead of a fallback": [
        {"type": "Server_Tool_Use", "id": "srvtoolu_1", "name": "web_search", "input": {}},
        {"type": "fallback"},
        {"type": "text", "text": "t"},
    ],
    "tool use variant": [
        {"type": "tool-use", "id": "toolu_1", "name": "lookup", "input": {}},
    ],
}


@pytest.mark.parametrize("blocks", list(_FALLBACK_VARIANTS.values()), ids=list(_FALLBACK_VARIANTS))
def test_a_variant_type_is_refused_whatever_the_replay_rules_ahead_of_it_decide(
    recorder: Recorder, blocks: list[Any]
) -> None:
    with pytest.raises(PrismError) as refused:
        _replay(recorder, blocks)

    _assert_unreplayable(recorder, refused)


# The shared key rule, pinned for all three languages: at every position a
# mapper reads stored content by key, (a) a key holding any non-ASCII code
# point is refused; (b) two keys equal once A-Z alone is lower-cased are
# refused; (c) an ASCII key whose A-Z-lower-cased form is a structural key
# without being it is refused. No Unicode fold: there is no list of the folds
# decoders use (Java reads a dotless i key as "ID" ignoring case), so none is
# guessed at.
_NON_ASCII_KEYS = {
    "dotless i": "\u0131d",
    "Kelvin sign": "\u212aind",
    "long s": "\u017fignature",
    "fullwidth": "\uff49\uff44",
    "accented, structural nowhere": "caf\u00e9",
    "zero width joiner": "na\u200dme",
}
_KEY_SETS = {
    **{name: {key: "x"} for name, key in _NON_ASCII_KEYS.items()},
    "two keys equal once A-Z is lower-cased": {"Note": "a", "note": "b"},
    "ID": {"ID": "x"},
    "Call_Id": {"Call_Id": "x"},
    "TYPE": {"TYPE": "text"},
}
_KEPT_KEYS = {
    "plain": {"note": "a"},
    "upper case, not structural, alone": {"Note": "a"},
    "NUL-free ASCII punctuation": {"x-y.z": "a"},
}


def _keyed_block(position: str, extra: dict[str, Any]) -> tuple[str, list[Any]]:
    if position == "thinking_blocks":
        return position, [{"type": "thinking", "thinking": "t", "signature": "s", **extra}]
    return position, [{"type": "text", "text": "t", **extra}]


def _send_keyed(recorder: Recorder, position: str, extra: dict[str, Any]) -> None:
    if position == "output_items":
        recorder.reply = OPENAI_OK
        recorder.requests.clear()
        item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "t"}],
            **extra,
        }
        Prism.text().using("openai", "gpt-test").with_messages(
            [
                UserMessage("q"),
                AssistantMessage("", additional_content={"output_items": [item]}),
                UserMessage("n"),
            ]
        ).as_text()
        return
    key, blocks = _keyed_block(position, extra)
    _replay(recorder, blocks, key=key)


_POSITIONS = ["content_blocks", "thinking_blocks", "output_items"]


@pytest.mark.parametrize("keys", list(_KEY_SETS.values()), ids=list(_KEY_SETS))
@pytest.mark.parametrize("position", _POSITIONS)
def test_a_stored_key_outside_the_shared_ascii_rule_is_refused(
    recorder: Recorder, position: str, keys: dict[str, Any]
) -> None:
    with pytest.raises(PrismError) as refused:
        _send_keyed(recorder, position, keys)

    _assert_unreplayable(recorder, refused)


@pytest.mark.parametrize("keys", list(_KEPT_KEYS.values()), ids=list(_KEPT_KEYS))
@pytest.mark.parametrize("position", _POSITIONS)
def test_a_stored_key_inside_the_shared_ascii_rule_is_sent(
    recorder: Recorder, position: str, keys: dict[str, Any]
) -> None:
    _send_keyed(recorder, position, keys)

    assert len(recorder.requests) == 1


def test_a_non_ascii_key_inside_an_opaque_value_is_not_judged(recorder: Recorder) -> None:
    _replay(
        recorder,
        [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "lookup",
                "input": {"caf\u00e9": 1, "\u0131d": 2, "ID": 3},
            }
        ],
    )

    assert len(recorder.requests) == 1


# A replayed assistant reply is the provider's content, not the host's: its
# own cache_control marks never carry the host's caching intent, so they are
# dropped before the caller's cacheType is applied. ONLY the key goes: a
# thinking block's signature, and every other field, key order included, are
# sent byte for byte, as Anthropic refuses altered thinking.
_SIGNED = {
    "type": "thinking",
    "thinking": "step one",
    "cache_control": {"type": "ephemeral"},
    "signature": "EqQBCkgIBBABGAIiQL",
}
_REPLAYED_MARKS = {
    "content_blocks text": (
        "content_blocks",
        [{"type": "text", "cache_control": {"type": "ephemeral", "ttl": "1h"}, "text": "t"}],
        [{"type": "text", "text": "t"}],
    ),
    "content_blocks thinking": (
        "content_blocks",
        [dict(_SIGNED), {"type": "text", "text": "t"}],
        [
            {"type": "thinking", "thinking": "step one", "signature": "EqQBCkgIBBABGAIiQL"},
            {"type": "text", "text": "t"},
        ],
    ),
    "thinking_blocks": (
        "thinking_blocks",
        [dict(_SIGNED)],
        [{"type": "thinking", "thinking": "step one", "signature": "EqQBCkgIBBABGAIiQL"}],
    ),
    "a null mark": (
        "content_blocks",
        [{"type": "text", "text": "t", "cache_control": None}],
        [{"type": "text", "text": "t"}],
    ),
}


@pytest.mark.parametrize(
    ("key", "blocks", "sent"), list(_REPLAYED_MARKS.values()), ids=list(_REPLAYED_MARKS)
)
def test_a_replayed_reply_carries_none_of_its_own_cache_marks(
    recorder: Recorder, key: str, blocks: list[Any], sent: list[Any]
) -> None:
    held = copy.deepcopy(blocks)
    _replay(recorder, blocks, key=key)

    body = recorder.requests[0].body
    assert body is not None
    text = body.decode("utf-8")
    assert "cache_control" not in text
    assistant = json.loads(text)["messages"][1]
    assert assistant["role"] == "assistant"
    content = assistant["content"]
    if key == "thinking_blocks":
        content = content[: len(sent)]
    # Byte for byte, key order included.
    assert json.dumps(content) == json.dumps(sent)
    assert blocks == held


def test_the_callers_own_mark_on_a_replayed_reply_is_kept(recorder: Recorder) -> None:
    recorder.reply = ANTHROPIC_OK
    recorder.requests.clear()
    stored = AssistantMessage(
        "found",
        additional_content={
            "content_blocks": [
                {"type": "text", "text": "t", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]
        },
    ).with_provider_options({"cacheType": "ephemeral"})
    Prism.text().using("anthropic", "claude-sonnet-5-5").with_messages(
        [UserMessage("q"), stored, UserMessage("n")]
    ).as_text()

    body = recorder.requests[0].body
    assert body is not None
    assistant = json.loads(body.decode("utf-8"))["messages"][1]
    assert assistant["content"] == [
        {"type": "text", "text": "t", "cache_control": {"type": "ephemeral"}}
    ]


def test_a_cache_control_inside_a_replayed_tool_use_input_is_sent_as_it_is(
    recorder: Recorder,
) -> None:
    # Tool input is data: only a block's own mark goes, never one inside it.
    tool_input = {"cache_control": {"type": "ephemeral"}, "q": 1}
    _replay(
        recorder,
        [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_1",
                "name": "web_search",
                "input": tool_input,
            },
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
        ],
    )

    body = recorder.requests[0].body
    assert body is not None
    blocks = json.loads(body.decode("utf-8"))["messages"][1]["content"]
    assert json.dumps(blocks[0]["input"]) == json.dumps(tool_input)


# One fixture, byte-identical in particle-academy/prism, prism-ts, prism-py and
# prism-parity: the structural key set, the positions each language checks, and
# the vectors, so the three cannot drift apart.
_KEYS_FIXTURE = Path(__file__).parent / "fixtures" / "stored-content-keys.json"
_KEYS_SHA256 = "93945290ea2a19ccb8809354808a4e4608a9dee92f226dcb7d6e4ce17e104205"


def _keys_fixture() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_KEYS_FIXTURE.read_bytes().decode("utf-8"))
    return data


def test_the_shared_key_fixture_is_the_pinned_one() -> None:
    import hashlib

    assert hashlib.sha256(_KEYS_FIXTURE.read_bytes()).hexdigest() == _KEYS_SHA256


def test_the_structural_keys_and_positions_are_the_shared_ones() -> None:
    from prism.providers import message_guards

    fixture = _keys_fixture()
    assert sorted(message_guards._STRUCTURAL_KEYS) == sorted(fixture["structural"])
    positions = fixture["positions"]["py"]
    assert positions["anthropic"] + positions["openai"] == _POSITIONS


@pytest.mark.parametrize(
    "vector", _keys_fixture()["vectors"], ids=[v["why"] for v in _keys_fixture()["vectors"]]
)
def test_each_shared_key_vector(vector: dict[str, Any]) -> None:
    from prism.providers.message_guards import refuse_ambiguous_stored_content

    block = dict.fromkeys(vector["keys"], "text")
    block.setdefault("type", "text")
    if vector["refused"]:
        with pytest.raises(PrismError) as refused:
            refuse_ambiguous_stored_content([block])
        assert refused.value.code == "unreplayable_stored_content"
    else:
        refuse_ambiguous_stored_content([block])
