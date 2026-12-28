"""Well-formed conversations whose request bodies must not change.

Shared by the never-weaker wire test and the script that recorded its fixture
on the 0.12.0 code. Nothing here knows any pairing or refusal rule: it builds
conversations and returns the body a provider would have been sent, or the
refusal code raised before anything was.
"""

from __future__ import annotations

from typing import Any

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)
from prism.schema import ObjectSchema, StringSchema

__all__ = ["bodies"]

SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("answer", "The answer"),), ("answer",))
MODELS = {"anthropic": "m", "responses": "m", "chat_completions": "m", "mistral": "m"}


class Stop(BaseException):
    pass


class Recorder:
    def __init__(self):
        self.sent = []

    def send(self, request):
        self.sent.append(request)
        raise Stop

    def stream(self, request):
        self.sent.append(request)
        raise Stop


def body(route, entry, messages, options=None):
    recorder = Recorder()
    provider = "openai" if route in ("responses", "chat_completions") else route
    config = {"api_key": "k", "transport": recorder, "stream_transport": recorder}
    if route == "chat_completions":
        config["api_format"] = "chat_completions"
        config["url"] = "https://llm.example.test/v1"
    pending = Prism.structured() if entry == "structured" else Prism.text()
    if entry == "structured":
        pending.with_schema(SCHEMA)
    pending.using(provider, MODELS[route], config).with_messages(messages)
    if options:
        pending.with_provider_options(options)
    try:
        if entry == "structured":
            pending.as_structured()
        elif entry == "stream":
            list(pending.as_stream())
        else:
            pending.as_text()
    except Stop:
        pass
    except PrismError as error:
        return f"REFUSED {error.code}"
    return recorder.sent[0].body.decode("utf-8")


def rid(route, i):
    return f"call_{i}" if route == "responses" else None


def call(route: str, i: str, args: Any = None) -> ToolCall:
    return ToolCall(i, "lookup", {"q": i} if args is None else args, rid(route, i))


def result(route: str, i: str, content: str | None = None) -> ToolResult:
    return ToolResult(i, "lookup", {}, f"found {i}" if content is None else content, rid(route, i))


def user(text: str = "q") -> UserMessage:
    return UserMessage(text)


def stored(route):
    if route == "anthropic":
        return {
            "content_blocks": [
                {"type": "thinking", "thinking": "x", "signature": "s"},
                {"type": "text", "text": "t"},
                {"type": "tool_use", "id": "a", "name": "lookup", "input": {"q": "a"}},
            ]
        }
    if route == "responses":
        return {
            "output_items": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "function_call",
                    "id": "a",
                    "call_id": "call_a",
                    "name": "lookup",
                    "arguments": '{"q":"a"}',
                },
            ]
        }
    return {}


CASES = {
    "plain": lambda r: [user("hi"), AssistantMessage("hello"), user("again")],
    "one call answered": lambda r: [
        user(),
        AssistantMessage("", [call(r, "a")]),
        ToolResultMessage([result(r, "a")]),
        user("e"),
    ],
    "two calls answered out of order, then a second turn": lambda r: [
        user(),
        AssistantMessage("t", [call(r, "a"), call(r, "b")]),
        ToolResultMessage([result(r, "b"), result(r, "a")]),
        user("n"),
        AssistantMessage("", [call(r, "c")]),
        ToolResultMessage([result(r, "c")]),
        user("e"),
    ],
    "three distinct calls in one step, answered in one message": lambda r: [
        user(),
        AssistantMessage("", [call(r, "a"), call(r, "b"), call(r, "c")]),
        ToolResultMessage([result(r, "a"), result(r, "b"), result(r, "c")]),
        user("e"),
    ],
    "two distinct calls in one step, answered in two messages": lambda r: [
        user(),
        AssistantMessage("", [call(r, "a"), call(r, "b")]),
        ToolResultMessage([result(r, "a")]),
        ToolResultMessage([result(r, "b")]),
        user("e"),
    ],
    "a malformed call answered": lambda r: [
        user(),
        AssistantMessage("", [call(r, "a", "{bad")]),
        ToolResultMessage(
            [result(r, "a", "Tool call arguments for tool lookup are not valid JSON")]
        ),
        user("e"),
    ],
    "stored content with the turn's call": lambda r: [
        user(),
        AssistantMessage("t", [call(r, "a")], stored(r)),
        ToolResultMessage([result(r, "a")]),
        user("e"),
    ],
}

CHAT_CASES = {
    "one id in two steps, each numbering its calls from call_0": lambda r: [
        user(),
        AssistantMessage("", [ToolCall("call_0", "lookup", {"q": "a"})]),
        ToolResultMessage([ToolResult("call_0", "lookup", {}, "r1")]),
        user("n"),
        AssistantMessage("", [ToolCall("call_0", "search", {"q": "b"})]),
        ToolResultMessage([ToolResult("call_0", "search", {}, "r2")]),
        user("e"),
    ],
    "one id in turns separated only by their results": lambda r: [
        user(),
        AssistantMessage("", [ToolCall("call_0", "lookup", {"q": "a"})]),
        ToolResultMessage([ToolResult("call_0", "lookup", {}, "r1")]),
        AssistantMessage("", [ToolCall("call_0", "search", {"q": "b"})]),
        ToolResultMessage([ToolResult("call_0", "search", {}, "r2")]),
        AssistantMessage(
            "", [ToolCall("call_0", "lookup", {"q": "c"}), ToolCall("call_1", "search", {"q": "d"})]
        ),
        ToolResultMessage(
            [ToolResult("call_1", "search", {}, "r4"), ToolResult("call_0", "lookup", {}, "r3")]
        ),
        user("e"),
    ],
}


def bodies() -> dict[str, str]:
    """Every case's body, keyed by route, entry and label."""
    out: dict[str, str] = {}
    for route in ("anthropic", "responses", "chat_completions", "mistral"):
        for entry in ("text", "structured", "stream"):
            for label, build in CASES.items():
                out[f"{route} {entry} {label}"] = body(route, entry, build(route))
            if route in ("chat_completions", "mistral"):
                for label, build in CHAT_CASES.items():
                    out[f"{route} {entry} {label}"] = body(route, entry, build(route))
            if route == "responses":
                out[f"{route} {entry} results-only continuing a stored response"] = body(
                    route,
                    entry,
                    [ToolResultMessage([result(route, "held")])],
                    {"previous_response_id": "resp_0"},
                )
    return out
