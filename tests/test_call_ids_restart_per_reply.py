"""``call_ids_restart_per_reply``: a server that numbers each reply's calls afresh.

Off, the default, the ids of received calls are kept, also one an earlier step
used. On, every received call is given an id of its own. Either way two calls of
one reply under one id are refused, and a stored conversation that repeats an id
in different steps is sent with each result beside the call of its own step.

The setting is the app's configuration: no call, reply, message or environment
variable turns it on. Assertions read the calls a caller gets, the refusals and
the bytes sent.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    Prism,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    configure_providers,
    register_provider,
)
from prism.http import HttpRequest, HttpResponse, HttpStreamResponse
from prism.providers.anthropic.provider import Anthropic
from prism.providers.mistral.provider import Mistral
from prism.providers.openai.provider import OpenAI
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import ToolCallEvent

NAME = "call_ids_restart_per_reply"
URL = "https://llm.example.test/v1"
KEY = "ids-restart-test"
ENTRIES = ("text", "structured", "stream")
OWN_ID = re.compile(r"call_[0-9a-f]{32}")
ANSWER = '{"a":"x"}'
SCHEMA = ObjectSchema("answer", "The answer", (StringSchema("a", "The answer"),), ("a",))
VALUE = "That is not a valid call_ids_restart_per_reply setting: it must be True or False."
PER_CALL = (
    "call_ids_restart_per_reply is not a per-call setting: set it in the provider's"
    " configure_providers() entry, or pass it to OpenAI() in a register_provider() factory. If you"
    " use the built-in openai provider with your own url, give it such an entry."
)
FORMAT = (
    "call_ids_restart_per_reply applies only to the chat_completions format: remove it, or set"
    " api_format to 'chat_completions'."
)
FIELDS = (
    "The provider entry 'ids-restart-test' has a field that is not a supported provider entry"
    " field. The fields are driver, url, api_key, api_format, organization, project,"
    " allow_private_per_call_url and call_ids_restart_per_reply."
)


def not_taken(provider: str) -> str:
    return (
        "call_ids_restart_per_reply applies only to OpenAI-compatible providers in the"
        f" chat_completions format: {provider} does not take it."
    )


def by_entry(**settings: Any) -> None:
    entry = {"driver": "openai-compatible", "url": URL, **settings}
    configure_providers({KEY: entry}, replace=True)


def by_factory(**settings: Any) -> None:
    def build(**config: Any) -> OpenAI:
        return OpenAI(api_key="k", url=URL, api_format="chat_completions", **settings, **config)

    register_provider(KEY, build, replace=True)


#: Where an app may set it.
PLACES = [pytest.param(by_entry, id="entry"), pytest.param(by_factory, id="factory")]
OFF = [pytest.param({}, id="absent"), pytest.param({NAME: False}, id="false")]


class Server:
    """Answers with one call per id, numbered in its arguments, or with text."""

    def __init__(self, ids: tuple[Any, ...]) -> None:
        self.requests: list[HttpRequest] = []
        self.calls = [
            {
                **({} if value is None else {"id": value}),
                "type": "function",
                "function": {"name": "lookup", "arguments": f'{{"n":{n}}}'},
            }
            for n, value in enumerate(ids, 1)
        ]

    def send(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        message = {"role": "assistant", "content": ANSWER, "tool_calls": self.calls}
        # The reply names the setting too, which must change nothing.
        reply = {
            "id": "r",
            "model": "m",
            NAME: True,
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        }
        return HttpResponse(status=200, headers={}, body=json.dumps(reply).encode("utf-8"))

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        self.requests.append(request)
        deltas: list[tuple[dict[str, Any], str | None]] = [
            *(
                ({"tool_calls": [{"index": index, **call}]}, None)
                for index, call in enumerate(self.calls)
            ),
            ({}, "tool_calls" if self.calls else "stop"),
        ]
        chunks = [
            {
                "id": "r",
                "model": "m",
                NAME: True,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            for delta, finish in deltas
        ]
        text = iter([f"data: {json.dumps(chunk)}\n\n" for chunk in chunks])
        return HttpStreamResponse(status=200, headers={}, chunks=text)


class Got:
    """What a caller got, and what was sent."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []
        self.refused: str | None = None
        self.sent: list[Any] = []


def ask(
    entry: str,
    messages: list[Any],
    ids: tuple[Any, ...] = (),
    config: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> Got:
    server, got = Server(ids), Got()
    settings = {"transport": server, "stream_transport": server, **(config or {})}
    pending: Any = Prism.structured() if entry == "structured" else Prism.text()
    pending = pending.using(KEY, "m", settings).with_messages(messages)
    if options is not None:
        pending = pending.with_provider_options(options)
    try:
        if entry == "stream":
            for event in pending.as_stream():
                if isinstance(event, ToolCallEvent):
                    assert event.tool_call is not None
                    got.calls.append(event.tool_call)
        elif entry == "structured":
            steps = pending.with_schema(SCHEMA).as_structured().steps
            got.calls = [call for step in steps for call in step.tool_calls]
        else:
            got.calls = [call for step in pending.as_text().steps for call in step.tool_calls]
    except PrismError as error:
        got.refused = error.code
    if server.requests:
        body = server.requests[0].body
        assert body is not None
        got.sent = [pair for m in json.loads(body)["messages"] for pair in wire(m)]
    return got


def wire(message: dict[str, Any]) -> list[tuple[str, str, str]]:
    """The calls and results of one sent message, in order."""
    if message["role"] == "tool":
        return [("result", message["tool_call_id"], message["content"])]
    calls = message.get("tool_calls") or []
    return [("call", call["id"], call["function"]["arguments"]) for call in calls]


def step(name: str, *ids: str) -> list[Any]:
    """One step: its calls, then their results, each saying which it answers."""
    return [
        AssistantMessage("", [ToolCall(i, "lookup", {"q": f"{name}{i}"}) for i in ids]),
        ToolResultMessage([ToolResult(i, "lookup", {}, f"answers {name}{i}") for i in ids]),
    ]


def sent_step(name: str, *ids: str) -> list[tuple[str, str, str]]:
    return [
        *(("call", i, f'{{"q":"{name}{i}"}}') for i in ids),
        *(("result", i, f"answers {name}{i}") for i in ids),
    ]


Q = UserMessage("q")
REPEATED: list[Any] = [Q, *step("a", "0"), *step("b", "0"), *step("c", "0", "1"), Q]
SENT_REPEATED = [*sent_step("a", "0"), *sent_step("b", "0"), *sent_step("c", "0", "1")]


def numbers(calls: list[ToolCall]) -> list[Any]:
    return [call.decoded_arguments() for call in calls]


# -- on ------------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("place", PLACES)
def test_on_every_received_call_gets_an_id_of_its_own_and_its_result_goes_beside_it(
    place: Callable[..., None], entry: str
) -> None:
    place(**{NAME: True})
    first = ask(entry, [Q], ("0",))
    assert (first.refused, numbers(first.calls)) == (None, [{"n": 1}])
    one = first.calls[0]
    answered = ToolResultMessage([ToolResult(one.id, "lookup", {}, "one")])
    history = [Q, AssistantMessage("", [one]), answered]

    second = ask(entry, history, ("0", "1"))
    assert (second.refused, numbers(second.calls)) == (None, [{"n": 1}, {"n": 2}])
    two, three = second.calls
    ids = [one.id, two.id, three.id]
    assert len(set(ids)) == 3
    assert all(OWN_ID.fullmatch(own) for own in ids)

    results = [
        ToolResult(three.id, "lookup", {}, "three"),
        ToolResult(two.id, "lookup", {}, "two"),
    ]
    messages = [*history, AssistantMessage("", [two, three]), ToolResultMessage(results), Q]
    assert ask(entry, messages).sent == [
        ("call", one.id, '{"n":1}'),
        ("result", one.id, "one"),
        ("call", two.id, '{"n":1}'),
        ("call", three.id, '{"n":2}'),
        ("result", three.id, "three"),
        ("result", two.id, "two"),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_it_stays_on_when_a_call_names_another_url(entry: str) -> None:
    by_entry(**{NAME: True})
    got = ask(entry, [Q], ("0",), config={"url": "https://other.example.test/v1"})
    assert [bool(OWN_ID.fullmatch(call.id)) for call in got.calls] == [True]


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_two_calls_of_one_reply_under_one_id_are_refused(entry: str) -> None:
    by_entry(**{NAME: True})
    got = ask(entry, [Q], ("0", "1", "0"))
    assert (got.refused, got.calls) == ("duplicate_tool_call_id", [])


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_calls_with_no_id_are_each_given_one(entry: str) -> None:
    by_entry(**{NAME: True})
    got = ask(entry, [Q], (None, "", "0"))
    assert numbers(got.calls) == [{"n": 1}, {"n": 2}, {"n": 3}]
    assert len({call.id for call in got.calls}) == 3
    assert all(OWN_ID.fullmatch(call.id) for call in got.calls)


@pytest.mark.parametrize("entry", ENTRIES)
def test_on_a_new_id_is_no_id_of_the_reply_or_the_history(
    entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_entry(**{NAME: True})
    # The random source first repeats the history's id, then the one just given.
    drawn = iter([d * 32 for d in "01123"])
    monkeypatch.setattr("secrets.token_hex", lambda size: next(drawn))
    held = f"call_{'0' * 32}"
    got = ask(entry, [Q, *step("a", held), Q], ("", "visible"))
    assert [call.id for call in got.calls] == [f"call_{'1' * 32}", f"call_{'2' * 32}"]


# -- off -----------------------------------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("settings", OFF)
@pytest.mark.parametrize("place", PLACES)
def test_off_received_ids_are_kept_also_one_an_earlier_step_used(
    place: Callable[..., None], settings: dict[str, Any], entry: str
) -> None:
    place(**settings)
    got = ask(entry, [Q, *step("a", "0"), Q], ("0", "1"))
    assert (got.refused, [call.id for call in got.calls]) == (None, ["0", "1"])


@pytest.mark.parametrize("entry", ENTRIES)
def test_naming_the_setting_in_a_message_or_an_option_does_not_turn_it_on(entry: str) -> None:
    by_entry()
    forged = {NAME: True}
    call = {**ToolCall("0", "lookup", {"q": "a0"}).to_dict(), **forged}
    messages: list[Any] = [
        UserMessage("q", [], forged),
        AssistantMessage("", [ToolCall.from_dict(call)], forged),
        *step("a", "0")[1:],
        Q,
    ]
    got = ask(entry, messages, ("0", "1"), options=forged)
    assert (got.refused, [call.id for call in got.calls]) == (None, ["0", "1"])


@pytest.mark.parametrize("name", [NAME, NAME.upper(), f"OPENAI_{NAME.upper()}"])
def test_no_environment_variable_turns_it_on(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(name, "true")
    for place in (by_entry, by_factory):
        place()
        assert [call.id for call in ask("text", [Q], ("0",)).calls] == ["0"]


# -- stored conversations, either way ------------------------------------------


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
def test_an_id_repeated_in_different_steps_is_sent_with_each_result_in_its_own_step(
    on: bool, entry: str
) -> None:
    by_entry(**{NAME: on})
    got = ask(entry, REPEATED)
    assert (got.refused, got.sent) == (None, SENT_REPEATED)


@pytest.mark.parametrize("on", [False, True], ids=["off", "on"])
@pytest.mark.parametrize(
    ("messages", "ids"),
    [
        pytest.param(
            [Q, *step("a", "0"), step("b", "1")[0], step("a", "0")[1], Q],
            [("call", "0"), ("result", "0"), ("call", "1"), ("result", "0")],
            id="a-result-for-an-earlier-step",
        ),
        pytest.param(
            [Q, step("a", "0", "0")[0], step("a", "0")[1], Q],
            [("call", "0"), ("call", "0"), ("result", "0")],
            id="two-calls-of-one-step",
        ),
    ],
)
def test_a_step_that_does_not_pair_is_sent_as_it_is_stored(
    messages: list[Any], ids: list[tuple[str, str]], on: bool
) -> None:
    by_entry(**{NAME: on})
    got = ask("text", messages)
    assert (got.refused, [(kind, given) for kind, given, _ in got.sent]) == (None, ids)


# -- where it may be given -----------------------------------------------------


def refusal(run: Callable[[], Any]) -> str:
    with pytest.raises(ValueError) as caught:
        run()
    return str(caught.value)


NOT_BOOL: list[Any] = [None, 1, 0, "true", "", []]


@pytest.mark.parametrize("value", NOT_BOOL, ids=repr)
def test_anything_but_true_or_false_is_refused(value: Any) -> None:
    assert refusal(lambda: by_entry(**{NAME: value})) == VALUE
    chat: dict[str, Any] = {"api_format": "chat_completions", NAME: value}
    assert refusal(lambda: OpenAI(**chat)) == VALUE


@pytest.mark.parametrize("value", [True, False, None], ids=repr)
@pytest.mark.parametrize("key", ["openai", "anthropic", "mistral", KEY])
def test_the_config_of_a_call_may_not_name_it(key: str, value: Any) -> None:
    built: list[Any] = []

    def build(**config: Any) -> OpenAI:
        built.append(config)
        return OpenAI()

    register_provider(KEY, build, replace=True)
    # Refused before the url is looked at, and before any provider is built.
    config = {NAME: value, "url": "http://127.0.0.1/v1"}
    assert refusal(lambda: Prism.text().using(key, "m", config)) == PER_CALL
    assert built == []


def test_the_config_of_a_call_may_not_name_it_when_the_entry_sets_it() -> None:
    by_entry(**{NAME: True})
    assert refusal(lambda: Prism.text().using(KEY, "m", {NAME: True})) == PER_CALL


def test_on_in_the_responses_format_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_FORMAT", raising=False)
    on: dict[str, Any] = {NAME: True}
    assert refusal(lambda: by_entry(api_format="responses", **on)) == FORMAT
    assert refusal(lambda: OpenAI(**on)) == FORMAT
    assert refusal(lambda: OpenAI(api_format="responses", **on)) == FORMAT
    by_entry(**on)
    per_call = {"api_format": "responses"}
    assert refusal(lambda: Prism.text().using(KEY, "m", per_call)) == FORMAT


@pytest.mark.parametrize("value", [True, False, None], ids=repr)
@pytest.mark.parametrize("provider", [Anthropic, Mistral])
def test_a_provider_that_does_not_take_it_refuses_it(provider: Any, value: Any) -> None:
    assert refusal(lambda: provider(api_key="k", **{NAME: value})) == not_taken(provider.__name__)


def test_an_unknown_field_is_refused_naming_the_fields_there_are() -> None:
    assert refusal(lambda: by_entry(call_ids_restart=True)) == FIELDS


def test_no_refusal_holds_the_value_given() -> None:
    value = "kept-out-of-the-message"
    by_entry()
    texts = [
        refusal(lambda: by_entry(**{NAME: value})),
        refusal(lambda: by_entry(api_format="responses", **{NAME: value})),
        refusal(lambda: OpenAI(**{NAME: value})),  # type: ignore[arg-type]
        refusal(lambda: Prism.text().using(KEY, "m", {NAME: value})),
        refusal(lambda: Anthropic(api_key="k", **{NAME: value})),  # type: ignore[arg-type]
        refusal(lambda: Mistral(api_key="k", **{NAME: value})),  # type: ignore[arg-type]
    ]
    assert [text for text in texts if value in text] == []
