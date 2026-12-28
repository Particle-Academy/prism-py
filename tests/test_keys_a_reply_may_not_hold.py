"""A provider step holds only keys that can be read one way.

A key that reads like a missing field would lose what it holds, so the reply is
refused before its call is handed over. A key outside printable ASCII is refused
wherever the provider writes the keys, and never inside what a field holds.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.replay_wire import ENTRIES, send, wire_messages
from tests.reply_fakes import answer, events, streamed, whole
from tests.responses_stream import function_call
from tests.stream_fakes import ROUTES, ev

from prism import AssistantMessage, PrismError, UserMessage
from prism.value_objects.messages import Message

REFUSED = "unreplayable_stored_content"
ARGUMENTS = {"gr\u00f6\u00dfe": 1, "ID": 2, "Type": ["x"]}
FORMS = ("whole", "stream")
Change = Callable[[dict[str, Any]], dict[str, Any]]


def reply(route: str, form: str) -> Any:
    """A reply with one call of ``ARGUMENTS``, as plain values."""
    text = json.dumps(ARGUMENTS)
    if route == "openai":
        item = function_call("fc_1", "call_1", arguments=text)
        body = {"id": "r1", "model": "m", "status": "completed", "output": [item]}
        done = {"type": "response.output_item.done", "item": item}
        return body if form == "whole" else [done, {"type": "response.completed", "response": body}]
    claude = route == "anthropic"
    if form == "whole":
        given = ARGUMENTS if claude else text
        return whole(route, [("c_1", given)], "end_turn" if claude else "stop")
    chunks = streamed(route, [("c_1", text)], "tool_use" if claude else "tool_calls")
    return [json.loads(chunk[6:]) for chunk in chunks if "[DONE]" not in chunk]


def with_keys(value: Any, change: Change) -> Any:
    """The value with ``change`` made to each object, but not to the arguments or an empty input."""
    if isinstance(value, list):
        return [with_keys(each, change) for each in value]
    if not isinstance(value, dict) or value in ({}, ARGUMENTS):
        return value
    return change({key: with_keys(held, change) for key, held in value.items()})


def outcome(route: str, form: str, got: Any) -> tuple[list[Any], Any]:
    """The arguments of each call handed over, and the code of the refusal."""
    if form == "whole":
        try:
            response = answer(route, got)
        except PrismError as error:
            return [], error.code
        return [call.decoded_arguments() for call in response.tool_calls], None
    end = ["data: [DONE]\n\n"] if route in ("chat_completions", "mistral") else []
    seen = events(route, [*map(ev, got), *end])
    refused = next((event[1] for event in seen if event[0] in ("raised", "error")), None)
    return [event[2] for event in seen if event[0] == "call"], refused


def field_of_the_arguments(route: str, form: str) -> str:
    if route != "anthropic":
        return "arguments"
    return "input" if form == "whole" else "partial_json"


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize(
    "written",
    [str.capitalize, str.upper, lambda name: f"{name} ", lambda name: f"{name[:3]}-{name[3:]}"],
    ids=["capital", "upper-case", "space", "hyphen"],
)
def test_arguments_under_a_key_that_only_reads_like_their_field(
    route: str, form: str, written: Callable[[str], str]
) -> None:
    field = field_of_the_arguments(route, form)

    def rename(keys: dict[str, Any]) -> dict[str, Any]:
        return {written(key) if key == field else key: held for key, held in keys.items()}

    assert outcome(route, form, with_keys(reply(route, form), rename)) == ([], REFUSED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form", FORMS)
def test_a_key_outside_ascii_beside_the_arguments(route: str, form: str) -> None:
    field = field_of_the_arguments(route, form)

    def add(keys: dict[str, Any]) -> dict[str, Any]:
        return {**keys, "gr\u00f6\u00dfe": 1} if field in keys else keys

    assert outcome(route, form, with_keys(reply(route, form), add)) == ([], REFUSED)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form", FORMS)
def test_control_a_key_nobody_knows_and_any_key_inside_the_arguments(route: str, form: str) -> None:
    def add(keys: dict[str, Any]) -> dict[str, Any]:
        return {**keys, "x_new_field": {"\u00e4": 1}}

    assert outcome(route, form, with_keys(reply(route, form), add)) == ([ARGUMENTS], None)


@pytest.mark.parametrize("kind", [["tool_use"], {"is": "tool_use"}], ids=["list", "object"])
def test_a_type_that_is_not_a_text(kind: Any) -> None:
    body = reply("anthropic", "whole")
    body["content"][0]["type"] = kind
    assert outcome("anthropic", "whole", body) == ([], REFUSED)


def stored(route: str, more: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
    """A chat with a stored provider item that holds free data, and that item."""
    if route == "anthropic":
        run = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search"}
        item = {**run, "input": ARGUMENTS, **more}
        done = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
        kept = {"content_blocks": [item, done]}
    else:
        part = {"type": "output_text", "text": "t", "annotations": [ARGUMENTS]}
        said = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed"}
        item = {**said, "content": [part], **more}
        kept = {"output_items": [item]}
    return [UserMessage("q"), AssistantMessage("t", [], kept), UserMessage("e")], item


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("route", ["anthropic", "openai"])
def test_stored_content(route: str, entry: str) -> None:
    messages, _ = stored(route, {"gr\u00f6\u00dfe": 1})
    refused = send(route, messages, entry=entry)
    assert (refused.refused, refused.requests) == (REFUSED, 0)
    messages, item = stored(route, {})
    control = send(route, messages, entry=entry)
    assert control.refused is None and control.body is not None, control.refused
    sent = wire_messages(route, control.body)
    assert item in (sent if route == "openai" else sent[1]["content"])
