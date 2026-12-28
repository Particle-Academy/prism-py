"""An error about content that cannot be read does not carry that content.

Python keeps the error that was being handled on the one raised in its place,
and a decoder's error holds the whole text it was given.

Assertions read only the error an app gets.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import answer, whole

from prism import Prism, PrismError, ToolCall
from prism.value_objects.media_file import Document

PRIVATE = "private-words"


def held_by(error: BaseException) -> list[BaseException | None]:
    return [error.__cause__, error.__context__]


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"q":"private-words"', id="cut-off"),
        pytest.param("[" * 100_000 + PRIVATE, id="nested-too-deep"),
        pytest.param({"q": PRIVATE, "deep": None}, id="contains-itself"),
    ],
)
def test_unusable_arguments_are_not_on_the_error(arguments: Any) -> None:
    if isinstance(arguments, dict):
        arguments["deep"] = arguments
    with pytest.raises(PrismError) as raised:
        ToolCall("c", "lookup", arguments).decoded_arguments()
    assert raised.value.code == "malformed_tool_call_arguments"
    assert held_by(raised.value) == [None, None]
    assert PRIVATE not in str(raised.value)


def test_nor_those_of_a_call_a_provider_sent() -> None:
    reply = whole("chat_completions", [("call00001", '{"q":"private-words"')], "stop")
    [call] = answer("chat_completions", reply).tool_calls
    with pytest.raises(PrismError) as raised:
        call.decoded_arguments()
    assert held_by(raised.value) == [None, None]


def test_a_text_document_that_is_not_text_is_not_on_the_error() -> None:
    document = Document.from_raw_content(PRIVATE.encode() + b"\xff", "text/plain")
    sent: list[Any] = []

    class Transport:
        def send(self, request: Any) -> Any:
            sent.append(request)
            raise AssertionError("a request was sent")

    config = {"api_key": "k", "transport": Transport()}
    pending = Prism.text().using("anthropic", "m", config).with_prompt("p", [document])
    with pytest.raises(PrismError) as raised:
        pending.as_text()
    assert (raised.value.code, sent) == ("unsupported_media", [])
    assert held_by(raised.value) == [None, None]
    assert PRIVATE not in str(raised.value)
    # The place of the fault is still named.
    assert "position 13" in str(raised.value)
