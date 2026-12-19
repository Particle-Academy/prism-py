"""Value objects, both directions.

The reference can write these and cannot read them back. Both halves live here,
so every row asserts the serialised bytes AND that rebuilding from them and
re-serialising returns the identical bytes.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from prism import (
    AssistantMessage,
    Meta,
    PrismError,
    ProviderTool,
    ProviderToolCall,
    SystemMessage,
    Text,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    Usage,
    UserMessage,
    canonical,
    message_from_dict,
)


def assert_roundtrips(subject: Any, expected: str) -> None:
    serialised = canonical.encode(subject.to_dict())
    assert serialised == expected

    rebuilt = type(subject).from_dict(subject.to_dict())
    assert canonical.encode(rebuilt.to_dict()) == expected


# -- user message -----------------------------------------------------------


def test_user_message_roundtrips() -> None:
    assert_roundtrips(
        UserMessage("Who are you?", additional_attributes={"turn": "1"}),
        '{"type":"user","content":"Who are you?",'
        '"additional_content":[{"text":"Who are you?"}],'
        '"additional_attributes":{"turn":"1"}}',
    )


def test_rebuilding_a_user_message_does_not_double_its_text() -> None:
    # The constructor appends a Text part built from content, so the stored
    # additional_content already contains it. Handing that list straight back
    # appends a SECOND copy and the message text doubles on every save-and-load
    # cycle — silently, with nothing but a growing conversation to show for it.
    message = UserMessage("Who are you?")

    for _ in range(5):
        message = UserMessage.from_dict(message.to_dict())

    assert message.text() == "Who are you?"
    assert len(message.additional_content) == 1


def test_a_user_message_with_extra_text_parts_roundtrips() -> None:
    message = UserMessage("world", [Text("hello ")])

    assert message.text() == "hello world"
    assert UserMessage.from_dict(message.to_dict()).text() == "hello world"


def test_the_constructor_does_not_mutate_the_callers_list() -> None:
    parts = [Text("a")]
    UserMessage("b", parts)

    assert parts == [Text("a")]


# -- assistant message ------------------------------------------------------


def test_assistant_message_with_tool_calls_roundtrips() -> None:
    assert_roundtrips(
        AssistantMessage(
            "Checking the weather.",
            [ToolCall("fc_1", "weather", {"city": "Paris"}, result_id="call_1")],
            {"reasoningSummaries": ["Consider the two cases."]},
        ),
        '{"type":"assistant","content":"Checking the weather.",'
        '"tool_calls":[{"id":"fc_1","name":"weather","arguments":{"city":"Paris"},'
        '"result_id":"call_1","reasoning_id":null,"reasoning_summary":null,'
        '"provider_item_id":"fc_1"}],'
        '"additional_content":{"reasoningSummaries":["Consider the two cases."]},'
        '"tool_approval_requests":[]}',
    )


def test_an_empty_assistant_message_roundtrips() -> None:
    assert_roundtrips(
        AssistantMessage("Done."),
        '{"type":"assistant","content":"Done.","tool_calls":[],'
        '"additional_content":{},"tool_approval_requests":[]}',
    )


# -- tool call --------------------------------------------------------------


def test_tool_call_keeps_string_arguments_as_a_string() -> None:
    # The arguments field is a union: providers stream it as a string and
    # callers build it as a mapping. Normalising either way changes what gets
    # re-sent.
    assert_roundtrips(
        ToolCall("fc_2", "weather", '{"city":"Paris"}', result_id="call_2"),
        '{"id":"fc_2","name":"weather","arguments":"{\\"city\\":\\"Paris\\"}",'
        '"result_id":"call_2","reasoning_id":null,"reasoning_summary":null,'
        '"provider_item_id":"fc_2"}',
    )


def test_tool_call_decodes_string_arguments_on_demand() -> None:
    assert ToolCall("fc", "t", '{"a":1}').decoded_arguments() == {"a": 1}


def test_tool_call_decodes_mapping_arguments_unchanged() -> None:
    assert ToolCall("fc", "t", {"a": 1}).decoded_arguments() == {"a": 1}


def test_empty_argument_text_decodes_to_no_arguments() -> None:
    assert ToolCall("fc", "t", "").decoded_arguments() == {}


@pytest.mark.parametrize(
    ("call", "item_id"),
    [
        (ToolCall("toolu_1", "t", {}), None),
        (ToolCall("call_1", "t", {}, result_id="call_1"), None),
        (ToolCall("fc_1", "t", {}, result_id="call_1"), "fc_1"),
        (ToolCall("call_1", "t", {}, result_id="call_1", provider_item_id="fc_9"), "fc_9"),
        (ToolCall("fc_1", "t", {}, result_id="call_1", provider_item_id=None), None),
    ],
    ids=["no-result-id", "id-is-result-id", "id-apart-from-result-id", "given", "given-none"],
)
def test_a_call_record_always_states_its_provider_item_id(
    call: ToolCall, item_id: str | None
) -> None:
    record = json.loads(canonical.encode(call.to_dict()))

    assert "provider_item_id" in record
    assert record["provider_item_id"] == item_id
    assert ToolCall.from_dict(record).to_dict() == record


@pytest.mark.parametrize(
    "record",
    [
        {"id": "c", "name": "t"},
        {"id": "c", "name": "t", "arguments": None},
        {"id": "c", "name": "t", "arguments": []},
        {"id": "c", "name": "t", "arguments": 0},
        {"id": "c", "name": "t", "arguments": "[]"},
        {"id": "c", "name": "t", "arguments": "null"},
    ],
    ids=["absent", "null", "list", "zero", "list-text", "null-text"],
)
def test_a_record_without_usable_arguments_reads_back_unusable(record: dict[str, Any]) -> None:
    call = ToolCall.from_dict(record)

    assert call.has_malformed_arguments() is True
    stored = call.to_dict()
    assert stored["arguments"] == "]"
    assert stored["arguments_malformed"] is True


@pytest.mark.parametrize("arguments", [{}, ""], ids=["empty-map", "empty-text"])
def test_a_host_built_call_with_no_arguments_is_usable(arguments: Any) -> None:
    call = ToolCall("c", "t", arguments)

    assert call.has_malformed_arguments() is False
    assert call.decoded_arguments() == {}
    assert "arguments_malformed" not in call.to_dict()


def test_zero_argument_text_is_no_object() -> None:
    assert ToolCall("fc", "t", "0").has_malformed_arguments()


def test_malformed_arguments_raise_with_a_code() -> None:
    with pytest.raises(PrismError) as raised:
        ToolCall("fc", "weather", '{"city": ').decoded_arguments()

    assert raised.value.code == "malformed_tool_call_arguments"


def test_raw_control_characters_inside_strings_are_recovered() -> None:
    # Some providers emit them unescaped; escaping in place beats stripping,
    # which would corrupt intentional newlines.
    assert ToolCall("fc", "t", '{"a":"x\ny"}').decoded_arguments() == {"a": "x\ny"}


def test_arguments_that_decode_to_a_non_object_are_refused() -> None:
    with pytest.raises(PrismError) as raised:
        ToolCall("fc", "t", "[1,2]").decoded_arguments()

    assert raised.value.code == "malformed_tool_call_arguments"


# -- usage ------------------------------------------------------------------


def test_usage_with_every_optional_field_unset_roundtrips() -> None:
    assert_roundtrips(
        Usage(11, 56),
        '{"prompt_tokens":11,"completion_tokens":56,"cache_write_input_tokens":null,'
        '"cache_read_input_tokens":null,"thought_tokens":null,"cost":null,'
        '"cache_write_5m_input_tokens":null,"cache_write_1h_input_tokens":null}',
    )


def test_usage_with_every_optional_field_set_roundtrips() -> None:
    assert_roundtrips(
        Usage(128, 12, 64, 896, 4, 0.00125),
        '{"prompt_tokens":128,"completion_tokens":12,"cache_write_input_tokens":64,'
        '"cache_read_input_tokens":896,"thought_tokens":4,"cost":0.00125,'
        '"cache_write_5m_input_tokens":null,"cache_write_1h_input_tokens":null}',
    )


# -- the rest ---------------------------------------------------------------


def test_system_message_roundtrips() -> None:
    assert_roundtrips(
        SystemMessage("You are terse."),
        '{"type":"system","content":"You are terse."}',
    )


def test_tool_result_message_roundtrips() -> None:
    assert_roundtrips(
        ToolResultMessage([ToolResult("fc_1", "weather", {"city": "Paris"}, "sunny", "call_1")]),
        '{"type":"tool_result","tool_results":[{"tool_call_id":"fc_1","tool_name":"weather",'
        '"args":{"city":"Paris"},"result":"sunny","tool_call_result_id":"call_1",'
        '"artifacts":[]}],"tool_approval_responses":[]}',
    )


def test_meta_with_no_service_tier_roundtrips() -> None:
    assert_roundtrips(
        Meta("resp_1", "gpt-4o"),
        '{"id":"resp_1","model":"gpt-4o","rate_limits":[],"service_tier":null}',
    )


def test_text_part_roundtrips() -> None:
    assert_roundtrips(Text("hi"), '{"text":"hi"}')


def test_provider_tool_roundtrips() -> None:
    assert_roundtrips(
        ProviderTool("web_search_preview", options={"depth": 2}),
        '{"type":"web_search_preview","name":null,"options":{"depth":2}}',
    )


def test_provider_tool_call_roundtrips() -> None:
    assert_roundtrips(
        ProviderToolCall("ws_1", "web_search_call", "completed", {"id": "ws_1"}),
        '{"id":"ws_1","type":"web_search_call","status":"completed","data":{"id":"ws_1"}}',
    )


# -- dispatch ---------------------------------------------------------------


@pytest.mark.parametrize(
    "subject",
    [
        UserMessage("hi"),
        AssistantMessage("hi"),
        SystemMessage("hi"),
        ToolResultMessage(),
    ],
)
def test_message_from_dict_rebuilds_the_right_class(subject: Any) -> None:
    rebuilt = message_from_dict(subject.to_dict())

    assert type(rebuilt) is type(subject)
    assert rebuilt.to_dict() == subject.to_dict()


def test_message_from_dict_refuses_an_unknown_type_with_a_code() -> None:
    with pytest.raises(PrismError) as raised:
        message_from_dict({"type": "nonesuch"})

    assert raised.value.code == "unknown_message_type"
