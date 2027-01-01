"""An OpenAI Responses answer may come in several text parts and in several messages."""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.stream_fakes import Transport, ev

from prism import FinishReason, Prism, PrismError
from prism.http import HttpRequest, HttpResponse
from prism.providers.openai.batch import parse_batch_results
from prism.providers.openai.request_body import build_request_body
from prism.schema import ObjectSchema, StringSchema
from prism.streaming.events import StreamEndEvent, TextDeltaEvent
from prism.value_objects.messages import UserMessage


def part(text: Any) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": []}


def message(*content: Any, **more: Any) -> dict[str, Any]:
    base = {"type": "message", "status": "completed", "role": "assistant"}
    return {**base, "content": list(content), **more}


def final(*texts: str) -> dict[str, Any]:
    return message(*map(part, texts), phase="final_answer")


def commentary(text: str) -> dict[str, Any]:
    return message(part(text), phase="commentary")


def other(*content: Any) -> dict[str, Any]:
    return {"type": "a_new_kind", "status": "completed", "content": list(content)}


def answering(output: list[Any], **more: Any) -> dict[str, Any]:
    usage = {"input_tokens": 1, "output_tokens": 1}
    body = {"id": "r1", "model": "m", "status": "completed", "output": output, "usage": usage}

    class Whole:
        def send(self, request: HttpRequest) -> HttpResponse:
            return HttpResponse(status=200, headers={}, body=json.dumps({**body, **more}).encode())

    return {"api_key": "sk-test", "transport": Whole()}


def ask(output: list[Any], **more: Any) -> Any:
    config = answering(output, **more)
    return Prism.text().using("openai", "gpt-4o", config).with_prompt("Hi").as_text()


REASONING = {"type": "reasoning", "id": "rs_1", "summary": []}
ONE_TWO = (part("One. "), part("Two."))


@pytest.mark.parametrize(
    ("output", "text"),
    [
        pytest.param(
            [message(part("One. "), part("Two. "), part("Three."))],
            "One. Two. Three.",
            id="every part of the message",
        ),
        pytest.param(
            [message(part("One. ")), message(part("Two."))],
            "One. Two.",
            id="every message when none says its phase",
        ),
        pytest.param(
            [commentary("Let me look."), final("One. ", "Two.")],
            "One. Two.",
            id="the final answer without the commentary",
        ),
        pytest.param(
            [final("One. "), commentary("More to come."), final("Two.")],
            "One. Two.",
            id="every message of the final answer",
        ),
        pytest.param(
            [final("One."), commentary("Done.")],
            "One.",
            id="the final answer in front of commentary",
        ),
        pytest.param(
            [commentary("One. "), commentary("Two.")],
            "One. Two.",
            id="commentary when there is nothing else",
        ),
        pytest.param(
            [REASONING, message(*ONE_TWO)], "One. Two.", id="the message behind a reasoning item"
        ),
        pytest.param(
            [message(*ONE_TWO), other(part("no"))],
            "One. Two.",
            id="the message in front of another item",
        ),
        pytest.param(
            [other(part("no")), other(*ONE_TWO)],
            "One. Two.",
            id="the last item when there is no message",
        ),
        pytest.param(
            [
                message(
                    ONE_TWO[0], {"type": "a_new_part", "text": "no"}, part(None), "no", ONE_TWO[1]
                )
            ],
            "One. Two.",
            id="only parts that are text",
        ),
    ],
)
def test_the_text_of_an_answer(output: list[Any], text: str) -> None:
    assert ask(output).text == text


@pytest.mark.parametrize(
    "output",
    [
        pytest.param([message(*ONE_TWO)], id="every part of the message"),
        pytest.param(
            [commentary("Let me look."), final("One. ", "Two."), commentary("Done.")],
            id="the final answer without the commentary",
        ),
        pytest.param(
            [final("Wait."), final("One. ", "Two.")], id="the last message of the final answer"
        ),
        pytest.param(
            [message(part("Let me look.")), message(*ONE_TWO)],
            id="the last message when none says its phase",
        ),
    ],
)
def test_the_text_of_a_batch_result(output: list[Any]) -> None:
    line = json.dumps({"custom_id": "a", "response": {"body": {"output": output}}})

    assert [item.text for item in parse_batch_results(line)] == ["One. Two."]


def item(kind: str, **more: Any) -> dict[str, Any]:
    return {"type": kind, "id": "x_1", "status": "completed", **more}


def ending(output: list[Any], **more: Any) -> str:
    try:
        response = ask(output, **more)
    except PrismError as error:
        return error.code
    return f"{response.finish_reason.value}: {response.text}"


@pytest.mark.parametrize(
    "kind",
    [
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "mcp_call",
    ],
)
def test_a_reply_that_ends_with_a_tool_openai_ran_is_finished(kind: str) -> None:
    assert ending([message(part("One.")), item(kind)]) == "stop: One."
    assert ending([item(kind)]) == "stop: "


CALL = {"call_id": "call_1", "name": "lookup", "arguments": "{}"}


@pytest.mark.parametrize(
    "kind",
    ["function_call", "computer_call", "custom_tool_call", "local_shell_call", "a_new_call"],
)
def test_a_reply_that_ends_with_a_call_the_app_has_to_run_is_refused(kind: str) -> None:
    assert ending([message(part("One.")), item(kind, **CALL)]) == "tool_loop_not_supported"


@pytest.mark.parametrize(
    "kind",
    [
        "function_call",
        "computer_call",
        "custom_tool_call",
        "local_shell_call",
        "apply_patch_call",
        "a_new_call",
        "mcp_approval_request",
    ],
)
def test_a_call_in_front_of_a_tool_openai_ran_still_has_to_be_run(kind: str) -> None:
    call, search = item(kind, **CALL), {**item("web_search_call"), "id": "ws_1"}

    assert ending([call, search]) == "tool_loop_not_supported"
    assert ending([call, message(part("One.")), search]) == "tool_loop_not_supported"


def test_a_tool_openai_ran_does_not_finish_a_response_that_failed() -> None:
    output = [message(part("One.")), item("web_search_call")]

    assert ending(output, status="failed") == "error: One."


def test_several_tools_openai_ran_leave_nothing_to_run() -> None:
    assert ending([item("mcp_call"), {**item("web_search_call"), "id": "ws_1"}]) == "stop: "


def test_the_text_beside_a_refusal() -> None:
    response = ask([message(ONE_TWO[0], {"type": "refusal", "refusal": "No."}, ONE_TWO[1])])

    assert response.text == "One. Two."
    assert response.finish_reason is FinishReason.REFUSAL


def test_the_text_of_a_response_that_a_filter_cut_off() -> None:
    response = ask(
        [message(*ONE_TWO, status="incomplete")],
        status="incomplete",
        incomplete_details={"reason": "content_filter"},
    )

    assert response.text == "One. Two."
    assert response.finish_reason is FinishReason.CONTENT_FILTER


def test_two_messages_and_half_a_call_that_a_filter_cut_off_give_both_texts_and_no_call() -> None:
    half = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup"}
    response = ask(
        [message(part("first")), message(part("ok")), {**half, "arguments": '{"q":'}],
        status="incomplete",
        incomplete_details={"reason": "content_filter"},
    )

    assert response.text == "firstok"
    assert response.tool_calls == []
    assert response.finish_reason is FinishReason.CONTENT_FILTER


@pytest.mark.parametrize(
    "output",
    [
        pytest.param([message(part('{"name":'), part('"Ada"}'))], id="every part of the message"),
        pytest.param(
            [final('{"name":', '"Ada"}'), commentary("Done.")],
            id="the final answer, not the commentary behind it",
        ),
        pytest.param(
            [final('{"name":"Bob"}'), final('{"name":"Ada"}')],
            id="the last message of the final answer",
        ),
        pytest.param(
            [message(part('{"name":"Bob"}')), message(part('{"name":"Ada"}'))],
            id="the last message when none says its phase",
        ),
    ],
)
def test_what_a_structured_answer_is_read_from(output: list[Any]) -> None:
    response = (
        Prism.structured()
        .using("openai", "gpt-4o", answering(output))
        .with_schema(
            ObjectSchema("person", "A person", (StringSchema("name", "A name"),), ("name",))
        )
        .with_prompt("Who?")
        .as_structured()
    )

    assert response.text == '{"name":"Ada"}'
    assert response.structured == {"name": "Ada"}


def streaming(payloads: list[dict[str, Any]], output: list[Any]) -> list[Any]:
    usage = {"input_tokens": 1, "output_tokens": 1}
    done = {"status": "completed", "output": output, "usage": usage}
    sent = [
        {"type": "response.created", "response": {"model": "m"}},
        *payloads,
        {"type": "response.completed", "response": done},
    ]
    config = {"api_key": "sk-test", "stream_transport": Transport([ev(one) for one in sent])}
    return list(Prism.text().using("openai", "gpt-4o", config).with_prompt("Hi").as_stream())


def test_a_streamed_answer_gives_the_text_of_every_part() -> None:
    payloads = []
    for index, text in enumerate(("One. ", "Two.")):
        place = {"item_id": "msg_1", "output_index": 0, "content_index": index}
        payloads.append({"type": "response.output_text.delta", "delta": text, **place})
        payloads.append({"type": "response.output_text.done", "text": text, **place})
    events = streaming(payloads, [message(*ONE_TWO, id="msg_1")])

    texts = [event.delta for event in events if isinstance(event, TextDeltaEvent)]
    assert "".join(texts) == "One. Two."
    assert isinstance(events[-1], StreamEndEvent)


def test_a_stream_starts_a_text_for_a_message_only_under_the_id_its_text_has() -> None:
    items = [
        {**REASONING, "status": "completed"},
        {**item("web_search_call"), "id": "ws_1"},
        message(part("One."), id="msg_1"),
        {**item("function_call", **CALL), "id": "fc_1"},
    ]
    payloads: list[dict[str, Any]] = []
    for index, one in enumerate(items):
        payloads.append({"type": "response.output_item.added", "output_index": index, "item": one})
        if one["type"] == "message":
            place = {"item_id": "msg_1", "output_index": index, "content_index": 0}
            payloads.append({"type": "response.output_text.delta", "delta": "One.", **place})
        payloads.append({"type": "response.output_item.done", "output_index": index, "item": one})

    got = [
        (event.type().value, getattr(event, "message_id", None))
        for event in streaming(payloads, items)
    ]
    assert got == [
        ("stream_start", None),
        ("text_start", "msg_1"),
        ("text_delta", "msg_1"),
        ("tool_call", "fc_1"),
        ("stream_end", None),
    ]


ALL_PHASES = [commentary("Let me look."), final("One. ", "Two."), commentary("Done.")]


def stream_end(output: list[Any]) -> dict[str, Any]:
    response = {"status": "completed", "output": output}
    chunks = [ev({"type": "response.completed", "response": response})]
    config = {"api_key": "sk-test", "stream_transport": Transport(chunks)}
    request = Prism.text().using("openai", "gpt-4o", config).with_prompt("Hi")
    return list(request.as_stream())[-1].to_dict()


def test_the_phase_is_that_of_the_last_message_on_response_step_and_message() -> None:
    response = ask(ALL_PHASES)

    for one in (response, response.steps[0], response.messages[-1]):
        assert one.additional_content["phase"] == "commentary"
        assert one.additional_content["output_items"] == ALL_PHASES
    assert list(response.additional_content) == ["reasoningSummaries", "output_items", "phase"]
    assert response.to_dict()["additional_content"]["phase"] == "commentary"


def test_the_phase_stands_in_front_of_the_words_of_a_refusal() -> None:
    response = ask([message({"type": "refusal", "refusal": "No."}, phase="final_answer")])

    assert list(response.additional_content)[-3:] == ["output_items", "phase", "refusal"]


@pytest.mark.parametrize("more", [{}, {"phase": None}, {"phase": 1}])
def test_no_phase_when_the_last_message_says_none(more: dict[str, Any]) -> None:
    output = [final("One."), message(part("Two."), **more)]

    assert "phase" not in ask(output).additional_content
    assert "phase" not in stream_end(output)


def test_the_phase_is_given_at_the_end_of_a_stream() -> None:
    assert stream_end(ALL_PHASES)["phase"] == "commentary"


def test_the_phase_is_sent_back_with_each_message_in_the_next_turn_and_only_there() -> None:
    messages = [*ask(ALL_PHASES).messages, UserMessage("More")]
    request = Prism.text().using("openai", "gpt-4o", {"api_key": "sk-test"}).with_messages(messages)
    body = build_request_body(request.to_request())

    assert body["input"][1:-1] == ALL_PHASES
    assert "phase" not in body


def test_a_streamed_refusal_keeps_the_phase_at_the_end_of_the_stream() -> None:
    refusal = {"type": "refusal", "refusal": "No."}
    output = [commentary("One."), message(refusal, id="msg_2", phase="final_answer")]
    at = {"item_id": "msg_2", "output_index": 1, "content_index": 0}
    sent = [
        {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "One."},
        {"type": "response.refusal.delta", "delta": "No.", **at},
        {"type": "response.refusal.done", "refusal": "No.", **at},
        {"type": "response.completed", "response": {"status": "completed", "output": output}},
    ]
    config = {"api_key": "sk-test", "stream_transport": Transport([ev(one) for one in sent])}
    request = Prism.text().using("openai", "gpt-4o", config).with_prompt("Hi")
    end = list(request.as_stream())[-1]

    assert isinstance(end, StreamEndEvent)
    assert end.finish_reason is FinishReason.REFUSAL
    assert end.additional_content == {"phase": "final_answer", "refusal": "No."}
