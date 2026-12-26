"""A reply brings a call under an id the conversation already holds.

Where the next request could not carry both calls, the reply is refused before
its call is handed over, so no tool has run. Where it can, nothing changes.

Assertions read only what was refused, which tools ran, and the calls and
results of the next request.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import pytest
from tests.replay_wire import send
from tests.two_replies import Seen, converse, first_call, result_of

from prism import (
    AssistantMessage,
    PrismError,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
    parse_text_response,
)
from prism.text.request import Request
from prism.value_objects.media_file import Image
from prism.value_objects.messages import Message

REFUSED = Seen(refused=["reply duplicate_tool_call_id"])
FIRST = [("first", "call00001"), ("first done", "call00001")]

#: route, how it arrives, whether the first call has its result, the new item id and call id.
COULD_NOT_BE_SENT = [
    ("chat", "whole", False, "", "call00001"),
    ("chat", "stream", False, "", "call00001"),
    ("mistral", "whole", False, "", "call00001"),
    ("mistral", "stream", False, "", "call00001"),
    ("anthropic", "whole", False, "", "call00001"),
    ("anthropic", "stream", False, "", "call00001"),
    ("responses", "whole", False, "fc_00002", "call00001"),
    ("responses", "whole", False, "fc_00001", "call00002"),
    ("responses", "stream", False, "fc_00002", "call00001"),
    # On Responses also an id of an earlier call that is done.
    ("responses", "whole", True, "fc_00002", "call00001"),
    ("responses", "whole", True, "fc_00001", "call00002"),
    ("responses", "stream", True, "fc_00002", "call00001"),
]
CAN_BE_SENT = [
    ("anthropic", "whole", True, "", "call00001"),
    ("anthropic", "stream", True, "", "call00001"),
    ("chat", "whole", True, "", "call00001"),
    ("chat", "stream", True, "", "call00001"),
    ("mistral", "whole", True, "", "call00001"),
    ("mistral", "stream", True, "", "call00001"),
    # A streamed call keeps no item id, so only its call_id can repeat.
    ("responses", "stream", True, "fc_00001", "call00002"),
    ("chat", "whole", True, "", "call00002"),
    ("chat", "stream", True, "", "call00002"),
    ("mistral", "whole", True, "", "call00002"),
    ("mistral", "stream", True, "", "call00002"),
    ("anthropic", "whole", True, "", "call00002"),
    ("anthropic", "stream", True, "", "call00002"),
    ("responses", "whole", True, "fc_00002", "call00002"),
    ("responses", "stream", True, "fc_00002", "call00002"),
]


def held(route: str, form: str, answered: bool) -> list[Message]:
    call = first_call(route, form)
    then: Message = result_of(call) if answered else UserMessage("more")
    return [UserMessage("p"), AssistantMessage("", [call]), then]


@pytest.mark.parametrize(("route", "form", "answered", "item_id", "call_id"), COULD_NOT_BE_SENT)
def test_a_call_that_could_not_be_sent_back_is_not_handed_over(
    route: str, form: str, answered: bool, item_id: str, call_id: str
) -> None:
    seen = converse(route, form, held(route, form, answered), item_id, call_id)
    assert seen == REFUSED, seen


@pytest.mark.parametrize(("route", "form", "answered", "item_id", "call_id"), CAN_BE_SENT)
def test_any_other_call_is_handed_over_and_sent_back(
    route: str, form: str, answered: bool, item_id: str, call_id: str
) -> None:
    seen = converse(route, form, held(route, form, answered), item_id, call_id)
    sent = [*FIRST, ("second", call_id), ("second done", call_id)]
    assert seen == Seen(refused=[], ran=["second"], sent=sent), seen


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("answered", [True, False])
def test_a_server_said_to_number_each_reply_afresh_is_never_refused(
    form: str, answered: bool
) -> None:
    history = held("chat-restart", form, answered)
    seen = converse("chat-restart", form, history, "", "call00001")
    assert (seen.refused, seen.ran) == ([], ["second"]), seen
    assert seen.sent is not None
    new_id = seen.sent[-1][1]
    assert new_id != "call00001"
    first = FIRST if answered else FIRST[:1]
    assert seen.sent == [*first, ("second", new_id), ("second done", new_id)], seen


# ---------------------------------------------------------------------------
# A request that continues a stored response and answers a call the server holds
# ---------------------------------------------------------------------------

STORED = {"previous_response_id": "resp_0"}


def result_alone(call: ToolCall) -> ToolResultMessage:
    """A result sent without its call names the call's ``call_id``, as the README says."""
    call_id = call.id if call.result_id is None else call.result_id
    return ToolResultMessage([ToolResult(call.id, call.name, {}, f"{call.name} done", call_id)])


@pytest.mark.parametrize(
    ("form", "item_id", "call_id"),
    [
        ("whole", "fc_00002", "call00001"),
        ("whole", "fc_00001", "call00002"),
        ("stream", "fc_00002", "call00001"),
    ],
)
def test_a_call_under_an_id_that_request_answers_is_not_handed_over(
    form: str, item_id: str, call_id: str
) -> None:
    history: list[Message] = [result_alone(first_call("responses", form))]
    seen = converse("responses", form, history, item_id, call_id, STORED)
    assert seen == REFUSED, seen


@pytest.mark.parametrize("before", ["whole", "stream"])
@pytest.mark.parametrize(
    ("now", "item_id", "call_id", "refused"),
    [
        # Either form of the reply, under the id each form of the earlier call gave it.
        ("whole", "fc_00002", "call00001", True),
        ("whole", "call00001", "call00002", True),
        ("stream", "fc_00002", "call00001", True),
        ("stream", "call00001", "call00002", False),
        ("whole", "fc_00002", "call00002", False),
        ("stream", "fc_00002", "call00002", False),
    ],
)
def test_an_id_counts_however_the_two_replies_arrive(
    before: str, now: str, item_id: str, call_id: str, refused: bool
) -> None:
    seen = converse("responses", now, held("responses", before, True), item_id, call_id)
    assert (seen.ran == []) is refused and (seen == REFUSED) is refused, seen


@pytest.mark.parametrize("form", ["whole", "stream"])
def test_that_result_is_never_the_answer_to_the_new_call(form: str) -> None:
    """The new call is still open: another one under its id is refused, and it is
    not sent without arguments when its own cannot be read."""
    alone = result_alone(first_call("responses", form))
    again = ToolCall("fc_00002", "second", {"q": "b"}, "call00001")
    history: list[Message] = [alone, AssistantMessage("", [again]), UserMessage("more")]
    seen = converse("responses", form, history, "fc_00003", "call00001", STORED)
    assert seen.ran == [] and seen.refused != [], seen
    unreadable = ToolCall("fc_00002", "second", '{"q":', "call00001")
    chat: list[Message] = [alone, AssistantMessage("", [unreadable]), UserMessage("more")]
    outcome = send("openai", chat, provider_options=STORED)
    assert (outcome.refused, outcome.requests) == ("malformed_tool_call_arguments", 0)


@pytest.mark.parametrize("form", ["whole", "stream"])
def test_without_the_stored_response_such_a_result_is_refused(form: str) -> None:
    alone = result_alone(first_call("responses", form))
    again = ToolCall("fc_00002", "second", {"q": "b"}, "call00001")
    for chat in ([alone], [alone, AssistantMessage("", [again]), result_of(again)]):
        assert send("openai", chat).refused == "unresolved_tool_result"


@pytest.mark.parametrize("form", ["whole", "stream"])
def test_a_call_under_another_id_is_sent_back_after_it(form: str) -> None:
    history: list[Message] = [result_alone(first_call("responses", form))]
    seen = converse("responses", form, history, "fc_00002", "call00002", STORED)
    sent = [("first done", "call00001"), ("second", "call00002"), ("second done", "call00002")]
    assert seen == Seen(refused=[], ran=["second"], sent=sent), seen


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize("form", ["whole", "stream"])
def test_a_call_under_the_id_of_a_call_that_request_holds_is_not_handed_over(
    form: str, answered: bool
) -> None:
    history = held("responses", form, answered)
    seen = converse("responses", form, history, "fc_00002", "call00001", STORED)
    assert seen == REFUSED, seen


@pytest.mark.parametrize("form", ["whole", "stream"])
def test_a_call_under_another_id_than_the_call_that_request_holds_is_sent_back(form: str) -> None:
    history = held("responses", form, True)
    seen = converse("responses", form, history, "fc_00002", "call00002", STORED)
    sent = [*FIRST, ("second", "call00002"), ("second done", "call00002")]
    assert seen == Seen(refused=[], ran=["second"], sent=sent), seen


@pytest.mark.parametrize("form", ["whole", "stream"])
def test_the_new_result_alone_goes_out_under_the_new_responses_id(form: str) -> None:
    again = ToolCall("fc_00002", "second", {"q": "b"}, "call00001")
    new = {"previous_response_id": "resp_1"}
    alone = send("openai", [result_of(again)], provider_options=new)
    assert alone.body is not None and [item["call_id"] for item in alone.body["input"]] == [
        "call00001"
    ]


# ---------------------------------------------------------------------------
# What the check costs, and what it leaves alone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("route", ["anthropic", "responses", "chat", "mistral"])
def test_an_attachment_is_read_for_the_request_and_not_again_for_the_reply(
    route: str, form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []
    encoded = Image.base64

    def counting(self: Image) -> str | None:
        read.append("read")
        return encoded(self)

    image = Image.from_raw_content(b"png", "image/png")
    history: list[Message] = [UserMessage("p", [image])]
    monkeypatch.setattr(Image, "base64", counting)
    name = {"responses": "openai", "chat": "chat_completions"}.get(route, route)
    assert send(name, history).refused is None
    for_one_request, read[:] = len(read), []
    assert for_one_request > 0
    seen = converse(route, form, history, "fc_00002", "call00002")
    # Two requests went out: the one the reply answers, and the one after it.
    assert (seen.ran, len(read)) == (["second"], 2 * for_one_request)


@pytest.mark.parametrize("length", [10, 40])
@pytest.mark.parametrize("route", ["anthropic", "responses", "chat", "mistral"])
def test_a_reply_maps_the_earlier_calls_once_more_however_long_the_conversation(
    route: str, length: int
) -> None:
    mapped: list[str] = []

    class Counted(ToolCall):
        def decoded_arguments(self) -> dict[str, Any]:
            mapped.append(self.id)
            return super().decoded_arguments()

    history: list[Message] = [UserMessage("p")]
    for n in range(length):
        call = Counted(f"early{n:04d}", "first", {"q": "a"})
        history += [AssistantMessage("", [call]), result_of(call)]
    name = {"responses": "openai", "chat": "chat_completions"}.get(route, route)
    assert send(name, history).refused is None
    for_one_request, mapped[:] = len(mapped), []
    assert for_one_request >= length
    seen = converse(route, "stream", history, "fc_00002", "call00002")
    # Two requests, and one check of each reply. On Responses the second reply repeats
    # an id, and is refused before that check.
    times = 3 if route == "responses" else 4
    assert (seen.ran, len(mapped)) == (["second"], times * for_one_request)


def test_a_reply_read_beside_a_conversation_that_cannot_be_sent_is_refused() -> None:
    """An app that reads a stored reply itself gets the refusal of the messages beside it.

    A request made of them is refused in the same way, before it is sent.
    """
    unreadable = AssistantMessage("", [ToolCall("call00001", "first", '{"q":')])
    messages: list[Message] = [UserMessage("p"), unreadable, UserMessage("more")]
    assert send("openai", messages).refused == "malformed_tool_call_arguments"
    words = {"type": "output_text", "text": "a", "annotations": []}
    call = {"type": "function_call", "id": "fc_00002", "call_id": "call00002", "name": "second"}
    body = {
        "id": "r",
        "model": "m",
        "status": "completed",
        "output": [
            {**call, "arguments": "{}", "status": "completed"},
            {"type": "message", "status": "completed", "content": [words]},
        ],
    }
    with pytest.raises(PrismError) as refused:
        parse_text_response(Request(model="m", messages=messages), body)
    assert refused.value.code == "malformed_tool_call_arguments"


# ---------------------------------------------------------------------------
# On arrival as in the next request, whatever the conversation holds
# ---------------------------------------------------------------------------

#: What a new call may be named, worked out from the rule by hand. The key: whether
#: each earlier call has its result. The value: for the id of each earlier call in turn,
#: then for a new id, "y" where the call is handed over and "n" where it is refused.
#: The id of a call that still waits for its result is taken.
TAKEN_WHILE_IT_WAITS = {
    (True,): "yy",
    (False,): "ny",
    (True, True): "yyy",
    (True, False): "yny",
    (False, True): "nyy",
    (False, False): "nny",
}
#: On Responses an id is never free again.
TAKEN_FOR_GOOD = {each: "n" * len(each) + "y" for each in TAKEN_WHILE_IT_WAITS}


def cases() -> list[Any]:
    """Each way a reply arrives, with each new id. A whole Responses call has two ids,
    and is handed over only where both are new."""
    found = []
    for route in ("anthropic", "responses", "chat", "mistral"):
        rule = TAKEN_FOR_GOOD if route == "responses" else TAKEN_WHILE_IT_WAITS
        for form, (answered, calls) in product(("whole", "stream"), rule.items()):
            items = calls if (route, form) == ("responses", "whole") else "y"
            for (item, free), (call, too) in product(enumerate(items, 1), enumerate(calls, 1)):
                number = item if len(items) > 1 else len(calls)
                way = (route, form, answered, number, call, free == too == "y")
                found.append(pytest.param(*way, id="-".join(map(str, way))))
    return found


@pytest.mark.parametrize(("route", "form", "answered", "item", "call", "given"), cases())
def test_a_new_call_beside_up_to_two_earlier_ones(
    route: str, form: str, answered: tuple[bool, ...], item: int, call: int, given: bool
) -> None:
    """Every user turn has an attachment, which the check on arrival does not read."""
    image = Image.from_raw_content(b"png", "image/png")
    history: list[Message] = [UserMessage("p", [image])]
    for n, has_result in enumerate(answered, 1):
        earlier = first_call(route, form, f"call0000{n}", f"fc_0000{n}")
        history.append(AssistantMessage("", [earlier]))
        history.append(result_of(earlier) if has_result else UserMessage("more", [image]))
    seen = converse(route, form, history, f"fc_0000{item}", f"call0000{call}")
    if given:
        assert (seen.refused, seen.ran) == ([], ["second"]), seen
        assert seen.sent is not None, seen
    else:
        assert seen == REFUSED, seen
