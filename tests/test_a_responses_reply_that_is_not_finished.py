"""On OpenAI Responses no call of a reply that did not finish reaches the application.

A reply is finished when neither it nor one of its calls has a status other than
``completed``. A server may leave the status out.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.reply_fakes import UNUSABLE, answer, events, read
from tests.responses_stream import calls_handed_over, function_call
from tests.stream_fakes import ev

from prism import PrismError

FINISHED: list[dict[str, Any]] = [{}, {"status": None}, {"status": ""}, {"status": "completed"}]
NOT_FINISHED: list[dict[str, Any]] = [
    {"status": "in_progress"},
    {"status": "incomplete"},
    {"status": "failed"},
    {"status": 1},
]


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("status", NOT_FINISHED)
def test_a_call_that_is_not_finished_is_held_back_with_the_one_beside_it(
    form: str, status: dict[str, Any]
) -> None:
    items = [function_call("fc_1", "call_1"), function_call("fc_2", "call_2", **status)]
    if (form, status) == ("whole", {"status": "incomplete"}):
        # A whole reply that stopped inside its last item is refused.
        with pytest.raises(PrismError) as refused:
            calls_handed_over(form, items, status="completed")
        assert refused.value.code == "max_tokens_exceeded"
        return
    calls, end = calls_handed_over(form, items, status="completed")
    assert calls == []
    assert end not in ("stop", "tool_calls")
    assert calls_handed_over(form, items[:1], status="completed")[0]


@pytest.mark.parametrize("status", ["in_progress", "queued", "cancelled"])
def test_a_reply_that_is_not_finished_hands_over_no_call(status: str) -> None:
    calls, end = calls_handed_over("whole", [function_call("fc_1", "call_1")], status=status)
    assert calls == []
    assert end not in ("stop", "tool_calls")
    assert calls_handed_over("whole", [function_call("fc_1", "call_1")], status="completed")[0]


WORDS = {
    "type": "message",
    "id": "m_1",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok"}],
}


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("beside", [[], [WORDS]], ids=["alone", "words-after-it"])
@pytest.mark.parametrize(
    ("reply", "call"),
    [
        ("completed", "in_progress"),
        ("completed", "queued"),
        ("in_progress", "in_progress"),
        ("queued", "in_progress"),
        ("failed", "in_progress"),
        ("cancelled", "in_progress"),
        ("in_progress", None),
    ],
)
def test_the_end_says_that_a_call_was_held_back(
    form: str, beside: list[Any], reply: str, call: str | None
) -> None:
    items = [function_call("fc_1", "call_1", status=call), *beside]
    assert calls_handed_over(form, items, status=reply) == ([], "error")


def test_a_call_only_the_end_of_an_unfinished_reply_names_is_told_as_well() -> None:
    output = [function_call("fc_1", "call_1", status="in_progress")]
    response = {"id": "r1", "status": "in_progress", "output": output}
    seen = events("openai", [ev({"type": "response.completed", "response": response})])
    assert seen == [("end", "error")]


def seen_of(
    given: list[dict[str, Any]], listed: list[dict[str, Any]], *before: dict[str, Any]
) -> list[Any]:
    """The events of a completed stream that gives and lists these items, after others."""
    done = [{"type": "response.output_item.done", "item": item} for item in given]
    chunks = [ev(each) for each in (*before, *done)]
    response = {"id": "r1", "status": "completed", "output": listed}
    return events("openai", [*chunks, ev({"type": "response.completed", "response": response})])


A = function_call("fc_1", "call_1")
B = function_call("fc_2", "call_2", arguments='{"q":"b"}')


@pytest.mark.parametrize("status", FINISHED)
@pytest.mark.parametrize("given", [[], [A]], ids=["alone", "beside-a-given-one"])
def test_a_call_only_the_end_lists_is_handed_over(given: list[Any], status: dict[str, Any]) -> None:
    out = seen_of(given, [*given, {**B, **status}])
    assert out[-1] == ("end", "stop")
    assert out[:-1] == [("call", "call_1", {"q": "a"})] * len(given) + [
        ("call", "call_2", {"q": "b"})
    ]


@pytest.mark.parametrize("status", NOT_FINISHED)
def test_a_listed_call_that_is_not_finished_holds_back_the_given_one(
    status: dict[str, Any],
) -> None:
    assert seen_of([A], [A, {**B, **status}]) == [("end", "error")]


@pytest.mark.parametrize(
    ("listed", "code"),
    [
        ({**B, "call_id": "call_1"}, "duplicate_tool_call_id"),
        ({**B, "id": "fc_1"}, "duplicate_tool_call_id"),
        ({**B, "Arguments": "{}", "arguments": None}, "unreplayable_stored_content"),
        ({**B, "name": ""}, "invalid_tool_call_id"),
        ({**B, "call_id": ""}, "invalid_tool_call_id"),
    ],
    ids=["call-id-twice", "item-id-twice", "another-spelling", "no-name", "empty-call-id"],
)
def test_a_listed_call_is_checked_as_a_given_one(listed: dict[str, Any], code: str) -> None:
    assert seen_of([A], [A, listed]) == [("raised", code)]


def test_a_listed_call_whose_arguments_cannot_be_read_is_marked_so() -> None:
    out = seen_of([], [{**B, "arguments": '{"q":'}])
    assert out == [("call", "call_2", "malformed_tool_call_arguments"), ("end", "stop")]


@pytest.mark.parametrize(
    "listed",
    [
        A,
        {**A, "id": "other"},
        {**A, "call_id": "other"},
        {**A, "call_id": None},
        {**A, "id": "other", "call_id": "another"},
    ],
    ids=["the-same", "other-item-id", "other-call-id", "no-call-id", "both-other"],
)
def test_control_a_call_given_and_listed_is_handed_over_once(listed: dict[str, Any]) -> None:
    assert seen_of([A], [listed]) == [("call", "call_1", {"q": "a"}), ("end", "stop")]


CONTRADICTS = [("error", "stream_decode_error")]
TWO = '{"a":1,"b":[1,2]}'
OTHER_ORDER = '{ "b": [1, 2], "a": 1.0 }'


def test_calls_left_on_both_sides_fail_the_stream() -> None:
    assert seen_of([A], [B]) == CONTRADICTS
    assert seen_of([A], [{**A, "id": "x", "call_id": "y", "name": "other"}]) == CONTRADICTS
    assert seen_of([A, B], [A, {**B, "id": "x", "call_id": "y", "arguments": "{}"}]) == CONTRADICTS


def test_a_call_only_the_stream_gave_is_kept() -> None:
    assert seen_of([A, B], [B]) == seen_of([A, B], [A, B])


def test_two_equal_calls_listed_under_new_ids_stay_two() -> None:
    twin = {**A, "id": "fc_3", "call_id": "call_3"}
    listed = [{**A, "id": f"new_{n}", "call_id": f"new_call_{n}"} for n in (1, 2)]
    out = seen_of([A, twin], listed)
    assert out == [("call", "call_1", {"q": "a"}), ("call", "call_3", {"q": "a"}), ("end", "stop")]
    assert out == seen_of([A, twin], [A, twin])


def test_a_call_listed_under_new_ids_with_its_keys_in_another_order_is_one() -> None:
    given = {**A, "arguments": TWO}
    out = seen_of([given], [{**given, "id": "x", "call_id": "y", "arguments": OTHER_ORDER}])
    assert out == [("call", "call_1", {"a": 1, "b": [1, 2]}), ("end", "stop")]


def told(value: Any, *, whole: bool = True, **place: Any) -> dict[str, Any]:
    kind, key = ("done", "arguments") if whole else ("delta", "delta")
    place = place or {"item_id": "fc_1"}
    return {"type": f"response.function_call_arguments.{kind}", key: value, **place}


PIECES = (told('{"q":', whole=False), told('"a"}', whole=False))
SILENT = [{**A, "arguments": None}, {**A, "arguments": ""}]


@pytest.mark.parametrize("item", SILENT, ids=["null", "empty"])
@pytest.mark.parametrize(
    ("before", "listed"),
    [
        (PIECES, None),
        ((told('{"q":"a"}'),), None),
        ((), '{"q":"a"}'),
        ((*PIECES, told('{ "q": "a" }')), '{"q": "a"}'),
    ],
    ids=["pieces", "whole", "response-completed", "all"],
)
def test_a_call_without_arguments_of_its_own_gets_those_of_the_other_events(
    item: dict[str, Any], before: tuple[Any, ...], listed: Any
) -> None:
    out = seen_of([item], [{**item, "arguments": listed}], *before)
    assert out == [("call", "call_1", {"q": "a"}), ("end", "stop")]


@pytest.mark.parametrize("item", [*SILENT, A], ids=["null", "empty", "its-own"])
@pytest.mark.parametrize(
    ("before", "listed"),
    [
        (PIECES, '{"q":"b"}'),
        ((*PIECES, told('{"q":"b"}')), None),
        ((told('{"q":"a"}'), told('{"q":"b"}')), None),
        ((told('{"q":true}'),), '{"q":1}'),
        ((told('{"q":'),), '{"q":"a"}'),
    ],
    ids=["pieces-listed", "pieces-whole", "whole-whole", "true-1", "unreadable"],
)
def test_events_that_differ_about_the_arguments_fail_the_stream(
    item: dict[str, Any], before: tuple[Any, ...], listed: Any
) -> None:
    assert seen_of([item], [{**item, "arguments": listed}], *before) == CONTRADICTS


@pytest.mark.parametrize("item", SILENT, ids=["null", "empty"])
@pytest.mark.parametrize("before", [(), (told(""),), (told(None),), (told("{}"),)])
def test_a_call_that_no_event_gives_arguments_has_none(
    item: dict[str, Any], before: tuple[Any, ...]
) -> None:
    assert seen_of([item], [item], *before) == [("call", "call_1", {}), ("end", "stop")]


def test_arguments_reach_the_call_with_their_item_id_else_the_one_at_their_place() -> None:
    items = [{**A, "arguments": ""}, {**B, "arguments": ""}]
    calls = [("call", "call_1", {"n": 1}), ("call", "call_2", {"n": 2}), ("end", "stop")]
    by_id = (
        told('{"n":2}', item_id="fc_2", output_index=0),
        told('{"n":1}', item_id="fc_1", output_index=0),
    )
    by_place = (
        told('{"n":', whole=False, item_id="x1", output_index=1),
        told("2}", whole=False, item_id="x2", output_index=1),
        told('{"n":1}', item_id="x3", output_index=0),
    )
    assert seen_of(items, items, *by_id) == calls
    assert seen_of(items, items, *by_place) == calls


@pytest.mark.parametrize("place", [[0], {"at": 0}, "0", True, None, 0.5])
def test_a_place_that_is_no_whole_number_names_no_place(place: Any) -> None:
    done = {"type": "response.output_item.done", "output_index": place, "item": SILENT[0]}
    by_id = told('{"q":"a"}', item_id="fc_1", output_index=place)
    out = seen_of([], [SILENT[0]], by_id, done)
    assert out == [("call", "call_1", {"q": "a"}), ("end", "stop")]
    by_place = told('{"q":"a"}', item_id="fc_9", output_index=place)
    assert seen_of([], [SILENT[0]], by_place, done) == CONTRADICTS


def test_a_place_written_as_a_whole_float_is_that_place() -> None:
    items = [{**A, "arguments": ""}, {**B, "arguments": ""}]
    second = told('{"n":2}', item_id="x", output_index=1.0)
    done = [
        {"type": "response.output_item.done", "output_index": at, "item": item}
        for at, item in enumerate(items)
    ]
    out = seen_of([], items, second, *done)
    assert out == [("call", "call_1", {}), ("call", "call_2", {"n": 2}), ("end", "stop")]


@pytest.mark.parametrize("ids", [{}, {"id": "x"}, {"call_id": "y"}])
def test_one_call_under_two_names_fails_the_stream(ids: dict[str, Any]) -> None:
    assert seen_of([A], [{**A, **ids, "name": "other"}]) == CONTRADICTS
    assert seen_of([A], [{**A, **ids, "name": None}]) != CONTRADICTS


def opened(item: dict[str, Any], place: Any = 0) -> dict[str, Any]:
    start = {**item, "arguments": "", "status": "in_progress"}
    return {"type": "response.output_item.added", "output_index": place, "item": start}


NAMELESS = {"type": "function_call", "name": "lookup"}
SAYS = told('{"q":"a"}', item_id="fc_1")
B_DONE = {"type": "response.output_item.done", "output_index": 0, "item": B}


@pytest.mark.parametrize(
    ("before", "given"),
    [
        ([opened(A)], []),
        ([opened(A), opened(B, 1)], [A]),
        ([opened(A, None), opened(B, None)], [A]),
        ([opened(NAMELESS), opened(NAMELESS, 1)], [A]),
        ([opened(NAMELESS, None)], []),
    ],
    ids=["one", "two", "two-without-a-place", "two-without-ids", "one-without-anything"],
)
def test_a_call_that_is_opened_and_never_finished_fails_the_stream(
    before: list[Any], given: list[Any]
) -> None:
    assert seen_of(given, [], *before) == CONTRADICTS


@pytest.mark.parametrize(
    "before",
    [
        [opened(A)],
        [opened(A), opened(A)],
        [opened(A), opened({**A, "id": "x"}, 5)],
        [opened({**A, "id": "x"}), opened({**A, "id": "z", "call_id": "y"})],
        [opened({**A, "type": "message"}), opened({**A, "type": "message"}, 1)],
    ],
    ids=["once", "twice", "call-id", "place", "no-call"],
)
def test_control_a_call_opened_and_finished_is_one(before: list[Any]) -> None:
    out = [event for event in seen_of([A], [], *before) if event[0] != "text"]
    assert out == [("call", "call_1", {"q": "a"}), ("end", "stop")]


def finished_without(item_id: str | None, place: Any = 0, **ids: Any) -> dict[str, Any]:
    """The event that finishes a call, without a call_id unless one is given."""
    item = {**function_call(item_id, None), **ids}
    return {"type": "response.output_item.done", "output_index": place, "item": item}


@pytest.mark.parametrize(
    ("before", "listed"),
    [
        ([opened(A), finished_without("fc_2")], []),
        ([opened(A), finished_without("fc_1", 5)], []),
        ([opened(A), finished_without(None)], []),
        ([opened(A), finished_without("fc_2", call_id=None)], []),
        ([opened(A)], [function_call("fc_2", None)]),
        ([opened(A), finished_without("fc_2")], [A]),
        ([opened(A), opened(A), finished_without("fc_2")], []),
        ([opened(B, 0), opened(A, 1), finished_without("fc_1"), B_DONE], []),
        ([opened({**A, "name": None}), finished_without("fc_2")], []),
    ],
    ids=[
        "another-item-id",
        "its-item-id",
        "no-item-id",
        "a-call-id-of-null",
        "only-listed",
        "listed-with-it",
        "opened-twice",
        "the-item-id-before-the-place",
        "opened-without-a-name",
    ],
)
def test_a_call_finished_without_a_call_id_keeps_the_one_it_was_opened_with(
    before: list[Any], listed: list[Any]
) -> None:
    out = [event for event in seen_of([], listed, *before) if event[0] != "text"]
    assert out[0] == ("call", "call_1", {"q": "a"})
    assert out[-1] == ("end", "stop")


@pytest.mark.parametrize(
    ("before", "call_id"),
    [
        ([opened(A), finished_without("fc_2", call_id="call_9")], "call_9"),
        ([opened(NAMELESS), finished_without("fc_2")], "fc_2"),
        ([opened(A), opened(B), finished_without("fc_3"), B_DONE], "fc_3"),
        ([opened({**A, "name": "other"}), finished_without("fc_2")], "fc_2"),
        ([opened({**A, "name": "other"}), finished_without("fc_1")], "fc_1"),
    ],
    ids=[
        "its-own",
        "opened-without-one",
        "two-opened-at-one-place",
        "another-name-at-its-place",
        "another-name-under-its-item-id",
    ],
)
def test_control_where_no_call_id_is_taken_over(before: list[Any], call_id: str) -> None:
    out = [event for event in seen_of([], [], *before) if event[0] != "text"]
    assert out[0] == ("call", call_id, {"q": "a"})


def test_a_call_id_that_was_taken_over_is_checked_like_any_other() -> None:
    second = finished_without("fc_2", call_id="call_1")
    out = seen_of([], [], opened(A), finished_without("fc_1"), second)
    assert out[-1] == ("raised", "duplicate_tool_call_id")


def without_text(seen: list[Any]) -> list[Any]:
    return [event for event in seen if event[0] != "text"]


def ended(
    before: list[dict[str, Any]], kind: str = "completed", **response: Any
) -> list[tuple[Any, ...]]:
    """The events of a stream with this response at its end, without the text."""
    end = {"type": f"response.{kind}", "response": {"id": "r1", "output": [], **response}}
    seen = events("openai", [ev(each) for each in (*before, end)])
    return [event for event in seen if event[0] != "text"]


CUT = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
PIECE = told('{"q":', whole=False)
UNFINISHED = [[opened(A)], [opened(A), PIECE], [PIECE]]
DONE = {"type": "response.output_item.done", "output_index": 0, "item": A}


@pytest.mark.parametrize("before", UNFINISHED, ids=["opened", "with-a-piece", "a-piece-alone"])
@pytest.mark.parametrize(
    ("response", "end"),
    [(CUT, "length"), ({**CUT, "status": "completed"}, "length"), ({"status": "queued"}, "error")],
)
def test_an_unfinished_reply_keeps_its_end_beside_a_call_that_was_only_opened(
    before: list[Any], response: dict[str, Any], end: str
) -> None:
    assert ended(before, **response) == [("end", end)]
    assert ended(before, status="completed") == CONTRADICTS
    assert ended(before, "incomplete", **CUT) == [("end", "length")]


@pytest.mark.parametrize("response", [CUT, {"status": "queued"}, {"status": "completed"}])
def test_control_an_end_without_any_call_is_as_before(response: dict[str, Any]) -> None:
    ends = {"incomplete": "length", "queued": "unknown", "completed": "stop"}
    assert ended([], **response) == [("end", ends[response["status"]])]


NO = {"type": "refusal", "refusal": "No."}
DECLINED = {"type": "response.refusal.delta", "item_id": "m", "content_index": 0, "delta": "No."}


@pytest.mark.parametrize("before", UNFINISHED, ids=["opened", "with-a-piece", "a-piece-alone"])
def test_a_declined_reply_keeps_its_end_beside_a_call_that_was_only_opened(
    before: list[Any],
) -> None:
    listed = [{"type": "message", "id": "m", "status": "completed", "content": [NO]}]
    end = [("end", "refusal")]
    assert ended([DECLINED, *before], status="completed") == end
    assert ended(before, status="completed", output=listed) == end


def test_control_a_declined_reply_hands_over_the_call_that_did_finish() -> None:
    call, end = ("call", "call_1", {"q": "a"}), ("end", "refusal")
    assert ended([DECLINED, opened(A), DONE], status="completed") == [call, end]
    assert ended([DECLINED, opened(A), DONE, opened(B, 1)], status="completed") == [call, end]


LIMIT: dict[str, Any] = {**CUT, "status": "completed"}
BARE_A, BARE_B = {**A, "arguments": ""}, {**B, "arguments": None}
CALL_A, CALL_B = ("call", "call_1", {"q": "a"}), ("call", "call_2", {"q": "b"})
CUT_A, CUT_B = (("call", each, "malformed_tool_call_arguments") for each in ("call_1", "call_2"))


def done_at(item: dict[str, Any], place: Any) -> dict[str, Any]:
    return {**DONE, "output_index": place, "item": item}


@pytest.mark.parametrize("response", [LIMIT, {**LIMIT, "status": None}])
@pytest.mark.parametrize(
    ("before", "listed", "calls"),
    [
        ([opened(A), DONE], [], [CALL_A]),
        ([], [A], [CALL_A]),
        ([DONE, opened(B, 1)], [], [CALL_A]),
        ([DONE, opened(B, 1), told('{"q":"b"}', item_id="fc_2", output_index=1)], [], [CALL_A]),
        ([done_at(BARE_A, 0)], [], [CUT_A]),
        ([], [BARE_A], [CUT_A]),
        ([done_at(BARE_A, 0), done_at(B, 1)], [], [("call", "call_1", {}), CALL_B]),
        ([done_at(A, 0), done_at(BARE_B, 1)], [], [CALL_A, CUT_B]),
        ([done_at(BARE_B, 1), done_at(A, 0)], [], [CUT_B, CALL_A]),
        ([done_at(BARE_B, 1)], [A, BARE_B], [CUT_B, CALL_A]),
        ([done_at(A, None), done_at(BARE_B, None)], [], [CALL_A, CUT_B]),
    ],
    ids=[
        "finished",
        "listed",
        "beside-an-opened-one",
        "beside-one-with-its-arguments",
        "finished-bare",
        "listed-bare",
        "bare-and-not-the-last",
        "the-last-is-bare",
        "the-last-arrived-first",
        "the-first-is-only-listed",
        "without-places",
    ],
)
def test_a_completed_reply_at_the_token_limit_hands_over_what_it_finished(
    response: dict[str, Any], before: list[Any], listed: list[Any], calls: list[Any]
) -> None:
    assert ended(before, **{**response, "output": listed}) == [*calls, ("end", "length")]
    assert ended([DECLINED, *before], status="completed", output=listed) == [
        *calls,
        ("end", "refusal"),
    ]


@pytest.mark.parametrize("item", [A, BARE_A])
def test_an_item_that_is_not_completed_is_not_handed_over_at_the_token_limit(
    item: dict[str, Any],
) -> None:
    unfinished = {**item, "status": "incomplete"}
    assert ended([done_at(unfinished, 0)], **LIMIT) == [("end", "length")]
    assert ended([], **{**LIMIT, "output": [unfinished]}) == [("end", "length")]


def whole_reply(output: list[dict[str, Any]], **response: Any) -> tuple[list[Any], str]:
    got = answer("openai", {"id": "r1", "model": "m", "output": output, **response})
    return [read(call) for call in got.tool_calls], got.finish_reason.value


REFUSED = {"type": "message", "id": "m", "status": "completed", "content": [NO]}


@pytest.mark.parametrize("status", ["completed", None])
@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ([BARE_A], [UNUSABLE]),
        ([BARE_B], [UNUSABLE]),
        ([A, BARE_B], [{"q": "a"}, UNUSABLE]),
        ([BARE_A, B], [{}, {"q": "b"}]),
        ([{**A, "arguments": "{}"}], [{}]),
    ],
    ids=["empty", "null", "the-last-of-two", "not-the-last", "an-empty-object-arrived"],
)
def test_the_last_call_of_a_whole_reply_that_stopped_may_be_unfinished(
    calls: list[dict[str, Any]], expected: list[Any], status: str | None
) -> None:
    limit = {**LIMIT, "status": status}
    ran: list[Any] = [{} if each == UNUSABLE else each for each in expected]
    assert whole_reply([*calls, WORDS], **limit) == (expected, "stop")
    assert whole_reply([*calls, REFUSED], status=status) == (expected, "refusal")
    assert whole_reply([REFUSED, *calls], status=status) == (expected, "refusal")
    assert whole_reply([*calls, WORDS], status=status) == (ran, "stop")


@pytest.mark.parametrize("response", [LIMIT, {"status": "completed"}])
def test_control_a_whole_reply_that_ends_on_its_call_is_refused_as_before(
    response: dict[str, Any],
) -> None:
    with pytest.raises(PrismError) as refused:
        whole_reply([{**BARE_A, "status": "completed"}], **response)
    assert refused.value.code == "tool_loop_not_supported"


def test_a_finished_call_without_arguments_beside_arguments_for_no_call_fails_the_stream() -> None:
    bare = {**DONE, "item": SILENT[0]}
    nowhere = told('{"q":"z"}', item_id="fc_9", output_index=4)
    assert ended([DECLINED, bare, nowhere], status="completed") == CONTRADICTS


F0 = {**A, "id": "other_0", "call_id": "another_0"}
F1 = {**A, "id": "other_1", "call_id": "another_1"}
ONE = [("call", "another_0", {"q": "a"}), ("end", "stop")]


def second_way(
    pairs: list[tuple[dict[str, Any], dict[str, Any], Any, Any]],
    listed: list[Any],
    *,
    whole: bool = True,
) -> list[Any]:
    """Calls opened under one pair of ids and finished under another, each at its places."""
    before: list[dict[str, Any]] = []
    for start, end, first, last in pairs:
        place = {"item_id": start["id"], "output_index": first}
        pieces = [told('{"q":', whole=False, **place), told('"a"}', whole=False, **place)]
        before += [opened(start, first), *pieces, *([told('{"q":"a"}', **place)] if whole else [])]
        before += [{"type": "response.output_item.done", "output_index": last, "item": end}]
    return seen_of([], listed, *before)


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("place", [0, None])
@pytest.mark.parametrize(
    "listed",
    [[], [F0], [A], [{**A, "id": "n", "call_id": "m"}]],
    ids=["nothing", "finished-ids", "opened-ids", "other-ids"],
)
def test_a_call_finished_under_other_ids_is_one_call(
    listed: list[Any], place: Any, whole: bool
) -> None:
    assert second_way([(A, F0, place, place)], listed, whole=whole) == ONE


def test_what_a_call_finished_under_other_ids_says_differently() -> None:
    other = {**F0, "arguments": '{"q":"b"}'}
    assert second_way([(A, other, 0, 0)], []) == CONTRADICTS
    assert second_way([(A, {**F0, "name": "other"}, 0, 0)], []) == ONE
    assert second_way([(A, F0, 0, 1)], []) == CONTRADICTS


@pytest.mark.parametrize("places", [(0, 0), (0, 1), (None, None)])
def test_a_call_finished_as_incomplete_under_other_ids_is_not_handed_over(
    places: tuple[Any, Any],
) -> None:
    assert second_way([(A, {**F0, "status": "incomplete"}, *places)], []) == [("end", "error")]


def finished_as(call: dict[str, Any], place: Any = None) -> dict[str, Any]:
    return {"type": "response.output_item.done", "output_index": place, "item": call}


SENT = [told(piece, whole=False, item_id="fc_1") for piece in ('{"q":', '"a"}')]
OTHER_ARGUMENTS = {**F0, "arguments": '{"q":"b"}'}
OTHER_F1 = {**F1, "arguments": '{"q":"b"}'}
TWICE_SENT = [opened(A, None), opened(B, None), SAYS, told('{"q":"a"}', item_id="fc_2")]
#: The place a call is opened at, and the one it is finished at.
APART = [(0, None), (None, 0), (0, 1)]


@pytest.mark.parametrize(
    ("sent", "finished", "listed"),
    [
        ([], F0, []),
        ([], F0, [F0]),
        ([], F0, [A]),
        ([], {**F0, "arguments": ""}, []),
        (SENT, OTHER_ARGUMENTS, []),
    ],
    ids=["nothing", "nothing-and-listed", "nothing-and-the-opened-listed", "none", "others"],
)
def test_a_call_finished_under_other_ids_without_a_place_needs_its_arguments(
    sent: list[Any], finished: dict[str, Any], listed: list[Any]
) -> None:
    before = [opened(A, None), *sent, finished_as(finished)]
    assert seen_of([], listed, *before) == CONTRADICTS


@pytest.mark.parametrize(("first", "last"), APART)
@pytest.mark.parametrize("sent", [SENT, [SAYS], []], ids=["pieces", "arguments-done", "nothing"])
@pytest.mark.parametrize("listed", [[], [A], [F0]], ids=["none", "the-opened", "the-finished"])
def test_only_one_with_a_place_or_two_places_fail_the_stream_unless_both_are_listed(
    first: Any, last: Any, sent: list[Any], listed: list[Any]
) -> None:
    before = [opened(A, first), *sent, finished_as(F0, last)]
    assert seen_of([], listed, *before) == CONTRADICTS
    both = [ONE[0], ("call", "call_1", {"q": "a"}), ONE[1]]
    assert without_text(seen_of([], [A, F0], *before)) == both


@pytest.mark.parametrize(
    ("before", "listed"),
    [
        ([opened(A, None)], [F0]),
        ([opened(A)], [F0]),
        ([opened(NAMELESS, None), finished_as(F0)], []),
        ([opened(NAMELESS, None), opened(NAMELESS, None), finished_as(F0)], []),
        ([opened(NAMELESS), opened(NAMELESS, 0.0), finished_as(F0)], []),
        ([opened(A, None), opened(B, None), finished_as(B), finished_as(F0)], []),
        ([opened(A), opened(B, 1), finished_as(B, 0), finished_as(F0, 2)], []),
        ([opened(A, None), opened(B, None), *SENT, finished_as(F0), finished_as(F1)], []),
        ([*TWICE_SENT, finished_as(F0), finished_as(OTHER_F1)], []),
        ([*TWICE_SENT, finished_as(F0), finished_as(OTHER_F1)], [A, OTHER_F1]),
    ],
    ids=[
        "only-listed",
        "only-listed-at-its-place",
        "without-ids",
        "without-ids-twice",
        "without-ids-at-a-place",
        "beside-one-that-is-finished",
        "beside-one-finished-at-its-place",
        "one-of-two",
        "two-that-one-finished-call-could-mean",
        "one-that-is-listed-under-the-ids-of-the-other",
    ],
)
def test_an_opened_call_that_no_finished_one_stands_for_fails_the_stream(
    before: list[Any], listed: list[Any]
) -> None:
    assert seen_of([], listed, *before) == CONTRADICTS


@pytest.mark.parametrize("sent", [SENT, [SAYS]], ids=["pieces", "arguments-done"])
@pytest.mark.parametrize("listed", [[], [F0]], ids=["not-listed", "listed"])
def test_with_the_same_arguments_it_is_one_call(sent: list[Any], listed: list[Any]) -> None:
    assert without_text(seen_of([], listed, opened(A, None), *sent, finished_as(F0))) == ONE


def test_two_with_the_same_arguments_are_two_calls() -> None:
    out = without_text(seen_of([], [], *TWICE_SENT, finished_as(F0), finished_as(F1)))
    assert out == [ONE[0], ("call", "another_1", {"q": "a"}), ONE[1]]


@pytest.mark.parametrize("listed", [[A, F0], [F0, A]])
def test_an_opened_call_that_only_the_end_lists_is_one_of_its_own(listed: list[Any]) -> None:
    out = without_text(seen_of([], listed, opened(A, None), finished_as(F0)))
    assert out == [ONE[0], ("call", "call_1", {"q": "a"}), ONE[1]]


def test_an_opening_sent_twice_is_one_call() -> None:
    before = [opened(A, None), opened({**A, "id": "fc_9"}, None), SAYS, finished_as(F0)]
    assert without_text(seen_of([], [], *before)) == ONE


@pytest.mark.parametrize(
    ("before", "listed"),
    [
        ([opened(A), finished_as(F0, 0)], []),
        ([opened(NAMELESS), finished_as(F0, 0)], []),
        ([opened(A, 1), *SENT], [F0]),
        ([opened({**A, "call_id": "another_0"}, None), finished_as(F0)], []),
    ],
    ids=["its-place", "its-place-without-ids", "only-listed", "an-id"],
)
def test_control_a_place_or_an_id_makes_it_one_call(before: list[Any], listed: list[Any]) -> None:
    assert without_text(seen_of([], listed, *before)) == ONE


@pytest.mark.parametrize(("first", "last"), [(None, None), *APART])
@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
def test_a_reply_that_stopped_leaves_the_opened_call_out(
    first: Any, last: Any, refused: bool
) -> None:
    limit = {"status": "completed", "incomplete_details": {"reason": "max_output_tokens"}}
    before = [*([DECLINED] if refused else []), opened(A, first), finished_as(F0, last)]
    out = ended(before, **({"status": "completed"} if refused else limit))
    assert out == [ONE[0], ("end", "refusal" if refused else "length")]


def holding(call: dict[str, Any], place: Any = None) -> dict[str, Any]:
    """The event that opens a call, with its arguments in the item."""
    return {**opened(call, place), "item": call}


BARE_F0 = {**F0, "arguments": ""}
PIECES_OF_F0 = [told(each, whole=False, item_id="other_0") for each in ('{"q":', '"b"}')]
#: A call after the others, with the arguments sent for the opened one.
NEXT = {**A, "id": "fc_3", "call_id": "call_3"}
ENDS = [("call", "call_3", {"q": "a"}), ("end", "length")]


def stopped(before: list[Any], listed: list[Any], refused: bool) -> list[Any]:
    """What an app gets when the reply declines, or comes to the token limit, after these."""
    if refused:
        return ended([DECLINED, *before], status="completed", output=listed)
    return ended(before, **{**LIMIT, "output": listed})


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
@pytest.mark.parametrize(("first", "last"), [(None, None), (0, None), (None, 0)])
@pytest.mark.parametrize("after", [NEXT, {**NEXT, "arguments": '{"q":"b"}'}], ids=["same", "other"])
@pytest.mark.parametrize("sent", [SENT, [SAYS], None], ids=["pieces", "whole", "in-the-item"])
def test_a_reply_that_stopped_does_not_lose_the_arguments_of_a_call_without_any(
    refused: bool, first: Any, last: Any, after: dict[str, Any], sent: list[Any] | None
) -> None:
    start = [holding(A, first)] if sent is None else [opened(A, first), *sent]
    before = [*start, finished_as(BARE_F0, last), opened(after, None), finished_as(after)]
    assert stopped(before, [], refused) == CONTRADICTS
    assert stopped(before, [BARE_F0, after], refused) == CONTRADICTS
    if last is None:
        only_listed = [*start, opened(after, None), finished_as(after)]
        assert stopped(only_listed, [BARE_F0, after], refused) == CONTRADICTS


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
@pytest.mark.parametrize(
    ("before", "listed", "calls"),
    [
        ([opened(A, None), finished_as(BARE_F0)], [], [("call", "another_0", {})]),
        (
            [opened(A, None), told("{}", item_id="fc_1"), finished_as(BARE_F0)],
            [],
            [("call", "another_0", {})],
        ),
        ([holding(A), finished_as(OTHER_ARGUMENTS)], [], [("call", "another_0", {"q": "b"})]),
        ([opened(A, None), *SENT, finished_as(F0)], [], ONE[:1]),
        ([opened(A), *SENT, finished_as(BARE_F0, 1)], [], [("call", "another_0", {})]),
        (
            [opened(A, None), *SENT, finished_as({**BARE_F0, "name": "other"})],
            [],
            [("call", "another_0", {})],
        ),
        (
            [opened(A, None), *SENT, opened(BARE_F0, None), finished_as(BARE_F0)],
            [],
            [("call", "another_0", {})],
        ),
        (
            [opened(A, None), *SENT, *PIECES_OF_F0, finished_as(BARE_F0)],
            [],
            [("call", "another_0", {"q": "b"})],
        ),
        ([opened(A), told('{"q":"z"}', item_id="fc_1", output_index=0)], [], []),
        (
            [opened(A, None), *SENT, finished_as({**F0, "arguments": "{}"})],
            [],
            [("call", "another_0", {})],
        ),
        ([opened(A, None), *SENT, finished_as(BARE_F0)], [F0, NEXT], ONE[:1]),
    ],
    ids=[
        "nothing-sent",
        "none-sent",
        "the-finished-one-has-others",
        "the-finished-one-has-them",
        "two-places",
        "two-names",
        "the-one-without-any-was-opened",
        "the-finished-one-has-pieces",
        "arguments-at-its-own-place",
        "the-finished-one-says-none",
        "the-finished-one-is-listed-with-them",
    ],
)
def test_control_a_reply_that_stopped_leaves_out_what_no_call_lacks(
    refused: bool, before: list[Any], listed: list[Any], calls: list[Any]
) -> None:
    out = stopped([*before, finished_as(NEXT)], listed, refused)
    assert out == [*calls, ENDS[0], ("end", "refusal" if refused else "length")]


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
def test_control_a_reply_that_stopped_and_lists_both_keeps_both(refused: bool) -> None:
    before = [opened(A, None), *SENT, finished_as(BARE_F0), finished_as(NEXT)]
    out = stopped(before, [A, BARE_F0, NEXT], refused)
    assert sorted(out[:-1], key=str) == [("call", "another_0", {}), CALL_A, ENDS[0]]
    assert out[-1] == ("end", "refusal" if refused else "length")


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
@pytest.mark.parametrize("item", [A, {**A, "arguments": ""}], ids=["with-arguments", "without"])
def test_a_reply_that_stopped_and_only_lists_a_call_leaves_the_opened_one_out(
    refused: bool, item: dict[str, Any]
) -> None:
    listed = {**F0, "arguments": item["arguments"]}
    out = stopped([opened(A), *SENT, finished_as(NEXT)], [listed, NEXT], refused)
    kept = [ENDS[0], ONE[0], ("end", "refusal" if refused else "length")]
    assert out == (kept if item is A else CONTRADICTS)


@pytest.mark.parametrize("ending", ["declined", "at-the-token-limit", "completed"])
@pytest.mark.parametrize("whole", [True, False], ids=["arguments-done", "a-piece"])
@pytest.mark.parametrize("given", [B, {**B, "arguments": ""}, {**B, "arguments": A["arguments"]}])
def test_an_opened_call_named_at_the_place_of_another_fails_the_stream(
    ending: str, whole: bool, given: dict[str, Any]
) -> None:
    sent = told('{"q":"a"}', whole=whole, item_id="fc_1", output_index=1)
    before = [opened(A), opened(B, 1), sent, finished_as(given, 1)]
    if ending == "completed":
        assert seen_of([], [], *before) == CONTRADICTS
    else:
        assert stopped(before, [], ending == "declined") == CONTRADICTS


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
@pytest.mark.parametrize(
    "before",
    [
        [opened(A, None), *SENT, finished_as(BARE_F0)],
        [opened({**A, "name": None}, None), *SENT, finished_as(BARE_F0), finished_as(NEXT)],
        [opened(A, None), SENT[0], finished_as(BARE_F0), finished_as(NEXT)],
    ],
    ids=["the-last-call", "opened-without-a-name", "half-an-object"],
)
def test_arguments_sent_for_the_dropped_call_fail_the_stream(
    refused: bool, before: list[Any]
) -> None:
    assert stopped(before, [], refused) == CONTRADICTS


#: Calls that share the item id of the first.
SHARED = {**A, "call_id": "call_2", "arguments": ""}
SAID = '{"q":"a"}'


@pytest.mark.parametrize("ending", ["declined", "at-the-token-limit", "completed"])
@pytest.mark.parametrize("given", [SHARED, {**SHARED, "name": "other"}], ids=["bare", "renamed"])
@pytest.mark.parametrize("also_opened", [False, True], ids=["finished", "opened-too"])
def test_arguments_under_an_item_id_two_calls_share_fail_the_stream(
    ending: str, given: dict[str, Any], also_opened: bool
) -> None:
    start = [opened(A), *([opened(given, 1)] if also_opened else [])]
    before = [*start, told(SAID, item_id="fc_1"), finished_as(given, 1), finished_as(NEXT)]
    if ending == "completed":
        assert seen_of([], [], *before) == CONTRADICTS
    else:
        assert stopped(before, [], ending == "declined") == CONTRADICTS


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
def test_only_a_place_tells_two_calls_with_one_item_id_apart(refused: bool) -> None:
    def out(**names: Any) -> list[Any]:
        sent = told(SAID, item_id="fc_1", **names)
        return stopped([opened(A), sent, finished_as(SHARED, 1), finished_as(NEXT)], [], refused)

    kept = [("call", "call_2", {}), ENDS[0], ("end", "refusal" if refused else "length")]
    assert out(output_index=0) == kept
    assert out(output_index=0, call_id="call_1") == kept
    for names in ({"call_id": "call_1"}, {"call_id": "call_2"}, {"output_index": 7}):
        assert out(**names) == CONTRADICTS
    assert out(output_index=0, call_id="call_2") == CONTRADICTS


@pytest.mark.parametrize("ending", ["declined", "at-the-token-limit", "completed"])
@pytest.mark.parametrize("given", [B, {**B, "arguments": ""}], ids=["with-its-own", "bare"])
def test_arguments_that_name_two_calls_fail_the_stream(ending: str, given: dict[str, Any]) -> None:
    sent = told(SAID, item_id="fc_1", output_index=0, call_id="call_2")
    before = [opened(A), opened(B, 1), sent, finished_as(given, 1), finished_as(NEXT)]
    if ending == "completed":
        assert seen_of([], [], *before, finished_as(A, 0)) == CONTRADICTS
    else:
        assert stopped(before, [], ending == "declined") == CONTRADICTS


def pieces_named(names: list[dict[str, Any]], *texts: str) -> list[dict[str, Any]]:
    return [told(text, whole=False, **name) for text, name in zip(texts, names, strict=True)]


BY_ID, BY_PLACE = {"item_id": "fc_1"}, {"output_index": 0}
BY_ALL = {**BY_ID, **BY_PLACE, "call_id": "call_1"}


@pytest.mark.parametrize(
    "names",
    [
        [BY_ID, {**BY_ID, **BY_PLACE}, BY_ID],
        [BY_ID, {**BY_ID, "call_id": "call_1"}, BY_ID],
        [BY_PLACE, BY_ID, BY_PLACE],
        [BY_ALL, BY_PLACE, BY_ALL],
    ],
    ids=["id-place-id", "id-call-id-id", "place-id-place", "all-place-all"],
)
def test_pieces_that_name_their_call_in_different_ways_keep_their_order(
    names: list[dict[str, Any]],
) -> None:
    before = [opened(A), *pieces_named(names, '{"q":', '"a', '"}'), finished_as(BARE_A, 0)]
    assert without_text(seen_of([], [], *before)) == [CALL_A, ("end", "stop")]
    assert stopped([*before, finished_as(NEXT)], [], False) == [CALL_A, *ENDS]
    digits = [opened(A), *pieces_named([*names, names[1]], '{"q":1', "2", "3", "}")]
    out = without_text(seen_of([], [], *digits, finished_as(BARE_A, 0)))
    assert out == [("call", "call_1", {"q": 123}), ("end", "stop")]


@pytest.mark.parametrize("second", [{"output_index": 5}, {"call_id": "call_1"}])
def test_pieces_of_a_call_finished_under_other_ids_keep_their_order(second: dict[str, Any]) -> None:
    sent = pieces_named([BY_ID, {**BY_ID, **second}, BY_ID], '{"q":', '"a', '"}')
    assert without_text(seen_of([], [], opened(A, None), *sent, finished_as(F0))) == ONE


BARE_SECOND = {**B, "arguments": ""}
ENDINGS = pytest.mark.parametrize("ending", ["declined", "at-the-token-limit", "completed"])


def ends_as(ending: str, before: list[Any]) -> list[Any]:
    if ending == "completed":
        return without_text(seen_of([], [], *before))
    return stopped(before, [], ending == "declined")


@ENDINGS
@pytest.mark.parametrize(
    ("start", "end"),
    [
        ([opened(A, None), finished_as(BARE_A)], [finished_as(BARE_SECOND, 1)]),
        ([opened(A, None), finished_as(BARE_A)], [finished_as(B, 1)]),
        ([finished_as(BARE_A)], [finished_as(BARE_SECOND, 1)]),
        ([finished_as(BARE_A), opened(B, 1)], [finished_as(BARE_SECOND)]),
        ([opened(A), finished_as(BARE_A)], [finished_as(BARE_SECOND, 1)]),
        ([opened(A), finished_as(BARE_A)], []),
        ([finished_as(BARE_A, 0)], []),
    ],
    ids=[
        "bare",
        "with-its-own",
        "never-opened",
        "only-opened-there",
        "its-own-place-is-known",
        "nobody-there",
        "nobody-there-and-never-opened",
    ],
)
def test_arguments_at_a_place_where_their_call_is_not_fail_the_stream(
    ending: str, start: list[Any], end: list[Any]
) -> None:
    sent = told(SAID, item_id="fc_1", output_index=1)
    assert ends_as(ending, [*start, sent, *end, finished_as(NEXT)]) == CONTRADICTS


@pytest.mark.parametrize(
    "before",
    [
        [opened(A, None), finished_as(BARE_A), finished_as(B)],
        [opened(A, 1), finished_as(BARE_A), finished_as(B, 0)],
        [finished_as(BARE_A, 1), finished_as(B, 0)],
        [opened(A, None), finished_as(BARE_A), finished_as(B, 0)],
        [opened({**A, "id": "x"}, 1), finished_as(BARE_A), finished_as(B, 0)],
    ],
    ids=[
        "only-pieces-have-one",
        "opened-there",
        "finished-there",
        "nobody-stands-there",
        "opened-there-under-another-item-id",
    ],
)
def test_control_arguments_at_a_place_no_other_call_has(before: list[Any]) -> None:
    sent = told(SAID, item_id="fc_1", output_index=1)
    assert without_text(seen_of([], [], *before, sent)) == [CALL_A, CALL_B, ("end", "stop")]


def test_control_an_arguments_event_that_says_nothing_may_name_any_place() -> None:
    nothing = told("", item_id="fc_1", output_index=1)
    out = seen_of([], [], finished_as(A, 0), nothing, finished_as(B, 1))
    assert out == [CALL_A, CALL_B, ("end", "stop")]


@ENDINGS
@pytest.mark.parametrize("event", [opened, finished_as])
@pytest.mark.parametrize("kind", ["message", "reasoning", "mcp_call"])
def test_arguments_under_the_item_id_of_no_call_at_the_place_of_one_fail_the_stream(
    ending: str, event: Any, kind: str
) -> None:
    other = event({"type": kind, "id": "x_1", "content": [], "summary": []}, 0)
    sent = told(SAID, item_id="x_1", output_index=1)
    given = [other, opened(BARE_A, 1), sent, finished_as(BARE_A, 1), finished_as(NEXT)]
    assert ends_as(ending, given) == CONTRADICTS
    if ending != "completed":
        dropped = [other, opened(B, 1), sent, finished_as(NEXT)]
        assert ends_as(ending, dropped) == CONTRADICTS


def test_control_arguments_under_the_item_id_of_no_call_elsewhere_are_as_before() -> None:
    other = finished_as({"type": "reasoning", "id": "x_1", "summary": []}, 0)
    sent = told(SAID, item_id="x_1", output_index=0)
    out = without_text(seen_of([], [], other, sent, finished_as(A, 1)))
    assert out == [CALL_A, ("end", "stop")]


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
def test_left_out_arguments_that_name_the_call_id_of_a_given_call_fail_the_stream(
    refused: bool,
) -> None:
    def out(**names: Any) -> list[Any]:
        sent = told('{"q":"z"}', **names)
        return stopped([finished_as(A, 0), opened(B, 1), sent, finished_as(NEXT)], [], refused)

    assert out(item_id="fc_9", call_id="call_1") == CONTRADICTS
    assert out(output_index=1, call_id="call_1") == CONTRADICTS
    assert out(output_index=1, call_id="call_9") == CONTRADICTS
    kept = [CALL_A, ENDS[0], ("end", "refusal" if refused else "length")]
    assert out(item_id="fc_9", call_id="call_9") == kept
    assert out(output_index=1, call_id="call_2") == kept


def test_control_arguments_may_name_the_call_id_of_their_call() -> None:
    for call_id in ("call_1", "another_0"):
        sent = told(SAID, item_id="fc_1", output_index=0, call_id=call_id)
        assert without_text(seen_of([], [], opened(A), sent, finished_as(BARE_F0, 0))) == ONE


@pytest.mark.parametrize("refused", [True, False], ids=["declined", "at-the-token-limit"])
@pytest.mark.parametrize("item", [A, {**A, "arguments": ""}], ids=["whole", "bare"])
def test_control_one_place_for_every_call_loses_no_finished_call(
    refused: bool, item: dict[str, Any]
) -> None:
    half = told('{"q":', whole=False, item_id="fc_2", output_index=0)
    before = [opened(A), finished_as(item, 0), opened(B), half]
    before += [opened(NEXT), finished_as(NEXT, 0)]
    call = ("call", "call_1", {"q": "a"} if item is A else {})
    end = ("end", "refusal" if refused else "length")
    assert stopped(before, [], refused) == [call, ENDS[0], end]


def test_a_dropped_call_is_known_by_its_own_name_where_places_repeat() -> None:
    pay = {**B, "name": "pay"}
    sent = told('{"q":"b"}', item_id="fc_2", output_index=0)
    bare = {**BARE_F0, "name": "pay"}
    before = [opened(A), finished_as(A, 0), opened(pay), sent, finished_as(bare), finished_as(NEXT)]
    assert stopped(before, [], False) == CONTRADICTS


def test_arguments_reach_a_call_finished_under_another_item_id() -> None:
    bare = {**A, "id": "x", "arguments": ""}
    out = without_text(seen_of([], [], opened(A, None), *SENT, finished_as(bare)))
    assert out == [CALL_A, ("end", "stop")]


def test_arguments_that_only_the_opened_item_holds_are_those_of_its_call() -> None:
    bare = {**A, "arguments": ""}
    assert without_text(seen_of([bare], [], holding(A))) == [CALL_A, ("end", "stop")]
    assert without_text(seen_of([bare], [A], holding(A))) == [CALL_A, ("end", "stop")]
    assert seen_of([], [], holding(A), finished_as(F0)) == CONTRADICTS


@pytest.mark.parametrize("begun", ["{}", '{"q"', '{"q":"b"}'])
def test_control_what_the_opened_item_holds_does_not_count_beside_others(begun: str) -> None:
    before = holding({**A, "arguments": begun})
    assert without_text(seen_of([A], [], before)) == [CALL_A, ("end", "stop")]


def test_arguments_for_no_call_fail_the_stream_beside_a_call_without_any() -> None:
    nowhere = told('{"q":"a"}', item_id="fc_9")
    assert seen_of([A, BARE_F0], [], nowhere) == CONTRADICTS
    assert seen_of([A, {**F0, "arguments": "{}"}], [], nowhere)[-1] == ("end", "stop")


def test_two_calls_finished_under_other_ids_are_two() -> None:
    start = {**A, "id": "fc_2", "call_id": "call_2"}
    two = [ONE[0], ("call", "another_1", {"q": "a"}), ONE[1]]
    assert second_way([(A, F0, 0, 0), (start, F1, 0, 0)], []) == two
    assert second_way([(A, F0, 0, 0), (start, F1, 1, 1)], []) == two


@pytest.mark.parametrize("place", [0, 1])
def test_control_two_calls_opened_and_finished_under_their_own_ids_are_two(place: int) -> None:
    second = {**A, "id": "fc_2", "call_id": "call_2"}
    out = second_way([(A, A, 0, 0), (second, second, place, place)], [A, second])
    assert [event[:2] for event in out] == [
        ("call", "call_1"),
        ("call", "call_2"),
        ("end", "stop"),
    ]


def test_arguments_that_fit_no_call_fail_the_stream_unless_a_call_has_them() -> None:
    assert seen_of([A], [A], told('{"q":"z"}', item_id="fc_9")) == CONTRADICTS
    assert seen_of([A], [A], told('{"q": "a"}', item_id="fc_9")) == seen_of([A], [A])


def test_a_piece_that_is_no_text_makes_the_arguments_unreadable() -> None:
    out = seen_of([SILENT[0]], [], told(1, whole=False))
    assert out == [("call", "call_1", "malformed_tool_call_arguments"), ("end", "stop")]
    assert seen_of([A], [A], told(1, whole=False)) == CONTRADICTS


def test_control_an_unfinished_reply_without_a_call_ends_as_before() -> None:
    assert calls_handed_over("stream", [WORDS], status="in_progress") == ([], "unknown")


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("status", FINISHED)
def test_control_a_finished_call_is_handed_over(form: str, status: dict[str, Any]) -> None:
    items = [function_call("fc_1", "call_1", **status)]
    if (form, status) == ("whole", {"status": "completed"}):
        # A whole reply that ends on a finished call is refused: the core runs no tools.
        with pytest.raises(PrismError) as refused:
            calls_handed_over(form, items, status="completed")
        assert refused.value.code == "tool_loop_not_supported"
        return
    calls, _ = calls_handed_over(form, items, status="completed")
    assert len(calls) == 1
