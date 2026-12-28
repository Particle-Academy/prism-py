"""On OpenAI Responses a server may leave the item id of a call out, or send it empty.

The application then knows the call by its call_id, whole and streamed, and two
calls of one reply stay two.
"""

from __future__ import annotations

import pytest
from tests.responses_stream import calls_handed_over, function_call


@pytest.mark.parametrize("form", ["whole", "stream"])
@pytest.mark.parametrize("item_id", [None, "", "\u200b"], ids=["missing", "empty", "invisible"])
def test_two_calls_without_an_item_id_are_known_by_their_call_id(
    form: str, item_id: str | None
) -> None:
    items = [function_call(item_id, "call_1"), function_call(item_id, "call_2")]
    calls, _ = calls_handed_over(form, items, status="completed")
    assert [call_id for call_id, _ in calls] == ["call_1", "call_2"]


def test_control_a_whole_reply_keeps_both_ids() -> None:
    calls, _ = calls_handed_over("whole", [function_call("fc_1", "call_1")], status="completed")
    assert calls == [("fc_1", "call_1")]
