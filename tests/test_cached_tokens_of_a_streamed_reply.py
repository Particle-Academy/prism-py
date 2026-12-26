"""How an OpenAI Responses reply counts cached input: apart when whole only."""

from __future__ import annotations

from typing import Any

from tests.reply_fakes import Server, answer
from tests.stream_fakes import ROUTES, ev

from prism import Prism
from prism.streaming.events import StreamEndEvent

REPLY: dict[str, Any] = {
    "id": "resp_1",
    "model": "m",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 40},
        "output_tokens": 4,
    },
}


def test_a_whole_reply_reports_them_apart() -> None:
    usage = answer("openai", REPLY).usage
    assert (usage.prompt_tokens, usage.cache_read_input_tokens) == (60, 40)


def test_a_streamed_reply_counts_them_with_the_rest() -> None:
    provider, model, extra = ROUTES["openai"]
    server = Server([ev({"type": "response.completed", "response": REPLY})])
    config = {"api_key": "k", "stream_transport": server, **extra}
    pending = Prism.text().using(provider, model, config).with_prompt("p")
    [usage] = [event.usage for event in pending.as_stream() if isinstance(event, StreamEndEvent)]
    assert usage is not None
    assert (usage.prompt_tokens, usage.cache_read_input_tokens) == (100, None)
