"""OpenAI cache writes are read back and taken out of the prompt count (G-391.2).

OpenAI's input count includes both cache reads and cache writes, so the prompt
bucket is what remains once both are taken out, as the reference computes it.
"""

from __future__ import annotations

from typing import Any

import pytest

from prism import Prism, UserMessage, parse_text_response
from prism.providers.openai.chat_completions import chat_usage


def _responses(details: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        "usage": {"input_tokens": 100, "input_tokens_details": details, "output_tokens": 5},
    }


def _request() -> Any:
    return Prism.text().using("openai", "gpt-5.5").with_messages([UserMessage("hi")]).to_request()


def test_responses_reads_cache_writes_and_subtracts_both() -> None:
    usage = parse_text_response(
        _request(), _responses({"cached_tokens": 30, "cache_write_tokens": 50})
    ).usage

    assert usage.cache_read_input_tokens == 30
    assert usage.cache_write_input_tokens == 50
    assert usage.prompt_tokens == 20


def test_responses_without_cache_writes_reports_none() -> None:
    usage = parse_text_response(_request(), _responses({"cached_tokens": 30})).usage

    assert usage.cache_write_input_tokens is None
    assert usage.prompt_tokens == 70


@pytest.mark.parametrize("written", ["50", 5.0, True, None])
def test_responses_ignores_a_write_count_that_is_not_an_integer(written: Any) -> None:
    usage = parse_text_response(
        _request(), _responses({"cached_tokens": 0, "cache_write_tokens": written})
    ).usage

    assert usage.cache_write_input_tokens is None
    assert usage.prompt_tokens == 100


def test_responses_prompt_count_never_goes_negative() -> None:
    usage = parse_text_response(
        _request(), _responses({"cached_tokens": 80, "cache_write_tokens": 80})
    ).usage

    assert usage.prompt_tokens == 0


def test_chat_completions_reads_cache_writes_and_subtracts_both() -> None:
    usage = chat_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 50},
        }
    )

    assert usage.cache_read_input_tokens == 30
    assert usage.cache_write_input_tokens == 50
    assert usage.prompt_tokens == 20


def test_chat_completions_without_cache_writes_reports_none() -> None:
    usage = chat_usage({"prompt_tokens": 100, "completion_tokens": 5})

    assert usage.cache_write_input_tokens is None
    assert usage.prompt_tokens == 100
