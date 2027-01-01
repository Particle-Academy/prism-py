"""The text of an OpenAI Responses answer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from prism._php import data_get


def output_text(output: Sequence[Any], *, last_message_only: bool = False) -> str:
    """The reply text, as the reference reads it.

    Every text part, in order, of the messages of the final answer, or of every
    message when none is labelled as the final answer. Without a message, that
    of the last output item. With ``last_message_only``, that of the last of those
    messages alone: a structured answer (two joined would be no JSON) and a batch
    result. The reference does not read a batch result this way yet (prism 0.157.2).
    """
    messages = [item for item in output if data_get(item, "type") == "message"]
    answers = [item for item in messages if data_get(item, "phase") == "final_answer"]
    read = answers or messages or list(output[-1:])
    texts = []
    for item in read[-1:] if last_message_only else read:
        content = data_get(item, "content")
        for part in content if isinstance(content, list) else []:
            text = data_get(part, "text")
            if data_get(part, "type") == "output_text" and isinstance(text, str):
                texts.append(text)
    return "".join(texts)


def phase_of(output: Any) -> str | None:
    """The phase the last message of the output says it is in, or None when it says none."""
    items = output if isinstance(output, list) else []
    messages = [item for item in items if data_get(item, "type") == "message"]
    phase = data_get(messages[-1], "phase") if messages else None
    return phase if isinstance(phase, str) else None
