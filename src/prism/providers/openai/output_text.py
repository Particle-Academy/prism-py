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
    result.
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
