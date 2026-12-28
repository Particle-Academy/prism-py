"""Provider replies carrying one tool call whose name is given, stream and not."""

from __future__ import annotations

import json
from typing import Any

from prism.http import HttpRequest, HttpResponse, HttpStreamResponse

ABSENT = object()


def _named(fields: dict[str, Any], name: Any) -> dict[str, Any]:
    return fields if name is ABSENT else {**fields, "name": name}


def body(route: str, name: Any, finish: str) -> dict[str, Any]:
    if route == "anthropic":
        return {
            "id": "msg_1",
            "model": "m",
            "content": [_named({"type": "tool_use", "id": "toolu_1", "input": {"q": "a"}}, name)],
            "stop_reason": finish,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    if route == "openai":
        item = _named({"type": "function_call", "id": "fc_1", "call_id": "call_1"}, name)
        item["arguments"] = '{"q":"a"}'
        return {
            "id": "r",
            "model": "m",
            "status": "completed",
            "output": [item],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    function = _named({"arguments": '{"q":"a"}'}, name)
    return {
        "id": "c",
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": function}],
                },
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


def frames(route: str, name: Any) -> str:
    events: list[dict[str, Any]]
    if route == "anthropic":
        events = [
            {
                "type": "message_start",
                "message": {"id": "msg_1", "model": "m", "usage": {"input_tokens": 1}},
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": _named({"type": "tool_use", "id": "toolu_1", "input": {}}, name),
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"q":"a"}'},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 1},
            },
            {"type": "message_stop"},
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    if route == "openai":
        item = _named({"type": "function_call", "id": "fc_1", "call_id": "call_1"}, name)
        item["arguments"] = '{"q":"a"}'
        events = [
            {"type": "response.created", "response": {"model": "m"}},
            {"type": "response.output_item.done", "item_id": "fc_1", "item": item},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            },
        ]
        return "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    function = _named({"arguments": '{"q":"a"}'}, name)
    events = [
        {
            "id": "c",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": function}
                        ],
                    },
                }
            ],
        },
        {
            "id": "c",
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    ]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


class Reply:
    def __init__(self, route: str, name: Any, finish: str = "stop") -> None:
        self.route, self.name, self.finish = route, name, finish

    def send(self, request: HttpRequest) -> HttpResponse:
        payload = json.dumps(body(self.route, self.name, self.finish)).encode("utf-8")
        return HttpResponse(status=200, headers={}, body=payload)

    def stream(self, request: HttpRequest) -> HttpStreamResponse:
        return HttpStreamResponse(
            status=200, headers={}, chunks=iter([frames(self.route, self.name)])
        )
