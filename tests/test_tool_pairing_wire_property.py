"""Wire property: what is sent pairs every result with its own call.

A second, independent check of the tool-call pairing, ported from prism-ts
0.13.0's ``tool-pairing-wire-property`` test. The oracle never re-derives the
mappers' pairing rule and never reads the generator's intent beyond what each
result's own fields can name; it reads the request that was SENT.

OpenAI Responses:
  - no two function_calls, and no two outputs, share a call_id;
  - each output is sent under a function_call with the name and arguments of a
    call its result's fields name, and a result naming no call of the request
    is never sent under a function_call;
  - no call (by name and arguments) and no result is dropped.
Anthropic, judging a result by the id it names:
  - no two tool_use blocks, and no two tool_results, share an id;
  - each tool_result goes out under the id its result names, and when a call of
    the request has that id, the tool_use sent under it has the name and input
    of such a call (never a stored entry under another name);
  - no call (by id, name and input) and no result is dropped.
Both: the unanswered calls sent, counted by arguments, never outnumber the
tool calls made with those arguments, so stored content never carries a call of
its own; every function_call or tool_use sent with ``{}`` (no valid argument drawn
here is ``{}``) has an output or tool_result under its id after it; user
attributes that would rewrite the message are refused with
``reserved_message_attribute``; a well-formed conversation is never refused.

A second property covers Mistral and OpenAI Chat Completions, which pair by id
alone and do not refuse repeated ids: a malformed call is answered on that wire
only when a result of its turn names its id and no other call of the turn has
it; any other malformed call must be refused as malformed; everything else must
be sent, each turn as itself.

CI runs a fixed, bounded range. ``PRISM_WIRE_PROPERTY_SEED`` sets the seed and
``PRISM_WIRE_PROPERTY_EXAMPLES`` how many conversations, for fresh runs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import pytest
from tests.replay_wire import send

from prism.value_objects import ToolCall, ToolResult
from prism.value_objects.messages import AssistantMessage, Message, ToolResultMessage, UserMessage

DEFAULT_SEED = 99
DEFAULT_EXAMPLES = 400
#: Pinned seeds: the fixed seeds CI runs, bounded.
CI_SEEDS = (99, 2026, 12345, 7)

_T = TypeVar("_T")


def _every_reserved_attribute_is_refused(providers: Sequence[str]) -> None:
    """Each reserved attribute, sent on its own, is refused before sending."""
    for provider in providers:
        for attributes in INJECTIONS:
            out = send(provider, [UserMessage("q", [], dict(attributes)), UserMessage("end")])
            assert (out.refused, out.requests) == ("reserved_message_attribute", 0), (
                provider,
                attributes,
            )


def _canonical(value: Any) -> str:
    """Arguments as compared on the wire: decoded when sent as JSON text, as sorted JSON."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return "raw:" + value
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _unanswered_beyond_made(provider: str, messages: Sequence[Message], body: Any) -> list[str]:
    """The arguments under which more unanswered calls were sent than tool calls made.

    Reads only the messages handed in and the body sent. A tool call whose
    arguments are not a mapping may go out as ``{}``, so it counts for that too.
    """
    made: dict[str, int] = {}
    for message in messages:
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls:
                ways = {_canonical(call.arguments)}
                if not isinstance(call.arguments, dict):
                    ways.add(_canonical({}))
                for args in ways:
                    made[args] = made.get(args, 0) + 1
    calls: list[tuple[Any, str]] = []
    answered: set[Any] = set()
    if provider == "openai":
        for item in body.get("input", []):
            if item.get("type") == "function_call":
                calls.append((item.get("call_id"), _canonical(item.get("arguments"))))
            elif item.get("type") == "function_call_output":
                answered.add(item.get("call_id"))
    else:
        for turn in body.get("messages", []):
            content = turn.get("content")
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_use":
                    calls.append((block.get("id"), _canonical(block.get("input"))))
                elif block.get("type") == "tool_result":
                    answered.add(block.get("tool_use_id"))
    sent: dict[str, int] = {}
    for call_id, args in calls:
        if call_id not in answered:
            sent[args] = sent.get(args, 0) + 1
    return [args for args, n in sent.items() if n > made.get(args, 0)]


def _setting(name: str, fallback: int) -> int:
    raw = os.environ.get(name, "")
    if raw == "":
        return fallback
    if not raw.isdigit():
        raise ValueError(f"{name} must be a whole number, got {raw!r}")
    return int(raw)


def _mulberry32(seed: int) -> Callable[[], float]:
    state = seed & 0xFFFFFFFF

    def imul(a: int, b: int) -> int:
        return (a * b) & 0xFFFFFFFF

    def rnd() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return rnd


class _Draw:
    def __init__(self, seed: int) -> None:
        self.rnd = _mulberry32(seed)

    def pick(self, items: Sequence[_T]) -> _T:
        return items[int(self.rnd() * len(items))]

    def shuffle(self, items: list[_T]) -> list[_T]:
        keyed = [(self.rnd(), index, item) for index, item in enumerate(items)]
        return [item for _, _, item in sorted(keyed, key=lambda row: (row[0], row[1]))]


POOL: list[str] = ["a", "b", "c", "", "call_a", "call_b", "fc_a", "fc_b"]

INJECTIONS: list[dict[str, Any]] = [
    {
        "role": "assistant",
        "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "f", "arguments": '{"i":1}'}}
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "a", "name": "f", "input": {"i": 1}}],
    },
    {"role": "tool", "tool_call_id": "call_0"},
    {"type": "function_call", "call_id": "a", "name": "f", "arguments": '{"i":1}'},
    {"content": [{"type": "tool_result", "tool_use_id": "a", "content": "i"}]},
]


@dataclass
class _Drawn:
    call: ToolCall
    shape: str
    name: str
    args: dict[str, Any]
    malformed: bool
    stored: bool
    stored_call_id: str | None


@dataclass
class _Truth:
    content: str
    tool_call_id: str
    result_id: str | None


def _text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _seeds() -> list[int]:
    """The seed set when given, else every CI seed."""
    if os.environ.get("PRISM_WIRE_PROPERTY_SEED", "") != "":
        return [_setting("PRISM_WIRE_PROPERTY_SEED", DEFAULT_SEED)]
    return list(CI_SEEDS)


@pytest.mark.parametrize("seed", _seeds())
def test_openai_and_anthropic_pair_every_result_with_its_own_call(seed: int) -> None:
    _pair_every_result(seed, _setting("PRISM_WIRE_PROPERTY_EXAMPLES", DEFAULT_EXAMPLES))


def _pair_every_result(seed: int, examples: int) -> None:
    draw = _Draw(seed)
    rnd, pick = draw.rnd, draw.pick
    stats = dict(
        sent=0,
        refused=0,
        clean_sent=0,
        stored_malformed_sent=0,
        stored_malformed_refused=0,
        injected_refused=0,
    )
    fails: list[str] = []

    for i in range(examples):
        clean = rnd() < 0.4
        uid = 0

        def fresh(prefix: str, i: int = i) -> str:
            nonlocal uid
            uid += 1
            return f"{prefix}{i}_{uid}"

        messages: list[Message] = []
        truth: list[_Truth] = []
        all_calls: list[_Drawn] = []
        injected = False
        stored_malformed = False
        for step in range(1 + int(rnd() * 2)):
            inject = not clean and step > 0 and rnd() < 0.05
            injected = injected or inject
            messages.append(UserMessage(f"q{step}", [], dict(pick(INJECTIONS)) if inject else {}))
            calls: list[_Drawn] = []
            for k in range(1 + int(rnd() * 3)):
                shape = pick(["resp", "stream", "itemid"])
                call_id = fresh("fc_" if shape == "resp" else "call_") if clean else pick(POOL)
                rid: str | None = (
                    (fresh("call_") if clean else pick([*POOL, None])) if shape == "resp" else None
                )
                if rnd() < 0.2 and calls and not calls[0].malformed:
                    args = calls[0].args
                else:
                    args = {"q": f"{step}.{k}.{int(rnd() * 3)}"}
                name = calls[0].name if rnd() < 0.2 and calls else pick(["f", "g"])
                malformed = not clean and rnd() < 0.15
                stored = rnd() < 0.5
                calls.append(
                    _Drawn(
                        ToolCall(call_id, name, "{bad" if malformed else args, rid),
                        shape,
                        name,
                        {} if malformed else args,
                        malformed,
                        stored,
                        (fresh("call_") if clean else pick(POOL)) if shape == "itemid" else None,
                    )
                )
            items: list[dict[str, Any]] = []
            if rnd() < 0.6:
                if rnd() < 0.5:
                    items.append({"type": "reasoning", "id": f"rs{step}", "summary": []})
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "t"}],
                    }
                )
                for drawn in calls:
                    if not drawn.stored:
                        continue
                    text = "{bad" if drawn.malformed else _text(drawn.args)
                    stored_malformed = stored_malformed or drawn.malformed
                    if drawn.shape == "resp":
                        items.append(
                            {
                                "type": "function_call",
                                "id": drawn.call.id,
                                "call_id": drawn.call.result_id,
                                "name": drawn.name,
                                "arguments": text,
                            }
                        )
                    elif drawn.shape == "stream":
                        items.append(
                            {
                                "type": "function_call",
                                "id": fresh("fc_") if clean else pick(POOL),
                                "call_id": drawn.call.id,
                                "name": drawn.name,
                                "arguments": text,
                            }
                        )
                    else:
                        items.append(
                            {
                                "type": "function_call",
                                "id": drawn.call.id,
                                "call_id": drawn.stored_call_id,
                                "name": drawn.name,
                                "arguments": text,
                            }
                        )
                if not clean and rnd() < 0.3:
                    target = pick(calls)
                    bad = rnd() < 0.3
                    stored_malformed = stored_malformed or bad
                    items.append(
                        {
                            "type": "function_call",
                            "id": pick(POOL),
                            "call_id": pick([*POOL, target.call.result_id or target.call.id]),
                            "name": target.name,
                            "arguments": "{bad" if bad else '{"d":1}',
                        }
                    )
                if rnd() < 0.5:
                    items = draw.shuffle(items)
            additional: dict[str, Any] = {"output_items": items} if items else {}
            if rnd() < 0.6:
                blocks: list[dict[str, Any]] = []
                if rnd() < 0.4:
                    blocks.append({"type": "thinking", "thinking": "Thinking.", "signature": "sig"})
                blocks.append({"type": "text", "text": "t"})
                for drawn in calls:
                    if rnd() >= 0.5:
                        continue
                    stored_malformed = stored_malformed or drawn.malformed
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": drawn.call.id,
                            "name": drawn.name,
                            "input": "{bad" if drawn.malformed else drawn.args,
                        }
                    )
                if not clean and rnd() < 0.5:
                    target = pick(calls)
                    kind = pick(["input", "name", "id", "malformed"])
                    stray_input = {"d": 2} if target.malformed else target.args
                    if kind == "malformed":
                        stored_malformed = True
                    if kind == "input":
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": target.call.id,
                                "name": target.name,
                                "input": {"d": 1},
                            }
                        )
                    elif kind == "name":
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": target.call.id,
                                "name": "other",
                                "input": stray_input,
                            }
                        )
                    elif kind == "id":
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": pick([*POOL, fresh("toolu_")]),
                                "name": target.name,
                                "input": stray_input,
                            }
                        )
                    else:
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": pick([*POOL, target.call.id, fresh("toolu_")]),
                                "name": pick([target.name, "other"]),
                                "input": "{bad",
                            }
                        )
                if rnd() < 0.25:
                    blocks.insert(int(rnd() * (len(blocks) + 1)), {"type": "fallback"})
                if rnd() < 0.5:
                    blocks = draw.shuffle(blocks)
                additional["content_blocks"] = blocks
            messages.append(AssistantMessage("t", [drawn.call for drawn in calls], additional))
            results: list[ToolResult] = []
            for k, drawn in enumerate(calls):
                if not clean and rnd() < 0.15:
                    continue
                content = f"res {i}.{step}.{k}"
                if drawn.shape == "resp":
                    result_id = drawn.call.result_id if rnd() < 0.7 else None
                elif drawn.shape == "itemid" and drawn.stored and items:
                    result_id = drawn.stored_call_id if rnd() < 0.5 else None
                else:
                    result_id = None
                if not clean and rnd() < 0.15:
                    result_id = pick([*POOL, None])
                truth.append(_Truth(content, drawn.call.id, result_id))
                results.append(
                    ToolResult(drawn.call.id, drawn.name, drawn.args, content, result_id)
                )
            if not clean and rnd() < 0.25:
                content = f"stray {i}.{step}"
                stray_target = pick(calls) if rnd() < 0.5 else None
                tool_call_id = fresh("ghost_") if stray_target is None else stray_target.call.id
                result_id = pick([*POOL, None, fresh("gr_")])
                truth.append(_Truth(content, tool_call_id, result_id))
                results.append(
                    ToolResult(
                        tool_call_id,
                        stray_target.name if stray_target else "f",
                        stray_target.args if stray_target else {},
                        content,
                        result_id,
                    )
                )
            messages.append(ToolResultMessage(draw.shuffle(results)))
            all_calls.extend(calls)
        messages.append(UserMessage("end"))

        at = f"conversation {i} (replay: PRISM_WIRE_PROPERTY_SEED={seed} PRISM_WIRE_PROPERTY_EXAMPLES={i + 1})"

        def is_call(name: Any, args: str, drawn: _Drawn) -> bool:
            # A call on the wire: its arguments, under its own name or, when
            # stored content with its id and arguments holds it, the stored
            # name, since a tie never looks at names. A call whose arguments
            # cannot be read is held only by its exact record, so it goes out
            # under its own name.
            if drawn.malformed:
                return name == drawn.name and args == _text(drawn.args)
            return args == _text(drawn.args)

        def unusable(call_id: Any, result_id: Any, responses: bool) -> bool:
            # An empty id is no id: a call or result with no usable id must be
            # refused. On Responses an empty id is usable through a result id.
            return result_id == "" or (call_id == "" and not (responses and result_id is not None))

        def empty_id_on(
            responses: bool, all_calls: list[_Drawn] = all_calls, truth: list[_Truth] = truth
        ) -> bool:
            return any(unusable(d.call.id, d.call.result_id, responses) for d in all_calls) or any(
                unusable(t.tool_call_id, t.result_id, responses) for t in truth
            )

        def named_by(t: _Truth, all_calls: list[_Drawn] = all_calls) -> list[_Drawn]:
            named = [d for d in all_calls if d.call.id == t.tool_call_id]
            if t.result_id is None or t.result_id == "":
                # An empty id is no id: alone it names nothing.
                return named if t.tool_call_id != "" else []
            narrowed = [
                d
                for d in named
                if t.result_id
                in (d.call.result_id, d.call.id, d.stored_call_id if d.stored else None)
            ]
            return narrowed or (named if t.tool_call_id != "" else [])

        for provider in ("openai", "anthropic"):
            out = send(provider, messages)
            if injected and out.refused != "reserved_message_attribute":
                fails.append(f"{at} {provider}: attributes rewriting a message were not refused")
                continue
            if out.refused is not None:
                stats["refused"] += 1
                if injected:
                    stats["injected_refused"] += 1
                if stored_malformed and out.refused == "malformed_tool_call_arguments":
                    stats["stored_malformed_refused"] += 1
                if out.requests > 0:
                    fails.append(f"{at} {provider}: refused after sending")
                if clean:
                    fails.append(
                        f"{at} {provider}: a well-formed conversation was refused with {out.refused}"
                    )
                continue
            assert out.body is not None
            if empty_id_on(provider == "openai"):
                fails.append(f"{at} {provider}: sent although a call or result has no usable id")
                continue
            stats["sent"] += 1
            if clean:
                stats["clean_sent"] += 1
            for args in _unanswered_beyond_made(provider, messages, out.body):
                fails.append(f"{at} {provider}: an unanswered call {args} no tool call made")
            if stored_malformed:
                stats["stored_malformed_sent"] += 1
            if provider == "openai":
                wire = out.body["input"]
                fcalls = [item for item in wire if item.get("type") == "function_call"]
                outputs = [item for item in wire if item.get("type") == "function_call_output"]

                def args_of(item: dict[str, Any]) -> str:
                    return _text(json.loads(str(item["arguments"])))

                call_ids = [_text(item.get("call_id")) for item in fcalls]
                if len(set(call_ids)) != len(call_ids):
                    fails.append(f"{at} openai: two function_calls sent under one call_id")
                output_ids = [_text(item.get("call_id")) for item in outputs]
                if len(set(output_ids)) != len(output_ids):
                    fails.append(f"{at} openai: two outputs sent under one call_id")
                for output in outputs:
                    answers = next((t for t in truth if t.content == output["output"]), None)
                    under = next(
                        (item for item in fcalls if item.get("call_id") == output.get("call_id")),
                        None,
                    )
                    if answers is None:
                        fails.append(f"{at} openai: an output no result produced")
                        continue
                    named = named_by(answers)
                    if not named:
                        # It may answer a stored item that holds no call, never
                        # a call. A stored item with malformed arguments goes
                        # out with {}, as a malformed call does, so the two are
                        # not told apart here.
                        stand_in = under is not None and args_of(under) == "{}" and stored_malformed
                        # Or a call its result id names by call id.
                        by_result_id = under is not None and (
                            under.get("call_id") == answers.result_id
                            or any(
                                is_call(under.get("name"), args_of(under), d)
                                and answers.result_id
                                in (
                                    d.call.result_id or d.call.id,
                                    d.stored_call_id if d.stored else None,
                                )
                                for d in all_calls
                            )
                        )
                        if (
                            under is not None
                            and not stand_in
                            and not by_result_id
                            and any(
                                is_call(under.get("name"), args_of(under), d) for d in all_calls
                            )
                        ):
                            fails.append(
                                f"{at} openai: {output['output']}, naming no call, sent under {under}"
                            )
                        continue
                    if under is None:
                        fails.append(f"{at} openai: {output['output']} sent under no function_call")
                        continue
                    # A stray result may answer a stored item that holds no
                    # call; a result of a call never.
                    # (A stand-in goes out with {}, as a malformed call does.)
                    stray = not any(
                        is_call(under.get("name"), args_of(under), d) for d in all_calls
                    ) or (args_of(under) == "{}" and stored_malformed)
                    if stray and answers.content.startswith("stray "):
                        continue
                    if not any(is_call(under.get("name"), args_of(under), d) for d in named):
                        fails.append(
                            f"{at} openai: {output['output']} paired with a call its fields do not name {under}"
                        )
                for drawn in all_calls:
                    if not any(is_call(item.get("name"), args_of(item), drawn) for item in fcalls):
                        fails.append(f"{at} openai: a call was dropped")
                for item in fcalls:
                    if args_of(item) == "{}" and not any(
                        o.get("call_id") == item.get("call_id") and wire.index(o) > wire.index(item)
                        for o in outputs
                    ):
                        fails.append(
                            f"{at} openai: {item} sent with {{}} though no output answers it"
                        )
                for t in truth:
                    if not any(o["output"] == t.content for o in outputs):
                        fails.append(f"{at} openai: a result was dropped")
            else:
                blocks_sent = [
                    block
                    for message in out.body["messages"]
                    if isinstance(message.get("content"), list)
                    for block in message["content"]
                ]
                uses = [b for b in blocks_sent if b.get("type") == "tool_use"]
                tool_results = [b for b in blocks_sent if b.get("type") == "tool_result"]
                use_ids = [_text(b.get("id")) for b in uses]
                if len(set(use_ids)) != len(use_ids):
                    fails.append(f"{at} anthropic: two tool_use blocks sent under one id")
                result_ids = [_text(b.get("tool_use_id")) for b in tool_results]
                if len(set(result_ids)) != len(result_ids):
                    fails.append(f"{at} anthropic: two tool_results sent under one id")
                for result in tool_results:
                    answers = next((t for t in truth if t.content == result["content"]), None)
                    if answers is None:
                        fails.append(f"{at} anthropic: a tool_result no result produced")
                        continue
                    named = [d for d in all_calls if d.call.id == answers.tool_call_id]
                    if not named:
                        # A result naming no call goes out under the id it names;
                        # any other under the wire id its call was given.
                        if result["tool_use_id"] != answers.tool_call_id:
                            fails.append(
                                f"{at} anthropic: {result['content']}, naming no call, sent under another id than it names"
                            )
                        continue
                    use = next((b for b in uses if b.get("id") == result["tool_use_id"]), None)
                    # A stray result may answer a stored block that holds no
                    # call (it sent under one of the id's wire ids, in order);
                    # a result of a call never.
                    stray = use is not None and not any(
                        is_call(use.get("name"), _text(use.get("input")), d) for d in all_calls
                    )
                    if stray and answers.content.startswith("stray "):
                        continue
                    if use is None or not any(
                        is_call(use.get("name"), _text(use.get("input")), d) for d in named
                    ):
                        fails.append(
                            f"{at} anthropic: {result['content']} paired with {use}, not a call with the id it names"
                        )
                for drawn in all_calls:
                    if not any(is_call(b.get("name"), _text(b.get("input")), drawn) for b in uses):
                        fails.append(f"{at} anthropic: a call was dropped")
                for t in truth:
                    if not any(r["content"] == t.content for r in tool_results):
                        fails.append(f"{at} anthropic: a result was dropped")
                for use in uses:
                    if _text(use.get("input")) == "{}" and not any(
                        r.get("tool_use_id") == use.get("id")
                        and blocks_sent.index(r) > blocks_sent.index(use)
                        for r in tool_results
                    ):
                        fails.append(
                            f"{at} anthropic: {use} sent with {{}} though no tool_result answers it"
                        )

    assert fails[:10] == []
    if examples >= DEFAULT_EXAMPLES:
        assert stats["sent"] > examples / 4, stats
        assert stats["refused"] > 0, stats
        assert stats["clean_sent"] > examples / 4, stats
        assert stats["stored_malformed_sent"] > 0, stats
        assert stats["stored_malformed_refused"] > 0, stats
    # Drawn reserved attributes are rare enough that a seed may draw none: every one is
    # also sent on its own, so the refusal is covered whatever the seed.
    _every_reserved_attribute_is_refused(("openai", "anthropic"))


@pytest.mark.parametrize(
    ("seed", "conversation"),
    [(2026, 185), (2026, 323), (12345, 379)],
    ids=["2026-185", "2026-323", "12345-379"],
)
def test_a_seed_holds_through_a_conversation_it_once_failed(seed: int, conversation: int) -> None:
    """Pinned seeds, whatever seeds CI runs. 2026/185: a result carrying
    arguments under a stored block whose own cannot be read is refused.
    2026/323 and 12345/379: a surplus result under a stored block holding no
    call that shares its id with a call is refused."""
    _pair_every_result(seed, conversation + 1)


@pytest.mark.parametrize("seed", _seeds())
def test_mistral_and_chat_completions_pair_turn_by_turn(seed: int) -> None:
    _turn_by_turn(seed, _setting("PRISM_WIRE_PROPERTY_EXAMPLES", DEFAULT_EXAMPLES))


def _turn_by_turn(seed: int, examples: int) -> None:
    draw = _Draw((seed ^ 0x9E3779B9) & 0xFFFFFFFF)
    rnd = draw.rnd
    turn_ids = ["call_0", "call_1", "call_2", ""]
    result_ids: list[str | None] = [None, None, "r_0", "r_1", "call_0", "call_1", ""]
    fails: list[str] = []
    stats = dict(
        sent=0,
        refused=0,
        malformed_answered_sent=0,
        repeated_in_turn_sent=0,
        ambiguous_malformed_refused=0,
        result_ids_sent=0,
        injected_refused=0,
    )

    for i in range(examples):
        messages: list[Message] = [UserMessage("q")]
        turns: list[dict[str, list[tuple[str, ...]]]] = []
        must_refuse = injected = ambiguous_malformed = malformed_answered = repeated_in_turn = (
            has_result_ids
        ) = unanswered = False
        for step in range(1 + int(rnd() * 3)):
            count = 1 + int(rnd() * 3)
            if rnd() < 0.3:
                ids = [turn_ids[int(rnd() * len(turn_ids))] for _ in range(count)]
            else:
                ids = draw.shuffle(list(turn_ids))[:count]
            if len(set(ids)) < len(ids):
                repeated_in_turn = True
            turn: dict[str, list[tuple[str, ...]]] = {
                "ids": [(x,) for x in ids],
                "calls": [],
                "results": [],
            }
            calls: list[ToolCall] = []
            results: list[ToolResult] = []
            drawn: list[tuple[str, bool, bool]] = []
            for k, call_id in enumerate(ids):
                malformed = rnd() < 0.25
                args = {"q": f"{i}.{step}.{k}"}
                name = "f" if rnd() < 0.5 else "g"
                call_result_id = result_ids[int(rnd() * len(result_ids))]
                if call_result_id is not None:
                    has_result_ids = True
                calls.append(
                    ToolCall(call_id, name, "{bad" if malformed else args, call_result_id or None)
                )
                answered = rnd() < 0.85
                drawn.append((call_id, malformed, answered))
                turn["calls"].append((call_id, name, _text({} if malformed else args)))
                if answered:
                    content = f"res {i}.{step}.{k}"
                    result_id = result_ids[int(rnd() * len(result_ids))]
                    if result_id is not None:
                        has_result_ids = True
                    results.append(
                        ToolResult(
                            call_id, name, {} if malformed else args, content, result_id or None
                        )
                    )
            # A non-empty id with results in its turn, but fewer than its
            # calls there: which call each answers cannot be known.
            for call_id in set(ids):
                k_calls = sum(1 for other in drawn if other[0] == call_id)
                r_calls = sum(1 for other in drawn if other[0] == call_id and other[2])
                if call_id != "" and 0 < r_calls < k_calls:
                    must_refuse = True
                    if any(other[0] == call_id and other[1] for other in drawn):
                        ambiguous_malformed = True
                # A call nothing answers is refused once every other check passed.
                if call_id != "" and r_calls == 0:
                    unanswered = True
            for call_id, malformed, _ in drawn:
                if not malformed:
                    continue
                shared = sum(1 for other in drawn if other[0] == call_id) > 1
                named = any(other[0] == call_id and other[2] for other in drawn)
                if call_id == "":
                    reached = named and not shared
                else:
                    reached = sum(1 for o in drawn if o[0] == call_id and o[2]) == sum(
                        1 for o in drawn if o[0] == call_id
                    )
                if not reached:
                    must_refuse = True
                if shared and named and call_id == "":
                    ambiguous_malformed = True
                if reached:
                    malformed_answered = True
            messages.append(AssistantMessage("", calls))
            results = draw.shuffle(results)
            # Now and then the step's results are split over two tool-result
            # messages: they are placed together, as one step, all the same.
            cut = (
                1 + int(rnd() * (len(results) - 1))
                if len(results) > 1 and rnd() < 0.4
                else len(results)
            )
            if cut > 0:
                messages.append(ToolResultMessage(results[:cut]))
            if cut < len(results):
                messages.append(ToolResultMessage(results[cut:]))
            # Where ids repeat in the turn, each result goes to the turn's only
            # call with its id, or else to the next call, in order, with its id
            # and tool name that no earlier such result took; when one finds no
            # call so, the results go as the tool-result messages carry them.
            fill: dict[str, int] = {}
            places: list[int] = []
            placed = len(set(ids)) != len(ids)
            for result in results if placed else []:
                same_id = [k for k, call in enumerate(calls) if call.id == result.tool_call_id]
                group = (
                    same_id
                    if len(same_id) == 1
                    else [
                        k
                        for k in same_id
                        if result.tool_name != "" and calls[k].name == result.tool_name
                    ]
                )
                key = (
                    result.tool_call_id
                    if len(same_id) == 1
                    else f"{result.tool_call_id}/{result.tool_name}"
                )
                nth = fill.get(key, 0)
                fill[key] = nth + 1
                if nth >= len(group):
                    placed = False
                    break
                places.append(group[nth])
            sent_results = (
                [r for _p, r in sorted(zip(places, results, strict=True), key=lambda e: e[0])]
                if placed
                else results
            )
            turn["results"] = [(r.tool_call_id, str(r.result)) for r in sent_results]
            # Results naming an id several calls share take them strictly in
            # order; one whose own name or arguments are another call's is
            # refused, as the wire could not say which call it answers.
            for call_id in set(ids):
                if call_id == "":
                    continue
                own = [call for call in calls if call.id == call_id]
                answering = [r for r in sent_results if r.tool_call_id == call_id]
                if len(own) < 2 or len(answering) != len(own):
                    continue
                for nth, result in enumerate(answering):
                    call = own[nth]
                    position = next(k for k, c in enumerate(calls) if c is call)
                    result_args = _text(result.args)
                    # Only absent or {} arguments make no claim: concrete ones
                    # contradict a call whose own cannot be read.
                    if result.tool_name != call.name or (
                        result_args != "{}"
                        and (drawn[position][1] or result_args != _text(call.arguments))
                    ):
                        must_refuse = True
            inject = rnd() < 0.05
            injected = injected or inject
            messages.append(
                UserMessage(
                    f"q{step}", [], dict(INJECTIONS[int(rnd() * len(INJECTIONS))]) if inject else {}
                )
            )
            turns.append(turn)

        at = f"turn-by-turn conversation {i} (replay: PRISM_WIRE_PROPERTY_SEED={seed} PRISM_WIRE_PROPERTY_EXAMPLES={i + 1})"
        for provider in ("mistral", "chat_completions"):
            out = send(provider, messages)
            if injected:
                if out.refused == "reserved_message_attribute" and out.requests == 0:
                    stats["injected_refused"] += 1
                else:
                    fails.append(
                        f"{at} {provider}: attributes rewriting a message were not refused"
                    )
                continue
            # An empty id is no id: a call carrying one is refused as such, first.
            empty_id = any(("",) in turn["ids"] for turn in turns)
            if out.refused is not None:
                stats["refused"] += 1
                if out.requests > 0:
                    fails.append(f"{at} {provider}: refused after sending")
                if empty_id:
                    if out.refused != "invalid_tool_call_id":
                        fails.append(f"{at} {provider}: an empty id refused with {out.refused}")
                    continue
                if must_refuse:
                    expected_codes: tuple[str, ...] = (
                        "malformed_tool_call_arguments",
                        "duplicate_tool_call_id",
                    )
                else:
                    expected_codes = ("unreplayable_stored_content",) if unanswered else ()
                if out.refused not in expected_codes:
                    fails.append(
                        f"{at} {provider}: refused with {out.refused}, though nothing in it must be"
                    )
                elif ambiguous_malformed:
                    stats["ambiguous_malformed_refused"] += 1
                continue
            assert out.body is not None
            if empty_id:
                fails.append(f"{at} {provider}: sent although a call carries an empty id")
                continue
            stats["sent"] += 1
            if malformed_answered:
                stats["malformed_answered_sent"] += 1
            if repeated_in_turn:
                stats["repeated_in_turn_sent"] += 1
            if has_result_ids:
                stats["result_ids_sent"] += 1
            if must_refuse or unanswered:
                fails.append(
                    f"{at} {provider}: sent although it holds a malformed call no result reaches, an id with fewer results than calls, or a call no result answers"
                )
                continue
            sent_turns: list[dict[str, list[tuple[str, ...]]]] = []
            for message in out.body["messages"]:
                if message.get("role") == "assistant" and isinstance(
                    message.get("tool_calls"), list
                ):
                    sent_turns.append(
                        {
                            "calls": [
                                (
                                    str(c["id"]),
                                    str(c["function"]["name"]),
                                    _text(json.loads(str(c["function"]["arguments"]))),
                                )
                                for c in message["tool_calls"]
                            ],
                            "results": [],
                        }
                    )
                elif message.get("role") == "tool" and sent_turns:
                    sent_turns[-1]["results"].append(
                        (str(message["tool_call_id"]), str(message["content"]))
                    )
            if len(sent_turns) != len(turns):
                fails.append(f"{at} {provider}: {len(sent_turns)} turns sent for {len(turns)}")
                continue
            sent_ids = [row[0] for t in sent_turns for row in t["calls"] if row[0] != ""]
            if len(set(sent_ids)) != len(sent_ids):
                fails.append(f"{at} {provider}: two calls sent under one id")
            for index, turn in enumerate(turns):
                got = sent_turns[index]
                shape = [row[1:] for row in got["calls"]]
                if shape != [row[1:] for row in turn["calls"]]:
                    fails.append(
                        f"{at} {provider}: turn {index} calls {got['calls']}, expected {turn['calls']}"
                    )
                    continue
                # The n-th result naming an id reaches the n-th call of the turn with it.
                taken: dict[str, int] = {}
                expected: list[tuple[str, ...]] = []
                turn_ids = [row[0] for row in turn["ids"]]
                for call_id, content in turn["results"]:
                    nth = taken.get(call_id, 0)
                    taken[call_id] = nth + 1
                    positions = [k for k, each in enumerate(turn_ids) if each == call_id]
                    wire = (
                        call_id
                        if nth >= len(positions) or call_id == ""
                        else got["calls"][positions[nth]][0]
                    )
                    expected.append((wire, content))
                if got["results"] != expected:
                    fails.append(
                        f"{at} {provider}: turn {index} results {got['results']}, expected {expected}"
                    )

    assert fails[:10] == []
    if examples >= DEFAULT_EXAMPLES:
        assert stats["refused"] > 0, stats
        assert stats["malformed_answered_sent"] > examples / 10, stats
        assert stats["repeated_in_turn_sent"] > 0, stats
        assert stats["ambiguous_malformed_refused"] > 0, stats
        assert stats["result_ids_sent"] > examples / 4, stats
    _every_reserved_attribute_is_refused(("mistral", "chat_completions"))
