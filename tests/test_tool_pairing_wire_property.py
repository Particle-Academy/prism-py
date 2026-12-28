"""Wire property: what is sent pairs every result with its own call.

A second, independent check of the tool-call pairing, ported from prism-ts
0.13.0's ``tool-pairing-wire-property`` test. The oracle never re-derives the
mappers' pairing rule and never reads the generator's intent beyond what each
result's own fields can name; it reads the request that was SENT.

OpenAI Responses:
  - a call_id stands again only once the function_call before it has its one
    output, and no function_call has two;
  - each output is sent under a function_call, the nearest one before it with its
    call_id, with the name and arguments of a call its result's fields name: of
    its own step where several have the id. A result naming no call of the
    request is never sent under a function_call;
  - no call (by name and arguments) and no result is dropped.
Anthropic, judging a result by the id it names:
  - an id stands again only once the tool_use before it has its one tool_result,
    and no tool_use has two;
  - each tool_result goes out under the id its result names, and when a call of
    the request has that id, the nearest tool_use before it with that id has the
    name and input of such a call of its own step (never a stored decoy's);
  - no call (by id, name and input) and no result is dropped.
Both: every function_call or tool_use sent with ``{}`` (no valid argument drawn
here is ``{}``) has an output or tool_result under its id after it; user
attributes that would rewrite the message are refused with
``reserved_message_attribute``; a well-formed conversation is never refused.

A second property covers Mistral and OpenAI Chat Completions, which pair by id
alone: a conversation is sent as it is stored, each turn as itself, whatever ids
repeat or are empty. Only one with a malformed call whose id no later result
names is refused, as malformed.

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
DEFAULT_EXAMPLES = 300

_T = TypeVar("_T")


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
    step: int = 0


@dataclass
class _Truth:
    content: str
    tool_call_id: str
    result_id: str | None
    step: int = 0


def _text(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


#: How many conversations of each rare kind are built, after the random ones.
BUILT_EACH = 10
#: The kinds, and on how many of the test's two providers each one counts.
BUILT = {
    "declined_refused": 1,
    "unplaced_refused": 1,
    "switched_placed_sent": 1,
    "stored_malformed_sent": 2,
    "stored_malformed_refused": 2,
    "injected_refused": 2,
}


def _built(kind: str, n: int) -> tuple[list[Message], list[_Truth], list[_Drawn]]:
    """The ``n``th conversation of a rare kind: one turn of one to three calls,
    alternately with and without result ids."""
    count = 1 + n % 3
    chosen = n % count
    broken = kind.startswith("stored_malformed")
    drawn: list[_Drawn] = []
    for k in range(count):
        name = f"f_built_{n}_{k}"
        args: dict[str, Any] = {"q": f"built {n}.{k}"}
        rid = f"call_built_{n}_{k}" if n % 2 else None
        bad = broken and k == chosen
        call = ToolCall(f"id_built_{n}_{k}", name, "{bad" if bad else args, rid)
        drawn.append(_Drawn(call, "resp", name, {} if bad else args, bad, broken, None))
    uses = [
        {
            "type": "tool_use",
            "id": d.call.id,
            "name": d.name,
            "input": "{bad" if d.malformed else d.args,
        }
        for d in drawn
    ]
    fallback, text = {"type": "fallback"}, {"type": "text", "text": "t"}
    additional: dict[str, Any] = {}
    if kind == "declined_refused":
        additional["content_blocks"] = [*uses[: chosen + 1], fallback, text, *uses[chosen + 1 :]]
    elif kind == "unplaced_refused":
        left = [use for k, use in enumerate(uses) if k != chosen]
        additional["content_blocks"] = [fallback, text, *left]
    elif kind == "switched_placed_sent":
        additional["content_blocks"] = [text, fallback, *uses]
    elif broken:
        additional["content_blocks"] = [text, *uses]
        additional["output_items"] = [
            {
                "type": "function_call",
                "id": d.call.id,
                "call_id": d.call.result_id or d.call.id,
                "name": d.name,
                "arguments": "{bad" if d.malformed else _text(d.args),
            }
            for d in drawn
        ]
    truth = [
        _Truth(
            f"Tool call arguments for tool {d.name} are not valid JSON"
            if d.malformed and kind == "stored_malformed_sent"
            else f"res built {n}.{k}",
            d.call.id,
            d.call.result_id,
        )
        for k, d in enumerate(drawn)
    ]
    # The malformed call is refused because nothing answers it.
    unanswered = kind == "stored_malformed_refused"
    injection = dict(INJECTIONS[n % len(INJECTIONS)]) if kind == "injected_refused" else {}
    messages: list[Message] = [
        UserMessage("q", [], injection),
        AssistantMessage("t", [d.call for d in drawn], additional),
        ToolResultMessage(
            [
                ToolResult(d.call.id, d.name, d.args, t.content, t.result_id)
                for d, t in zip(drawn, truth, strict=True)
                if not (unanswered and d.malformed)
            ]
        ),
        UserMessage("end"),
    ]
    return messages, truth, drawn


def _paired(
    sent: Sequence[tuple[bool, str, dict[str, Any]]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any] | None]], list[str]]:
    """What was sent, in order: whether each is a call, its id, and the item. Every
    result with the nearest call before it under its id, and what is wrong."""
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    wrong: list[str] = []
    latest: dict[str, dict[str, Any]] = {}
    answered: set[str] = set()
    for is_a_call, own_id, item in sent:
        if is_a_call:
            if own_id in latest and own_id not in answered:
                wrong.append("a call under the id of a call that has no result yet")
            latest[own_id] = item
            answered.discard(own_id)
        else:
            if own_id in answered:
                wrong.append("two results for one call")
            pairs.append((item, latest.get(own_id)))
            answered.add(own_id)
    return pairs, wrong


@pytest.mark.parametrize(
    ("order", "under", "wrong"),
    [
        ("A1 a", [1], 0),
        ("A1 a A2 a", [1, 2], 0),
        ("A1 B2 b a A3 a", [2, 1, 3], 0),
        ("A1 A2 a a", [2, 2], 2),
        ("A1 A2 a", [2], 1),
        ("A1 a a A2", [1, 1], 1),
        ("a A1", [None], 0),
        ("a a", [None, None], 1),
    ],
)
def test_the_check_reads_each_result_under_the_nearest_call_before_it(
    order: str, under: list[int | None], wrong: int
) -> None:
    sent = [(w[0].isupper(), w[0].lower(), {"n": int(w[1:] or 0)}) for w in order.split()]
    pairs, faults = _paired(sent)
    assert [call and call["n"] for _, call in pairs] == under
    assert len(faults) == wrong


def _placed_after_fallback(body: dict[str, Any]) -> bool:
    """Whether an assistant message of the sent body holds a fallback block and a
    tool_use, every tool_use of it after its last fallback block."""
    for message in body["messages"]:
        blocks = message.get("content")
        if message.get("role") != "assistant" or not isinstance(blocks, list):
            continue
        kinds = [block.get("type") for block in blocks if isinstance(block, dict)]
        if "fallback" in kinds and "tool_use" in kinds:
            last = len(kinds) - 1 - kinds[::-1].index("fallback")
            if "tool_use" not in kinds[:last]:
                return True
    return False


def _malformed_sent_as_empty(provider: str, body: dict[str, Any], calls: list[_Drawn]) -> bool:
    """Whether the sent body carries a call named as a malformed call, sent with ``{}``."""
    names = {drawn.name for drawn in calls if drawn.malformed}
    if provider == "openai":
        return any(
            item.get("type") == "function_call"
            and item.get("name") in names
            and item.get("arguments") == "{}"
            for item in body["input"]
        )
    return any(
        isinstance(block, dict)
        and block.get("type") == "tool_use"
        and block.get("name") in names
        and block.get("input") == {}
        for message in body["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
    )


def test_openai_and_anthropic_pair_every_result_with_its_own_call() -> None:
    seed = _setting("PRISM_WIRE_PROPERTY_SEED", DEFAULT_SEED)
    examples = _setting("PRISM_WIRE_PROPERTY_EXAMPLES", DEFAULT_EXAMPLES)
    draw = _Draw(seed)
    rnd, pick = draw.rnd, draw.pick
    stats = dict(
        sent=0,
        refused=0,
        clean_sent=0,
        stored_malformed_sent=0,
        stored_malformed_refused=0,
        injected_refused=0,
        declined_refused=0,
        unplaced_refused=0,
        switched_placed_sent=0,
        id_again_sent=0,
    )
    # Its own stream, so the conversations drawn before this shape existed are
    # drawn the same.
    decline_rnd = _mulberry32(seed ^ 0x0DEC11ED)
    fails: list[str] = []
    ran = 0
    #: The conversations in which a sent result was found under its call.
    paired: dict[str, set[int]] = {"openai": set(), "anthropic": set()}
    #: The rare kinds, built after the random conversations, and how many counted.
    to_build = [(kind, n) for kind in BUILT for n in range(BUILT_EACH)]
    built = dict.fromkeys(BUILT, 0)

    for i in range(examples + len(to_build)):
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
        # Whether a well-formed conversation's stored blocks put a call's own
        # tool_use ahead of the fallback block: the declining model's call,
        # which Anthropic must refuse, sending nothing.
        declined = False
        # Whether a well-formed conversation stores a fallback block and leaves one
        # of the turn's own calls out of the stored blocks: the shape an earlier
        # version stored, which Anthropic must refuse, sending nothing.
        unplaced = False
        # Whether it stores a fallback block at all, and whether every turn that
        # does holds each of its calls after the last one.
        switched = False
        all_placed = True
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
                        step,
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
                    decoy_input = {"d": 2} if target.malformed else target.args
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
                                "input": decoy_input,
                            }
                        )
                    elif kind == "id":
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": pick([*POOL, fresh("toolu_")]),
                                "name": target.name,
                                "input": decoy_input,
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
                # A well-formed turn's calls are the serving model's: a tool_use
                # ahead of the last fallback block is a declining model's. So in
                # a clean turn the fallback block goes before the first
                # tool_use, but now and then the shape is kept, and must be
                # refused.
                fallback_at = next(
                    (n for n, b in enumerate(blocks) if b.get("type") == "fallback"), -1
                )
                first_use = next(
                    (n for n, b in enumerate(blocks) if b.get("type") == "tool_use"), -1
                )
                if clean and fallback_at != -1 and first_use != -1 and first_use < fallback_at:
                    if decline_rnd() < 0.3:
                        declined = True
                    else:
                        blocks.insert(first_use, blocks.pop(fallback_at))
                uses = sum(b.get("type") == "tool_use" for b in blocks)
                if clean and fallback_at != -1 and uses < len(calls):
                    unplaced = True
                if clean and fallback_at != -1:
                    last = max(n for n, b in enumerate(blocks) if b.get("type") == "fallback")
                    after = {b["id"] for b in blocks[last + 1 :] if b.get("type") == "tool_use"}
                    switched = True
                    all_placed = all_placed and after == {drawn.call.id for drawn in calls}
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
                truth.append(_Truth(content, drawn.call.id, result_id, step))
                results.append(
                    ToolResult(drawn.call.id, drawn.name, drawn.args, content, result_id)
                )
            if not clean and rnd() < 0.25:
                content = f"stray {i}.{step}"
                stray_target = pick(calls) if rnd() < 0.5 else None
                tool_call_id = fresh("ghost_") if stray_target is None else stray_target.call.id
                result_id = pick([*POOL, None, fresh("gr_")])
                truth.append(_Truth(content, tool_call_id, result_id, step))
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
        kind = ""
        if i >= examples:
            # Built instead of drawn, so that a rare kind does not depend on the seed.
            kind, n = to_build[i - examples]
            at = f"built conversation {kind} {n}"
            messages, truth, all_calls = _built(kind, n)
            clean = kind in ("declined_refused", "unplaced_refused", "switched_placed_sent")
            injected = kind == "injected_refused"
            stored_malformed = kind.startswith("stored_malformed")
            declined = kind == "declined_refused"
            unplaced = kind == "unplaced_refused"
            switched = clean
            all_placed = kind == "switched_placed_sent"
        before = dict(stats)

        def is_call(name: Any, args: str, drawn: _Drawn) -> bool:
            return name == drawn.name and args == _text(drawn.args)

        def of_its_step(named: list[_Drawn], t: _Truth) -> list[_Drawn]:
            """The calls of the latest step that has one, no later than the result's own."""
            steps = [d.step for d in named if d.step <= t.step]
            return [d for d in named if d.step == max(steps, default=-1)]

        def named_by(t: _Truth, all_calls: list[_Drawn] = all_calls) -> list[_Drawn]:
            named = [d for d in all_calls if d.call.id == t.tool_call_id]
            if t.result_id is None:
                return of_its_step(named, t)
            narrowed = [
                d
                for d in named
                if t.result_id
                in (d.call.result_id, d.call.id, d.stored_call_id if d.stored else None)
            ]
            return of_its_step(narrowed or named, t)

        for provider in ("openai", "anthropic"):
            out = send(provider, messages)
            if injected and out.refused != "reserved_message_attribute":
                fails.append(f"{at} {provider}: attributes rewriting a message were not refused")
                continue
            if provider == "anthropic" and declined:
                if out.refused != "unreplayable_stored_content" or out.requests > 0:
                    fails.append(
                        f"{at} anthropic: a call whose tool_use is ahead of the fallback block "
                        f"was not refused before sending ({out.refused})"
                    )
                else:
                    stats["declined_refused"] += 1
                continue
            if provider == "anthropic" and unplaced:
                if out.refused != "unreplayable_stored_content" or out.requests > 0:
                    fails.append(
                        f"{at} anthropic: a switched turn with a call its stored blocks leave out "
                        f"was not refused before sending ({out.refused})"
                    )
                else:
                    stats["unplaced_refused"] += 1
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
            stats["sent"] += 1
            if clean:
                stats["clean_sent"] += 1
                if (
                    provider == "anthropic"
                    and switched
                    and all_placed
                    and _placed_after_fallback(out.body)
                ):
                    stats["switched_placed_sent"] += 1
            if stored_malformed and _malformed_sent_as_empty(provider, out.body, all_calls):
                stats["stored_malformed_sent"] += 1
            if provider == "openai":
                wire = out.body["input"]
                fcalls = [item for item in wire if item.get("type") == "function_call"]
                outputs = [item for item in wire if item.get("type") == "function_call_output"]

                def args_of(item: dict[str, Any]) -> str:
                    return _text(json.loads(str(item["arguments"])))

                call_ids = [_text(item.get("call_id")) for item in fcalls]
                stats["id_again_sent"] += len(set(call_ids)) != len(call_ids)
                pairs, wrong = _paired(
                    [
                        (item["type"] == "function_call", _text(item.get("call_id")), item)
                        for item in wire
                        if item.get("type") in ("function_call", "function_call_output")
                    ]
                )
                fails.extend(f"{at} openai: {what}" for what in wrong)
                for output, under in pairs:
                    answers = next((t for t in truth if t.content == output["output"]), None)
                    if answers is None:
                        fails.append(f"{at} openai: an output no result produced")
                        continue
                    named = named_by(answers)
                    if not named:
                        if under is not None:
                            fails.append(
                                f"{at} openai: {output['output']}, naming no call, sent under {under}"
                            )
                        continue
                    if under is None:
                        fails.append(f"{at} openai: {output['output']} sent under no function_call")
                        continue
                    if not any(is_call(under.get("name"), args_of(under), d) for d in named):
                        fails.append(
                            f"{at} openai: {output['output']} paired with a call its fields do not name {under}"
                        )
                    else:
                        paired["openai"].add(i)
                for drawn in all_calls:
                    if not any(is_call(item.get("name"), args_of(item), drawn) for item in fcalls):
                        fails.append(f"{at} openai: a call was dropped")
                for item in fcalls:
                    if args_of(item) == "{}" and not any(under is item for _, under in pairs):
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
                stats["id_again_sent"] += len(set(use_ids)) != len(use_ids)
                pairs, wrong = _paired(
                    [
                        (b["type"] == "tool_use", _text(b.get("id", b.get("tool_use_id"))), b)
                        for b in blocks_sent
                        if b.get("type") in ("tool_use", "tool_result")
                    ]
                )
                fails.extend(f"{at} anthropic: {what}" for what in wrong)
                for result, use in pairs:
                    answers = next((t for t in truth if t.content == result["content"]), None)
                    if answers is None:
                        fails.append(f"{at} anthropic: a tool_result no result produced")
                        continue
                    if result["tool_use_id"] != answers.tool_call_id:
                        fails.append(
                            f"{at} anthropic: {result['content']} sent under another id than it names"
                        )
                        continue
                    named = of_its_step(
                        [d for d in all_calls if d.call.id == answers.tool_call_id], answers
                    )
                    if not named:
                        continue
                    if use is None or not any(
                        is_call(use.get("name"), _text(use.get("input")), d) for d in named
                    ):
                        fails.append(
                            f"{at} anthropic: {result['content']} paired with {use}, not a call with the id it names"
                        )
                    else:
                        paired["anthropic"].add(i)
                for drawn in all_calls:
                    if not any(
                        b.get("id") == drawn.call.id
                        and is_call(b.get("name"), _text(b.get("input")), drawn)
                        for b in uses
                    ):
                        fails.append(f"{at} anthropic: a call was dropped")
                for t in truth:
                    if not any(r["content"] == t.content for r in tool_results):
                        fails.append(f"{at} anthropic: a result was dropped")
                for sent_use in uses:
                    if _text(sent_use.get("input")) == "{}" and not any(
                        under is sent_use for _, under in pairs
                    ):
                        fails.append(
                            f"{at} anthropic: {sent_use} sent with {{}} though no tool_result answers it"
                        )
        ran += 1
        if kind:
            built[kind] += stats[kind] - before[kind]

    assert fails[:10] == []
    assert ran == examples + len(to_build)
    assert built == {kind: BUILT_EACH * providers for kind, providers in BUILT.items()}
    if examples >= DEFAULT_EXAMPLES:
        assert stats["sent"] > examples / 4, stats
        assert stats["refused"] > 0, stats
        assert stats["clean_sent"] > examples / 4, stats
        assert stats["stored_malformed_sent"] > 0, stats
        assert stats["stored_malformed_refused"] > 0, stats
        assert stats["injected_refused"] > 0, stats
        assert stats["declined_refused"] > 0, stats
        assert stats["unplaced_refused"] > 0, stats
        assert stats["switched_placed_sent"] > 0, stats
        assert stats["id_again_sent"] > 0, stats


def _steps(messages: Sequence[Message]) -> list[tuple[list[str], list[str]]]:
    """The conversation's steps: the assistant turns up to the next tool result,
    and the tool results after them up to the next turn that calls a tool, as
    the call ids and result ids they hold."""
    steps: list[tuple[list[str], list[str]]] = [([], [])]
    answered = False
    for message in messages:
        if isinstance(message, AssistantMessage):
            if answered and message.tool_calls:
                steps.append(([], []))
                answered = False
            steps[-1][0].extend(call.id for call in message.tool_calls)
        elif isinstance(message, ToolResultMessage):
            answered = True
            steps[-1][1].extend(result.tool_call_id for result in message.tool_results)
    return steps


def _has_a_malformed_call_nothing_later_names(messages: Sequence[Message]) -> bool:
    named: set[str] = set()
    for message in reversed(messages):
        if isinstance(message, ToolResultMessage):
            named.update(result.tool_call_id for result in message.tool_results)
        elif isinstance(message, AssistantMessage):
            bad = [call.id for call in message.tool_calls if call.arguments == "{bad"]
            if not named.issuperset(bad):
                return True
    return False


def _repeats_across_steps(messages: Sequence[Message]) -> bool:
    seen: set[str] = set()
    for calls, _ in _steps(messages):
        if seen & set(calls):
            return True
        seen |= set(calls)
    return False


def _built_repeat(n: int) -> list[Message]:
    """The ``n``th conversation with one call id twice in a turn: next to each other
    or with another call between, and with both results, one or none."""
    ids = ["call_a", "call_b", "call_a"] if n % 2 else ["call_a", "call_a"]
    calls = [ToolCall(call_id, "f", {"q": f"built {n}.{k}"}) for k, call_id in enumerate(ids)]
    results = [
        ToolResult(call.id, "f", {}, f"res built {n}.{k}")
        for k, call in enumerate(calls)
        if k < n % 3 or call.id == "call_b"
    ]
    messages: list[Message] = [UserMessage("q"), AssistantMessage("", calls)]
    if results:
        messages.append(ToolResultMessage(results))
    return [*messages, UserMessage("end")]


def test_mistral_and_chat_completions_pair_turn_by_turn() -> None:
    seed = _setting("PRISM_WIRE_PROPERTY_SEED", DEFAULT_SEED)
    examples = _setting("PRISM_WIRE_PROPERTY_EXAMPLES", DEFAULT_EXAMPLES)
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
        repeated_across_steps_sent=0,
        ambiguous_malformed_sent=0,
        result_ids_sent=0,
        injected_refused=0,
    )
    ran = 0
    #: The conversations in which every sent result was found in its call's turn.
    paired: dict[str, set[int]] = {"mistral": set(), "chat_completions": set()}
    #: How often a turn built with one id twice was sent.
    built = 0

    for i in range(examples + BUILT_EACH):
        messages: list[Message] = [UserMessage("q")]
        turns: list[dict[str, list[tuple[str, ...]]]] = []
        injected = ambiguous_malformed = malformed_answered = repeated_in_turn = has_result_ids = (
            False
        )
        for step in range(1 + int(rnd() * 3)):
            count = 1 + int(rnd() * 3)
            if rnd() < 0.3:
                ids = [turn_ids[int(rnd() * len(turn_ids))] for _ in range(count)]
            else:
                ids = draw.shuffle(list(turn_ids))[:count]
            if len(set(ids)) < len(ids):
                repeated_in_turn = True
            turn: dict[str, list[tuple[str, ...]]] = {"calls": [], "results": []}
            calls: list[ToolCall] = []
            results: list[ToolResult] = []
            drawn: list[tuple[str, bool, bool]] = []
            for k, call_id in enumerate(ids):
                malformed = rnd() < 0.25
                args = {"q": f"{i}.{step}.{k}"}
                name = "f" if rnd() < 0.5 else "g"
                if malformed:
                    # A name of its own, so that the text answering it is unique.
                    name = f"{name}_{i}_{step}_{k}"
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
                    content = (
                        f"Tool call arguments for tool {name} are not valid JSON"
                        if malformed
                        else f"res {i}.{step}.{k}"
                    )
                    result_id = result_ids[int(rnd() * len(result_ids))]
                    if result_id is not None:
                        has_result_ids = True
                    results.append(
                        ToolResult(
                            call_id, name, {} if malformed else args, content, result_id or None
                        )
                    )
                    turn["results"].append((call_id, content))
            for call_id, malformed, _ in drawn:
                if not malformed:
                    continue
                shared = sum(1 for other in drawn if other[0] == call_id) > 1
                named = any(other[0] == call_id and other[2] for other in drawn)
                if shared and named:
                    ambiguous_malformed = True
                if not shared and named:
                    malformed_answered = True
            messages.append(AssistantMessage("", calls))
            if results:
                messages.append(ToolResultMessage(draw.shuffle(results)))
            inject = rnd() < 0.05
            injected = injected or inject
            messages.append(
                UserMessage(
                    f"q{step}", [], dict(INJECTIONS[int(rnd() * len(INJECTIONS))]) if inject else {}
                )
            )
            turns.append(turn)

        at = f"turn-by-turn conversation {i} (replay: PRISM_WIRE_PROPERTY_SEED={seed} PRISM_WIRE_PROPERTY_EXAMPLES={i + 1})"
        if i >= examples:
            # Built instead of drawn, so that this kind does not depend on the seed.
            at = f"built turn-by-turn conversation {i - examples}"
            messages = _built_repeat(i - examples)
            turns = [
                {
                    "calls": [
                        (call.id, call.name, _text(call.arguments))
                        for message in messages
                        if isinstance(message, AssistantMessage)
                        for call in message.tool_calls
                    ],
                    "results": [
                        (result.tool_call_id, str(result.result))
                        for message in messages
                        if isinstance(message, ToolResultMessage)
                        for result in message.tool_results
                    ],
                }
            ]
            injected = ambiguous_malformed = malformed_answered = False
            repeated_in_turn, has_result_ids = True, False
        before = stats["repeated_in_turn_sent"]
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
            # Read from the conversation as given: what it holds that no
            # request may carry, and the codes that may say so.
            allowed: set[str] = set()
            if _has_a_malformed_call_nothing_later_names(messages):
                allowed.add("malformed_tool_call_arguments")
            if out.refused is not None:
                stats["refused"] += 1
                if out.requests > 0:
                    fails.append(f"{at} {provider}: refused after sending")
                if out.refused not in allowed:
                    fails.append(
                        f"{at} {provider}: refused with {out.refused}, though it may be refused only with {sorted(allowed)}"
                    )
                continue
            assert out.body is not None
            stats["sent"] += 1
            if ambiguous_malformed:
                stats["ambiguous_malformed_sent"] += 1
            if repeated_in_turn:
                stats["repeated_in_turn_sent"] += 1
            if malformed_answered:
                stats["malformed_answered_sent"] += 1
            if _repeats_across_steps(messages):
                stats["repeated_across_steps_sent"] += 1
            if has_result_ids:
                stats["result_ids_sent"] += 1
            if allowed:
                fails.append(
                    f"{at} {provider}: sent although it may be sent only refused with {sorted(allowed)}"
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
            for index, turn in enumerate(turns):
                got = sent_turns[index]
                for part in ("calls", "results"):
                    if sorted(got[part]) != sorted(turn[part]):
                        fails.append(
                            f"{at} {provider}: turn {index} {part} {sorted(got[part])}, expected {sorted(turn[part])}"
                        )
            if any(turn["results"] for turn in turns):
                paired[provider].add(i)
        ran += 1
        if i >= examples:
            built += stats["repeated_in_turn_sent"] - before

    assert fails[:10] == []
    assert ran == examples + BUILT_EACH
    assert built == BUILT_EACH * 2
    if examples >= DEFAULT_EXAMPLES:
        assert stats["refused"] > 0, stats
        assert stats["malformed_answered_sent"] > examples / 10, stats
        assert stats["repeated_in_turn_sent"] > 0, stats
        assert stats["repeated_across_steps_sent"] > 0, stats
        assert stats["ambiguous_malformed_sent"] > 0, stats
        assert stats["result_ids_sent"] > examples / 4, stats
        assert stats["injected_refused"] > 0, stats
