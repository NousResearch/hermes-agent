"""Regression coverage for #181213: the assistant-tail anchor must price each row once, not once per candidate.

``_assistant_anchored_cut`` tries the visible assistant rows of the last reply turn earliest first. Each rejected
candidate used to sum (and so price) the whole ``[new_cut, cut)`` span again, so one long tool-heavy reply was
priced quadratically: a 1000-step reply was priced 753000 times. The spans all end at ``cut``, so one prefix-sum
pass answers every candidate. Pinned here:

* the reporter's scenario: price calls grow linearly with the transcript, and the planned cut is unchanged;
* a differential check of the anchor helper against the per-span definition on seeded random transcripts;
* a reply whose span holds no tool call is still returned without pricing any row, as before.
"""

from __future__ import annotations

import random
from unittest.mock import patch

from agent.compaction._cut_planner import _assistant_anchored_cut, plan_compaction_cut
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.cut_plan import (
    align_boundary_backward,
    find_last_assistant_idx,
    is_real_user_turn,
)
from agent.compaction.transcript_anchors import _reply_turn_start_candidates


def _long_reply(steps: int) -> list[dict]:
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "investigate"},
    ]
    for i in range(steps):
        call = {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
        messages += [
            {"role": "assistant", "content": f"step {i}", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "0:" + "a" * 300},
        ]
    messages += [
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "CURRENT"},
    ]
    return messages


def _compressor() -> ContextCompressor:
    with patch(
        "agent.compaction.context_compressor.get_model_context_length",
        return_value=128_000,
    ):
        return ContextCompressor(
            model="test/model",
            threshold_percent=0.75,
            protect_first_n=3,
            protect_last_n=20,
            quiet_mode=True,
        )


def test_long_tool_reply_is_priced_once_per_row_not_once_per_candidate() -> None:
    """The reporter's 1000-step reply: stock priced 753000 rows, and the cut is the one the plain pricer gives."""
    cc = _compressor()
    messages = _long_reply(1000)
    row_pricer = cc._tail_row_pricer(messages)
    calls: list[int] = []
    started: list[int] = []

    def counting(i: int) -> int:
        calls.append(i)
        return row_pricer(i)

    def starting(i: int) -> int:
        started.append(i)
        return row_pricer(i)

    fact = plan_compaction_cut(messages, cc.policy, price=counting, head_end=3)
    plain = plan_compaction_cut(messages, cc.policy, price=starting, head_end=3)
    assert fact == plain
    assert fact.tail_start == 1503
    # The tail walk prices rows one by one; every later pass (including the anchor) is at most a couple per row.
    assert len(calls) <= 4 * len(messages)
    assert len(started) == len(calls)


def _reference_anchor(
    messages, cut, head_end, price, *, allow_split_turn, soft_ceiling, is_summary
):
    """The per-candidate definition: recompute each span's tool-call and price sums from scratch."""
    last_asst = find_last_assistant_idx(messages, head_end, is_summary=is_summary)
    if last_asst < 0:
        return cut
    for anchor in _reply_turn_start_candidates(
        list(messages),
        last_asst,
        is_summary,
        lower_bound=head_end,
        is_real_user=is_real_user_turn,
    ):
        if anchor >= cut:
            return cut
        new_cut = max(align_boundary_backward(messages, anchor), head_end + 1)
        if not (
            new_cut < cut
            and allow_split_turn
            and any(messages[i].get("tool_calls") for i in range(new_cut, cut))
            and sum(map(price, range(new_cut, cut))) > soft_ceiling
        ):
            return new_cut
    return cut


def _random_reply_turn(rng: random.Random) -> list[dict]:
    messages: list[dict] = [{"role": "user", "content": "head"}]
    if rng.random() < 0.8:
        messages.append({"role": "user", "content": "real user request"})
    for round_no in range(rng.randint(1, 8)):
        assistant: dict = {"role": "assistant", "content": None}
        if rng.random() < 0.75:
            assistant["content"] = f"part {round_no}" if rng.random() < 0.8 else ""
        if rng.random() < 0.85:
            call = {
                "id": f"c{round_no}",
                "type": "function",
                "function": {"name": "t", "arguments": "{}"},
            }
            assistant["tool_calls"] = [call]
            messages.append(assistant)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": "r" * rng.randint(0, 60),
                }
            )
        else:
            messages.append(assistant)
    if rng.random() < 0.7:
        messages.append({"role": "assistant", "content": "final reply"})
    if rng.random() < 0.5:
        messages.append({"role": "user", "content": "later question"})
    return messages


def test_anchor_matches_per_span_definition_on_seeded_transcripts() -> None:
    rng = random.Random(181213)
    is_summary = ContextCompressor._is_context_summary_message
    judged = 0
    for _ in range(400):
        messages = _random_reply_turn(rng)
        costs = [rng.choice([0, 1, 5, 30, 200]) for _ in messages]

        def price(i: int, c: list[int] = costs) -> int:
            return c[i]

        cut = rng.randint(1, len(messages))
        head_end = rng.randint(0, min(2, len(messages) - 1))
        kwargs = {
            "allow_split_turn": rng.random() < 0.8,
            "soft_ceiling": rng.choice([0, 10, 50, 400]),
        }
        got = _assistant_anchored_cut(
            messages, cut, head_end, price, is_summary=is_summary, **kwargs
        )
        want = _reference_anchor(
            messages, cut, head_end, price, is_summary=is_summary, **kwargs
        )
        assert got == want, (messages, cut, head_end, kwargs)
        if kwargs["allow_split_turn"] and cut > head_end + 1:
            judged += 1
    assert judged > 200


def test_short_tool_reply_after_long_history_does_not_price_the_history() -> None:
    """5000 earlier user/assistant pairs + a short tool reply: only the rows of the candidate span are priced.

    Before the pass started at the earliest candidate, it began at ``head_end + 1`` and priced 10003 rows where the
    stock per-span definition priced 2 (rows 10002 and 10003); the cut was the same in both."""
    rows: list[dict] = [{"role": "user", "content": "head"}]
    for i in range(5_000):
        rows += [
            {"role": "user", "content": str(i)},
            {"role": "assistant", "content": "done"},
        ]
    rows += [
        {"role": "user", "content": "recent tool request"},
        {
            "role": "assistant",
            "content": "looking up",
            "tool_calls": [
                {
                    "id": "recent",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "content": "tool result", "tool_call_id": "recent"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "new request"},
    ]
    calls: list[int] = []
    kwargs = {
        "allow_split_turn": True,
        "soft_ceiling": 100,
        "is_summary": lambda _row: False,
    }

    cut = _assistant_anchored_cut(
        rows, 10_004, 0, lambda i: calls.append(i) or 20, **kwargs
    )
    want = _reference_anchor(rows, 10_004, 0, lambda i: 20, **kwargs)
    assert cut == want == 10_002
    # Span [10002, 10004): two rows, on par with the 2 calls the stock definition made.
    assert sorted(set(calls)) == [10_002, 10_003]
    assert len(calls) <= 4


def test_reply_without_tool_calls_in_its_span_prices_nothing() -> None:
    """No candidate is rejected, so the anchor never needs the span prices (same as before the fix)."""
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "VISIBLE REPLY"},
        {"role": "user", "content": "q2"},
    ]
    calls: list[int] = []
    cut = _assistant_anchored_cut(
        messages,
        2,
        0,
        lambda i: calls.append(i) or 10,
        allow_split_turn=True,
        soft_ceiling=0,
        is_summary=ContextCompressor._is_context_summary_message,
    )
    assert cut == 1
    assert calls == []
