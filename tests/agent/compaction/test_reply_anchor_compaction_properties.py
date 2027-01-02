"""Reply-anchor replay must not undo the compaction it guards (#173645).

Zero-mock: real transcripts through the real ``_ensure_compressed_keeps_last_assistant_reply``.
The engine output is the shape a mid-turn (or preflight) compaction leaves: the summary, the
current request and any in-flight tool round; the previous turn is folded away.
"""

from __future__ import annotations

import json

from hypothesis import example, given, settings
from hypothesis import strategies as st

from agent.compaction.transcript_anchors import _ensure_compressed_keeps_last_assistant_reply
from agent.model_metadata import estimate_messages_tokens_rough
from session_rules.turns import SUMMARY_PREFIX

CLOSER = "All batches handled. Report complete."
FOLLOW_UP = "Now sweep for leftovers."


def _round(cid: str, text: str, payload: str) -> list[dict]:
    return [
        {"role": "assistant", "content": text, "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": "mem0_delete", "arguments": json.dumps({"id": cid})},
        }]},
        {"role": "tool", "tool_call_id": cid, "content": payload},
    ]


def _transcript(rounds: list[tuple[bool, int]], *, mid_turn: bool) -> tuple[list[dict], list[dict]]:
    """Original transcript and the engine's compacted output for one previous tool-heavy turn."""
    messages = [
        {"role": "user", "content": "Old task: tidy up."}, {"role": "assistant", "content": "Tidied."},
        {"role": "user", "content": "Delete the stale record batches."},
    ]
    for i, (has_text, size) in enumerate(rounds):
        messages += _round(f"prev_{i}", f"Deleting batch {i}." if has_text else "", f"batch {i} " + "u" * size)
    messages.append({"role": "assistant", "content": CLOSER})
    messages.append({"role": "user", "content": FOLLOW_UP})
    current = _round("cur_0", "", "leftover scan: none") if mid_turn else []
    messages += current
    engine = [
        {"role": "user", "content": SUMMARY_PREFIX + "Deleted the batches."},
        {"role": "user", "content": FOLLOW_UP}, *(dict(m) for m in current),
    ]
    return messages, engine


def _guard(messages: list[dict], engine: list[dict]) -> tuple[list[dict], list[dict]]:
    compressed = [dict(m) for m in engine]
    added = _ensure_compressed_keeps_last_assistant_reply(messages, compressed, session_id="prop") or []
    return compressed, added


def _wire_cost(rows: list[dict]) -> int:
    """Price rows as sent: internal ``_``-prefixed bookkeeping keys never reach the provider."""
    return estimate_messages_tokens_rough([{k: v for k, v in m.items() if not k.startswith("_")} for m in rows])


def _assert_wire_valid(rows: list[dict]) -> None:
    pending: set[str] = set()
    for prev, row in zip([None, *rows], rows):
        if row["role"] == "tool":
            assert row["tool_call_id"] in pending, "orphan tool result"
            pending.discard(row["tool_call_id"])
            continue
        assert not pending, "tool group left open"
        if row["role"] == "assistant":
            assert not (prev and prev["role"] == "assistant"), "assistant;assistant"
            pending = {tc["id"] for tc in row.get("tool_calls") or ()}
    assert not pending


_rounds = st.lists(st.tuples(st.booleans(), st.integers(min_value=50, max_value=8000)), min_size=1, max_size=24)


@settings(max_examples=150, deadline=None)
@given(rounds=_rounds, mid_turn=st.booleans())
def test_replay_never_spends_more_than_half_the_engine_savings(rounds, mid_turn):
    """Restored rows cost at most half of what the engine freed, unless the closing answer alone is larger."""
    messages, engine = _transcript(rounds, mid_turn=mid_turn)
    saved = estimate_messages_tokens_rough(messages) - estimate_messages_tokens_rough(engine)
    _, added = _guard(messages, engine)
    closer_cost = _wire_cost([m for m in added if m.get("content") == CLOSER])
    assert _wire_cost(added) <= max(saved // 2, closer_cost)


@settings(max_examples=150, deadline=None)
@example(rounds=[(False, 796)], mid_turn=False)  # frees less than the closing answer costs
@given(rounds=_rounds, mid_turn=st.booleans())
def test_closing_answer_stays_live_and_wire_stays_valid(rounds, mid_turn):
    """The previous closing answer stays live, once, and the replay keeps every tool group whole.

    The one exception is the shrink guard: a compaction that frees less than the answer costs leaves it out."""
    messages, engine = _transcript(rounds, mid_turn=mid_turn)
    saved = estimate_messages_tokens_rough(messages) - estimate_messages_tokens_rough(engine)
    closer_cost = estimate_messages_tokens_rough([{"role": "assistant", "content": CLOSER}])
    compressed, _ = _guard(messages, engine)
    assert [m.get("content") for m in compressed].count(CLOSER) == (0 if 0 < saved < closer_cost else 1)
    assert [m.get("content") for m in compressed].count(FOLLOW_UP) == 1
    _assert_wire_valid(compressed)


@settings(max_examples=80, deadline=None)
@given(rounds=st.lists(st.tuples(st.just(True), st.integers(min_value=10, max_value=40)), min_size=1, max_size=4),
       mid_turn=st.booleans())
def test_a_small_previous_turn_is_restored_whole(rounds, mid_turn):
    """Control: when the whole previous turn fits the budget, every round of it is restored."""
    messages, engine = _transcript(rounds, mid_turn=mid_turn)
    padding = {"role": "user", "content": "x" * 40000}
    messages.insert(0, padding)  # the engine folded a large old turn too, so there is plenty to spend
    compressed, _ = _guard(messages, engine)
    restored = [m["tool_call_id"] for m in compressed if m["role"] == "tool" and m["tool_call_id"].startswith("prev_")]
    assert restored == [f"prev_{i}" for i in range(len(rounds))]


def test_issue_173645_mid_turn_replay_no_longer_undoes_compaction():
    """The reported shape: 20 text-bearing tool rounds of ~6k chars, then a new tool loop."""
    for mid_turn in (True, False):  # also the preflight case, before the follow-up calls a tool
        messages, engine = _transcript([(True, 6000)] * 20, mid_turn=mid_turn)
        rough_in = estimate_messages_tokens_rough(messages)
        compressed, added = _guard(messages, engine)
        rough_out = estimate_messages_tokens_rough(compressed)
        # main reinserted 39 rows and freed ~3%: the next request stayed over the trigger
        assert rough_out < rough_in // 2, (len(added), rough_in, rough_out)
        assert len(added) < 39
        assert compressed[[m.get("content") for m in compressed].index(CLOSER) + 1]["content"] == FOLLOW_UP
