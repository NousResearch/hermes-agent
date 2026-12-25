"""Unit and randomized-transcript property tests for ``agent.compaction.cut_plan``."""

from __future__ import annotations

import random

from agent.compaction.cut_plan import (
    CutWindow,
    align_boundary_backward,
    align_boundary_forward,
    find_last_assistant_idx,
    find_last_user_idx,
    real_user_indices_desc,
    walk_tail_budget,
)


def _random_transcript(rng: random.Random, n_turns: int) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": "sys"}]
    for t in range(n_turns):
        msgs.append({"role": "user", "content": f"user turn {t}"})
        if rng.random() < 0.6:
            k = rng.randint(1, 3)
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c_{t}_{j}", "function": {"name": "read", "arguments": "{}"}} for j in range(k)],
            })
            for j in range(k):
                msgs.append({"role": "tool", "tool_call_id": f"c_{t}_{j}", "content": "ok"})
            msgs.append({"role": "assistant", "content": f"reply {t}"})
        else:
            msgs.append({"role": "assistant", "content": f"direct reply {t}"})
    return msgs


def test_cut_window_clamps_bounds():
    w = CutWindow(head_end=2, tail_start=6, n_messages=10)
    assert list(w.middle_range) == [2, 3, 4, 5]
    assert w.middle_count == 4 and not w.is_empty

    empty = CutWindow(head_end=6, tail_start=4, n_messages=10)
    assert empty.middle_count == 0 and empty.is_empty


def test_boundary_alignment_properties_over_randomized_transcripts():
    rng = random.Random(20261225)
    for _ in range(200):
        msgs = _random_transcript(rng, rng.randint(2, 12))
        n = len(msgs)
        for idx in range(n + 1):
            fwd = align_boundary_forward(msgs, idx)
            assert idx <= fwd <= n
            if fwd < n:
                assert msgs[fwd].get("role") != "tool"

            bwd = align_boundary_backward(msgs, idx)
            assert 0 <= bwd <= idx
            # Never split a tool group: if bwd > 0 and bwd < n, row bwd cannot be a tool result
            # whose parent assistant(tool_calls) sits before bwd.
            if 0 < bwd < n and msgs[bwd].get("role") == "tool":
                parent = next((i for i in range(bwd - 1, -1, -1) if msgs[i].get("role") != "tool"), -1)
                assert not (parent >= 0 and msgs[parent].get("role") == "assistant" and msgs[parent].get("tool_calls"))


def test_walk_tail_budget_honors_ceiling_min_tail_and_cut_at_break():
    msgs = [{"role": "user", "content": f"m{i}"} for i in range(10)]
    prices = [100] * 10

    cut_keep, acc_keep = walk_tail_budget(
        msgs, head_end=1, ceiling=250, min_tail=2, cut_at_break=False, price=lambda i: prices[i],
    )
    assert cut_keep == 8 and acc_keep == 200

    cut_break, acc_break = walk_tail_budget(
        msgs, head_end=1, ceiling=250, min_tail=2, cut_at_break=True, price=lambda i: prices[i],
    )
    assert cut_break == 7 and acc_break == 200

    # min_tail floor wins even if individual rows exceed ceiling.
    cut_floor, _ = walk_tail_budget(
        msgs, head_end=1, ceiling=50, min_tail=3, cut_at_break=False, price=lambda i: prices[i],
    )
    assert cut_floor == 8  # breaks on i=7 where n-i == 3 == min_tail


def test_anchor_finders_prefer_text_assistant_and_skip_summaries():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "real reply"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "summary", "_summary": True},
        {"role": "user", "content": "second"},
    ]
    assert real_user_indices_desc(msgs, 1) == [5, 1]
    assert find_last_user_idx(msgs, 1) == 5
    assert find_last_assistant_idx(msgs, 1, is_summary=lambda m: bool(m.get("_summary"))) == 2
