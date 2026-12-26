"""A user turn merged after a folded todo snapshot survives the next compaction boundary (#137652).

The pre-call repair (``_merge_consecutive_users``) can join the next user message onto a row that already
carries a snapshot: after a boundary folds the snapshot into the trailing user row and the turn ends with
no assistant reply (an API error, ``/stop``), or when a standalone snapshot row is followed by the next
prompt. The stale-snapshot strip used to cut from the header to the end of the content, deleting that
merged message.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.conversation_compression import _fold_todo_snapshot
from agent.message_metadata import MERGED_TURN_PREFIX
from agent.session_persistence import durable_user_row_content
from session_rules.turns import _merge_consecutive_users
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore


def _agent():
    store = TodoStore()
    # A blank line and the footer text inside a task must not end the block.
    store.write([{"id": "1", "content": "step one\n\nstep two: quote [End of preserved task list] here",
                  "status": "in_progress"}])
    return SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda rows: None)


def _boundary_then_merge(agent, rows, followup):
    _fold_todo_snapshot(agent, rows)
    rows.append({"role": "user", "content": followup})
    rows, repairs = _merge_consecutive_users(rows)
    assert repairs == 1
    return rows


@pytest.mark.parametrize(("standalone", "leading"), [(True, ""), (False, ""), (False, "    "), (False, "\n")])
def test_memory_reads_followup_before_the_next_snapshot_refresh(standalone, leading):
    from agent.turn_context import _previous_user_message_text
    from gateway.run import _build_gateway_agent_history

    rows = [{"role": "user", "content": leading + "first request"}]
    if standalone:
        rows.append({"role": "assistant", "content": "working"})
    merged = _boundary_then_merge(_agent(), rows, "review the updated plan")
    expected = ("" if standalone else "first request\n\n") + "review the updated plan"
    assert _previous_user_message_text(merged) == expected
    assert TODO_INJECTION_HEADER in merged[-1]["content"]
    merged[-1]["timestamp"] = 1_750_000_000
    replay, _ = _build_gateway_agent_history(merged, inject_timestamps=True)
    before = replay[-1].copy()
    assert _previous_user_message_text(replay) == expected
    assert replay[-1] == before
    stamped = dict(before)
    stamped[MERGED_TURN_PREFIX] = "[2026-04-13T17:02:06+0200] " + before[MERGED_TURN_PREFIX]
    assert _previous_user_message_text([stamped]) == expected
    # A snapshot in a person's quotation, without a merge witness, is not a generated block.
    quote = "Explain this:\n" + merged[-1]["content"]
    assert _previous_user_message_text([{"role": "user", "content": quote}]) == quote


def test_user_turn_merged_after_a_snapshot_survives_the_next_boundary():
    agent = _agent()
    # Snapshot folded into the trailing user row, then a merged follow-up.
    rows = _boundary_then_merge(agent, [{"role": "user", "content": "first request"}], "SECOND: update the docs")
    _fold_todo_snapshot(agent, rows)
    content = rows[-1]["content"]
    assert content.startswith("first request\n\nSECOND: update the docs\n\n" + TODO_INJECTION_HEADER)
    # The stale block is replaced, never stacked.
    assert content.count(TODO_INJECTION_HEADER) == 1 and content.count("step two") == 1
    # The durable current-turn override keeps the earlier unanswered turn too.
    agent._persist_user_message_override = "SECOND: update the docs"
    persisted, _ = durable_user_row_content(agent, rows[-1], rows[-1]["content"], None)
    assert persisted == "first request\n\nSECOND: update the docs"

    # A standalone snapshot row that absorbed the next prompt keeps the prompt.
    rows = _boundary_then_merge(
        agent, [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok"}], "NEXT PROMPT"
    )
    rows.append({"role": "assistant", "content": "working"})
    _fold_todo_snapshot(agent, rows)
    assert [row["role"] for row in rows] == ["user", "assistant", "user", "assistant", "user"]
    assert rows[2]["content"] == "NEXT PROMPT" and "_todo_snapshot_synthetic" not in rows[2]


def test_block_folded_before_the_footer_keeps_the_turn_merged_after_it():
    """Rows folded by an older build carry no footer; the merge boundary still locates the user text."""
    agent = _agent()
    legacy = f"first request\n\n{TODO_INJECTION_HEADER}\n- [>] 1. step one\n\nstep two (in_progress)"
    rows, _ = _merge_consecutive_users([{"role": "user", "content": legacy}, {"role": "user", "content": "SECOND"}])
    assert rows[-1][MERGED_TURN_PREFIX] == legacy
    _fold_todo_snapshot(agent, rows)
    content = rows[-1]["content"]
    assert content.startswith("first request\n\nSECOND\n\n" + TODO_INJECTION_HEADER)
    assert content.count(TODO_INJECTION_HEADER) == 1


@pytest.mark.parametrize(
    ("task", "followup"),
    [
        # A footer line inside a multiline task must not end the block: the rest of a task that is
        # completed by the next boundary would otherwise stay behind as stale instructions.
        ("check\n[End of preserved task list]\nSTALE: delete the build dir", "SECOND"),
        # The merged user text keeps its own bytes; only the separator goes.
        ("step one", "    indented_code()\n"),
    ],
)
def test_next_boundary_removes_the_whole_block_and_keeps_the_followup_bytes(task, followup):
    store = TodoStore()
    store.write([{"id": "1", "content": task, "status": "in_progress"}])
    agent = SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda rows: None)
    rows = _boundary_then_merge(agent, [{"role": "user", "content": "first request"}], followup)
    store.write([{"id": "1", "content": task, "status": "completed"},
                 {"id": "2", "content": "next step", "status": "pending"}])
    _fold_todo_snapshot(agent, rows)
    content = rows[-1]["content"]
    assert content.startswith(f"first request\n\n{followup}\n\n{TODO_INJECTION_HEADER}\n- [ ] 2. next step")
    assert content.count(TODO_INJECTION_HEADER) == 1 and "STALE" not in content


@pytest.mark.parametrize("request_text", ["Explain `{}` and keep this exact ending.", "{} is the string to search"])
def test_literal_header_before_a_real_snapshot_survives_refresh(request_text):
    agent = _agent()
    request = request_text.format(TODO_INJECTION_HEADER)
    rows = [{"role": "user", "content": request}]
    _fold_todo_snapshot(agent, rows)
    assert len(rows) == 1
    assert rows[0]["content"].startswith(request + "\n\n" + TODO_INJECTION_HEADER)
    agent._todo_store.write([{"id": "1", "content": "step one", "status": "completed"}])
    _fold_todo_snapshot(agent, rows)
    assert rows == [{"role": "user", "content": request}]

def test_inline_header_in_merged_prefix_does_not_hide_a_later_snapshot():
    agent = _agent()
    request = f"Explain {TODO_INJECTION_HEADER} please"
    rows, _ = _merge_consecutive_users([{"role": "user", "content": text} for text in (request, "followup")])
    original = rows[0]["content"]
    _fold_todo_snapshot(agent, rows)
    assert "step one" in rows[0]["content"]
    agent._todo_store.write([{"id": "1", "content": "step one", "status": "completed"}])
    _fold_todo_snapshot(agent, rows)
    assert rows[0]["content"] == original


def test_timestamped_legacy_snapshot_preserves_merged_request():
    from agent.compaction.conversation_compression_scaffolding import _strip_stale_todo_snapshot_from_row

    legacy = f"[Sun 2025-06-15 15:06:40 UTC] {TODO_INJECTION_HEADER}\n- [>] stale"
    rows, _ = _merge_consecutive_users([{"role": "user", "content": text} for text in (legacy, "next request")])
    result = _strip_stale_todo_snapshot_from_row(rows[0])
    assert result.endswith("next request") and "stale" not in result


def test_timestamped_gateway_snapshot_refresh_keeps_only_the_followup_and_current_list():
    from gateway.run import _build_gateway_agent_history

    agent = _agent()
    rows = _boundary_then_merge(agent, [{"role": "assistant", "content": "ok"}], "follow up")
    rows[-1]["timestamp"] = 1750000000
    replay, _ = _build_gateway_agent_history(rows, inject_timestamps=True)
    assert not replay[-1]["content"].startswith(TODO_INJECTION_HEADER)
    for _ in range(2):
        _fold_todo_snapshot(agent, replay)
        assert replay[-1]["content"].count(TODO_INJECTION_HEADER) == 1
        assert "follow up" in replay[-1]["content"]
