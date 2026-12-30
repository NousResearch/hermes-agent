"""Turn identity at the projection, publication and refusal boundaries."""

import threading
from types import SimpleNamespace

import pytest

from agent.compaction.turn.runtime_bridge import _CommitFenceRegistration, _run_under_progress_timeout
from agent.compaction.conversation_compression import CompressionCommitFence
from agent.message_metadata import begin_turn_token, turn_token_scope
from agent.turn_identity_projection import compress_keeping_turn, publish_selected_candidate


@pytest.mark.parametrize("prefix", [[], [{"role": "user", "content": "earlier"}]])
def test_uidless_projection_can_shrink_a_large_running_turn(prefix):
    agent = SimpleNamespace(_current_turn_message_uid="ask", context_compressor=SimpleNamespace())
    body = "first" + "x" * 100_000 + "last"
    rows = [*prefix, {"role": "user", "content": "inspect", "message_uid": "ask"},
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "message_uid": "result", "content": body, "api_content": body}]
    with turn_token_scope():
        begin_turn_token(agent)
        selected = compress_keeping_turn(agent, lambda _: [{"role": "user", "content": "summary"}], rows, {})
    projected = selected.candidate
    assert projected[-3:-1] == rows[-3:-1]
    tool = projected[-1]
    assert tool["message_uid"] == "result" and tool["tool_call_id"] == "a"
    assert len(tool["content"]) < len(body) and "first" in tool["content"] and "last" in tool["content"]
    assert "api_content" not in tool and rows[-1]["content"] == rows[-1]["api_content"] == body


@pytest.mark.parametrize("count, width", [(32, 4000), (64, 190)])
def test_uidless_projection_shrinks_collectively_large_tool_round(count, width):
    agent = SimpleNamespace(_current_turn_message_uid="ask", context_compressor=SimpleNamespace())
    calls = [{"id": str(i), "function": {"name": "read_file", "arguments": "{}"}} for i in range(count)]
    rows = [{"role": "user", "content": "inspect", "message_uid": "ask"},
            {"role": "assistant", "tool_calls": calls},
            *({"role": "tool", "tool_call_id": c["id"], "content": "x" * width} for c in calls)]
    with turn_token_scope():
        begin_turn_token(agent)
        projected = compress_keeping_turn(agent, lambda _: [{"role": "user", "content": "summary"}], rows, {}).candidate
    assert projected[:2] == rows[:2]
    assert [r["tool_call_id"] for r in projected[2:]] == [c["id"] for c in calls]
    assert sum(len(r["content"]) for r in projected[2:]) <= 8000


def test_running_turn_excerpts_respect_engine_budget_and_loaded_skills():
    from agent.compaction.stubs import excerpt_running_turn

    calls = [{"id": "s", "function": {"name": "skill_view", "arguments": '{"name":"foo"}'}},
             {"id": "r", "function": {"name": "read_file", "arguments": "{}"}}]
    body = "x" * 10_000
    rows = [{"role": "assistant", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "s", "content": body},
            {"role": "tool", "tool_call_id": "r", "content": body}]
    engine = SimpleNamespace(proactive_prune_min_result_chars=25_000)
    excerpt_running_turn(rows, engine)
    assert rows[1]["content"] == rows[2]["content"] == body
    engine.proactive_prune_min_result_chars = 8000
    excerpt_running_turn(rows, engine)
    assert rows[1]["content"] == body and len(rows[2]["content"]) < len(body)


@pytest.mark.parametrize("commit", [False, True])
def test_pool_distinguishes_in_place_commit_from_unchanged_snapshot(commit):
    live = [{"role": "user", "content": "old"}]
    summary = [{"role": "user", "content": "summary"}]
    fence = CompressionCommitFence()

    def run(fence, target_messages, same_turn_fallback_recovery):
        assert target_messages is not live
        if not commit:
            return target_messages, "sys"
        assert fence.begin_commit()
        try:
            return publish_selected_candidate(target_messages, summary, True), "sys"
        finally:
            fence.finish_commit()

    result, _ = _run_under_progress_timeout(
        SimpleNamespace(context_compressor=None), run, live, "sys", active_fence=fence, registration=_CommitFenceRegistration(fence),
        fence_registration_lock=threading.RLock(), idle_timeout=5, total_ceiling=10)
    assert live == [{"role": "user", "content": "old"}]
    assert (result == summary and result is not live) if commit else result is live
