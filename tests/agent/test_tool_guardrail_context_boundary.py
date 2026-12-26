"""A committed context boundary must reset the tool-loop guard's window evidence, not only the
repeat-read dedup (#146217): the results those counters describe were removed from the transcript, so
the reload the boundary marker asks for is progress, not a replay."""

import types

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController


def _controller(platform: str = "telegram") -> ToolCallGuardrailController:
    return ToolCallGuardrailController(
        ToolCallGuardrailConfig.from_mapping({}, platform=platform)
    )


_SKILL_BODY = '{"success": true, "name": "x", "content": "' + "a" * 2000 + '"}'
_OK = '{"exit_code": 0}'


def _reload_then_work(c: ToolCallGuardrailController, window: int):
    """Interleave read-only work: successful terminal calls independently clear read evidence."""
    decision = c.before_call("skill_view", {"name": "x"})
    if not decision.allows_execution:
        return decision
    c.after_call("skill_view", {"name": "x"}, _SKILL_BODY, failed=False)
    for i in range(20):
        c.after_call("search_files", {"pattern": f"step {window}-{i}"}, _OK, failed=False)
    return decision


def test_a_post_compaction_skill_reload_is_allowed():
    c = _controller()
    for window in range(8):
        decision = _reload_then_work(c, window)
        assert decision.allows_execution, decision
        c.reset_after_context_boundary()
    assert c.halt_decision is None


def test_the_same_loop_without_a_boundary_still_steers():
    c = _controller()
    for window in range(5):
        assert _reload_then_work(c, window).allows_execution
    decision = _reload_then_work(c, 5)
    assert not decision.allows_execution
    assert decision.code == "idempotent_no_progress_steer"
    assert decision.count == 6


def test_the_boundary_reset_keeps_call_level_evidence():
    c = _controller()
    c.after_call("terminal", {"command": "false"}, '{"exit_code": 1}', failed=True)
    c._progress_since_failure[next(iter(c._exact_failure_counts))] = True
    c._turn_web_search_count, c._turn_subagent_count = 3, 2
    failures = dict(c._exact_failure_counts)
    progress = dict(c._progress_since_failure)

    c.reset_after_context_boundary()

    assert c._exact_failure_counts == failures
    assert c._progress_since_failure == progress
    assert (c._turn_web_search_count, c._turn_subagent_count) == (3, 2)
    assert c._no_progress == {}
    assert c._identical_streak_count == 0
    assert len(c._call_history) == 0


def test_note_context_boundary_resets_the_agents_live_controller():
    from agent.conversation_compression import note_context_boundary

    c = _controller()
    agent = types.SimpleNamespace(session_id="s-1", _tool_guardrails=c)
    for window in range(5):
        assert not _reload_then_work(c, window).should_halt
    assert c._no_progress, (
        "the reloads must have accumulated repeat-result evidence first"
    )

    note_context_boundary(agent, "task-1")

    assert c._no_progress == {}
    assert c.halt_decision is None
    assert not c.before_call("skill_view", {"name": "x"}).should_halt


@pytest.mark.parametrize("state", ["intact", "truncated", "missing", "persisted", "rewritten"])
def test_boundary_reference_is_independent_of_loop_count(state):
    from agent.conversation_compression import note_context_boundary
    from agent.tool_guardrails import IDENTICAL_RESULT_STUB_MIN_CHARS

    c = _controller()
    agent = types.SimpleNamespace(session_id="s", _tool_guardrails=c)
    body = "x" * IDENTICAL_RESULT_STUB_MIN_CHARS
    call = ("web_search", {"query": "hermes"}, body)
    c.observe_call(*call, tool_call_id="c1")
    if state == "persisted":
        c.record_persisted_result("c1", "results/search.txt")
    left = {"intact": body, "truncated": body[:-1], "rewritten": "y" * len(body)}.get(state)
    messages = [{"role": "tool", "tool_call_id": "c1", "content": left}] if left else []
    note_context_boundary(agent, "task", messages=messages)

    again = c.observe_call(*call, tool_call_id="c2")
    kept = state in {"intact", "persisted"}
    if kept:
        assert "tool_call_id c1" in (again.stub or "")
    else:
        assert not again.stub
    if state == "persisted":
        assert "results/search.txt" in again.stub
    third = c.observe_call(*call, tool_call_id="c3")
    assert f"tool_call_id {'c1' if kept else 'c2'}" in third.stub
    assert not third.notice and not third.steer
    assert c.observe_call(*call, tool_call_id="c4").kind == "identical_call_streak"


def test_note_context_boundary_tolerates_an_agent_without_a_controller():
    from agent.conversation_compression import note_context_boundary

    note_context_boundary(types.SimpleNamespace(session_id="s-2"), "task-2")


# --- the field report's own shape: a cron run, one turn, hard stops on (#146217) ---
# cron is not an attended platform, so the guard's hard stop is on and a scheduled run is a single
# turn: reset_for_turn() never runs inside it, and every compaction is the only chance to forget
# what the boundary removed. The reporter's loop re-reads one small file after each compaction.

_STATUS_JSON = '{"content":"1|{\\"ok\\": true}","total_lines":1}'
_READ_ARGS = {"path": "notes/status.json"}


def _cron_windows(c: ToolCallGuardrailController, boundary) -> list:
    seen = []
    for window in range(1, 7):
        decision = c.before_call("read_file", _READ_ARGS)
        seen.append((window, decision.action, decision.code, decision.count))
        if not decision.allows_execution:
            break
        c.after_call("read_file", _READ_ARGS, _STATUS_JSON, failed=False)
        for i in range(10):
            c.after_call("search_files", {"pattern": f"step {window}-{i}"}, _OK, failed=False)
        boundary()
    return seen


def test_a_cron_run_rereading_a_file_after_each_compaction_is_not_a_loop():
    from agent.conversation_compression import note_context_boundary

    c = _controller(platform="cron")
    agent = types.SimpleNamespace(session_id="s-cron", _tool_guardrails=c)

    seen = _cron_windows(c, lambda: note_context_boundary(agent, "task-cron"))

    assert [row[1] for row in seen] == ["allow"] * 6, seen
    assert c.halt_decision is None


def test_the_same_cron_loop_steers_when_only_the_dedup_caches_are_reset():
    from agent.conversation_compression import _reset_read_dedup_caches

    c = _controller(platform="cron")

    seen = _cron_windows(c, lambda: _reset_read_dedup_caches("task-cron", session_id="s-cron"))

    assert seen[-1] == (6, "steer", "idempotent_no_progress_steer", 6), seen
    assert c.halt_decision is None


def test_a_committed_compaction_resets_the_live_agents_guard():
    """A retained rewrite resets the live guard exactly once through the compression facade."""
    from unittest.mock import patch

    with patch("agent.process_bootstrap.OpenAI"):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True, max_iterations=4)
    agent._tool_guardrails = _controller()
    c = agent._tool_guardrails
    for window in range(3):
        assert not _reload_then_work(c, window).should_halt
    assert c._no_progress, "the reloads must have accumulated repeat-result evidence first"

    messages = [{"role": "user", "content": "a" * 400}, {"role": "assistant", "content": "b"}]
    summary = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}]
    with patch.object(agent.context_compressor, "compress", return_value=summary), patch.object(
        c, "reset_after_context_boundary", wraps=c.reset_after_context_boundary
    ) as reset:
        compressed, _ = agent._compress_context(messages, "sys", force=True, task_id="task-commit")
    assert compressed[0]["content"] == summary[0]["content"]
    reset.assert_called_once_with()

    assert c._no_progress == {}
    decision = c.after_call("skill_view", {"name": "x"}, _SKILL_BODY, failed=False)
    assert decision.code != "idempotent_no_progress_warning", decision


def _prune_stub(pruned_n: int):
    """A compressor-side prune hook: a NEW list and a non-zero count commit, zero does not."""

    def _prune(messages, *, current_tokens):
        return (messages[:-pruned_n] if pruned_n else messages, pruned_n)

    return _prune


def test_a_committed_proactive_prune_resets_the_live_agents_guard():
    """The post-tool prune arm is the third content-loss boundary (#146217): upstream moved the dedup
    reset inside ``_proactive_tool_result_prune``, so the guard reset must travel with it or the very
    reload the demoted results ask for keeps counting as a replay."""
    from agent.turn_preflight import _proactive_tool_result_prune

    c = _controller()
    for window in range(3):
        assert not _reload_then_work(c, window).should_halt
    assert c._no_progress, "the reloads must have accumulated repeat-result evidence first"

    agent = types.SimpleNamespace(session_id="s-prune", _tool_guardrails=c)
    messages = [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]
    pruned = _proactive_tool_result_prune(
        agent, types.SimpleNamespace(prune_tool_results_only=_prune_stub(1)), messages, 100,
        effective_task_id="task-prune",
    )

    assert pruned is not messages, "a committed prune must return the new list"
    assert c._no_progress == {}
    decision = c.after_call("skill_view", {"name": "x"}, _SKILL_BODY, failed=False)
    assert decision.code != "idempotent_no_progress_warning", decision


def test_a_no_op_proactive_prune_keeps_the_window_evidence():
    """Nothing left the transcript, so nothing invalidates the guard's window: a no-op prune must not
    hand a repeat-loop a free reset."""
    from agent.turn_preflight import _proactive_tool_result_prune

    c = _controller()
    for window in range(3):
        assert not _reload_then_work(c, window).should_halt
    evidence = dict(c._no_progress)
    assert evidence, "the reloads must have accumulated repeat-result evidence first"

    agent = types.SimpleNamespace(session_id="s-prune", _tool_guardrails=c)
    messages = [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]
    pruned = _proactive_tool_result_prune(
        agent, types.SimpleNamespace(prune_tool_results_only=_prune_stub(0)), messages, 100,
        effective_task_id="task-prune",
    )

    assert pruned is messages
    assert c._no_progress == evidence
