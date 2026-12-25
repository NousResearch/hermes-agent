"""Compaction preserves live process handles without trusting a model's process snapshot."""

import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

import agent.context_compressor as cc
from agent.context_compressor_background import _build_background_section, _strip_background_section
from agent.prepared_compaction import PreparedCompaction
from agent.turn_context import _bind_turn_identity
from tests.agent.test_prepared_compaction_would_grow import _agent
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until
from terminal_backends.process_registry import ProcessRegistry

HEADING = "## Background Processes (still running)"
SESSION = "session-current"


@pytest.fixture
def registry(monkeypatch):
    import terminal_backends.process_registry as processes

    registry = ProcessRegistry()
    monkeypatch.setattr(processes, "process_registry", registry)
    yield registry
    for session in list(registry._running.values()):
        if session.process is not None:
            _finish(registry, session.id)


@pytest.fixture
def compressor(monkeypatch):
    monkeypatch.setattr(cc, "get_model_context_length", lambda *a, **k: 100_000)
    monkeypatch.setattr(cc, "call_llm", lambda **kw: {"choices": [{
        "message": {"content": (
            f"## Goal\nKeep the inline mention {HEADING}.\n\n"
            f"{HEADING}\n- stale-model-handle\n\n## Next Steps\nContinue the work."
        )}, "finish_reason": "stop"}]})
    compressor = cc.ContextCompressor(
        model="test/model", config_context_length=100_000,
        protect_first_n=0, protect_last_n=3, quiet_mode=True, tail_mode="lean",
    )
    compressor.tail_token_budget = 50
    compressor.bind_session_state(session_id=SESSION)
    return compressor


def _spawn(registry, task_id, tmp_path, code="import sys; sys.stdin.read()"):
    argv = [sys.executable, "-c", code]
    proc = subprocess.Popen(argv, cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    return registry.adopt_local(proc, command=shlex.join(argv), task_id=task_id, cwd=str(tmp_path)).id


def _register(registry, command, owner):
    proc = registry._new_session(command, owner, owner, "", "")
    registry._running[proc.id] = proc
    return proc


def _finish(registry, session_id):
    proc = registry.get(session_id).process
    proc.stdin.close()
    proc.wait(timeout=5)
    wait_until(lambda: registry.poll(session_id)["status"] != "running", what="process exit")


def _messages(detail=""):
    rows = [{"role": "system", "content": "Synthetic test conversation."}]
    for i in range(10):
        rows += [{"role": "user", "content": f"Record ordinary progress {i}."},
                 {"role": "assistant", "content": f"Progress {i} recorded.{detail}"}]
    return rows


def _summary(compressor, rows=None, **kwargs):
    out = compressor.compress(rows or _messages(), **kwargs)
    assert not compressor._last_summary_fallback_used
    return next(row["content"] for row in out if row.get(cc.COMPRESSED_SUMMARY_METADATA_KEY))


def _section(summary):
    assert summary.splitlines().count(HEADING) == 1, summary
    return summary.split("\n" + HEADING, 1)[1].split("\n## ", 1)[0]


def test_inline_compaction_replaces_model_snapshot_with_live_owned_processes(registry, compressor, tmp_path):
    running = _spawn(registry, SESSION, tmp_path)
    finished = _spawn(registry, SESSION, tmp_path, code="pass")
    other = _spawn(registry, "session-other", tmp_path)
    wait_until(lambda: registry.poll(finished)["status"] != "running", what="process exit")

    summary = _summary(compressor, force=True)
    section = _section(summary)

    entry = next(line for line in section.splitlines() if running in line)
    assert entry.startswith(f"- {running} (started ")
    assert shlex.quote(sys.executable)[:40] in entry
    assert finished not in section and other not in section
    assert "stale-model-handle" not in summary
    assert f"Keep the inline mention {HEADING}." in summary
    assert "## Next Steps\nContinue the work." in summary

    _finish(registry, running)
    summary = _summary(compressor, force=True)
    assert HEADING not in summary.splitlines()
    assert "stale-model-handle" not in summary


def test_prepared_compaction_refreshes_processes_at_adoption(registry, compressor, tmp_path):
    compressor.prepared_compaction = PreparedCompaction()
    compressor.last_prompt_tokens = compressor.threshold_tokens
    rows = _messages(detail=" Notes on the work." * 60)  # a summary no smaller than its messages never splices
    old = _spawn(registry, SESSION, tmp_path)
    agent = SimpleNamespace(context_compressor=compressor, compression_enabled=True, api_mode="chat_completions")
    thread = compressor.prepared_compaction.maybe_prepare(agent, compressor, rows, origin="tool-batch")
    assert thread is not None
    thread.join(5)
    prepared = compressor.prepared_compaction._entry
    assert prepared is not None

    _finish(registry, old)
    later = _spawn(registry, SESSION, tmp_path)
    ancestor = _spawn(registry, "session-ancestor", tmp_path)
    compressor._session_db = SimpleNamespace(get_compression_lineage=lambda sid: ["session-ancestor", sid])
    summary = _summary(compressor, rows, current_tokens=compressor.threshold_tokens + 1)

    assert compressor.prepared_compaction.spliced_attempt_id is not None
    for text in (summary, compressor._previous_summary):
        section = _section(text)
        assert later in section and ancestor in section
        assert old not in section and "stale-model-handle" not in text


@pytest.mark.parametrize("task_id", ["cron:nightly:run-1", "subagent-0-1a2b3c4d"])
def test_turn_owned_process_is_listed_with_its_command_masked_before_the_cut(registry, compressor, task_id):
    """Cron runs and subagents own processes under a task id that is not the session id; a URL password the
    80-character cut would split must not leave its first half in the summary."""
    agent = SimpleNamespace(session_id=SESSION, context_compressor=compressor, _relay_pending_turn_id=None)
    _bind_turn_identity(agent, task_id, None, None, None, None)
    command = "curl --retry 100 --retry-delay 30 --output nightly.tar https://bot:hunter2longpassword@example.com/x"
    assert command.index("hunter2") < 77 < command.index("@example")
    proc = _register(registry, command, task_id)

    section = _section(_summary(compressor, force=True))

    assert proc.id in section and "curl --retry 100" in section
    assert "hunter2" not in section


def test_each_chat_lists_its_own_processes_across_rotation_and_a_switch(registry, tmp_path):
    """On a real store: a compaction-rotated chat still lists what its first id started, and the same agent
    switched to another chat (/new, /resume, /branch) lists none of it, while agent close still owns it all."""
    from hermes_cli.cli_session_switch import _sync_agent_to_session

    db = storage_handle(tmp_path)
    seed_session(db, "chat-a-root", "test", end_reason="compression")
    seed_session(db, "chat-a", "test", parent_session_id="chat-a-root")
    seed_session(db, "chat-b", "test")
    agent = _agent(db, "chat-a")
    _bind_turn_identity(agent, "run-in-a", None, None, None, None)
    in_a = {_register(registry, "serve a", owner).id for owner in ("chat-a-root", "run-in-a")}
    section = _build_background_section(agent.context_compressor)
    assert all(proc_id in section for proc_id in in_a)

    _sync_agent_to_session(SimpleNamespace(agent=agent, conversation_history=[]), "chat-b",
                           parent_session_id="chat-a", reason="resume")
    _bind_turn_identity(agent, "chat-b", None, None, None, None)
    in_b = _register(registry, "serve b", "chat-b").id
    section = _build_background_section(agent.context_compressor)
    assert in_b in section and not any(proc_id in section for proc_id in in_a)
    assert "run-in-a" in agent._process_owner_task_ids


def test_stripping_the_old_list_keeps_text_that_follows_without_a_heading():
    old = f"{HEADING}\nUse process_manage(action='poll'); do not start duplicates.\n- proc_old (started x): serve\n"
    for after in ("\nThe latest summary update failed.", "[SKILL_PRUNED: reload with skill_view(name='x')]", "\n## Next\nGo."):
        assert _strip_background_section("Goal.\n\n" + old + after).split() == ("Goal. " + after).split()
