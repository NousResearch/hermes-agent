"""Real edit -> executor -> SQLite -> history projection, without model calls."""
import copy
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence_reader
from tests.agent.test_tool_call_incremental_persistence import (
    _make_agent,
    _mock_tool_call,
)
from tests.fixtures import storage_read
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _attach_store(agent, home: Path, session_id: str):
    """Wire ``agent`` to a real store on ``home``, pinned to a fresh ``session_id`` row."""
    db = storage_handle(home)
    seed_session(db, session_id, "tui", model="test/model")
    agent._session_db = agent.persistence = db
    agent._session_db_created = True
    agent.session_id = session_id
    agent._last_flushed_db_idx = 0
    agent._flushed_db_message_ids = set()
    agent._flushed_db_message_session_id = None
    agent._persist_disabled = False
    return db


@pytest.mark.parametrize("executor_mode", ["sequential", "concurrent"])
@pytest.mark.parametrize("edit", ["create", "replace", "patch", "noop", "failed"])
def test_edit_preview_is_durable_before_emission_and_display_only(
    tmp_path, monkeypatch, executor_mode, edit,
):
    from agent.compaction.context_compressor import ContextCompressor
    from agent import secret_scope
    from agent.turn_context import build_api_messages
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations
    from tools.terminal_tool import register_task_env_overrides, clear_task_env_overrides
    from tools.builtin.files import tool as file_tools
    import model_tools
    import tui_gateway.server as progress

    assert Path(model_tools.__file__).resolve().parent == Path(__file__).resolve().parents[2]
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    # Deliberately different from the execution cwd: relative previews must use
    # the same task target as the real file tool, not today's process directory.
    process_cwd = tmp_path / "process"
    process_cwd.mkdir()
    monkeypatch.chdir(process_cwd)
    emitted = []
    at_emission = []
    monkeypatch.setattr(progress, "_emit_tool_lifecycle", lambda *a: emitted.append(a))
    homes = {tag: tmp_path / tag for tag in ("alpha", "beta")}
    for home in homes.values():
        home.mkdir()
        (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")

    # Same tool identity reused in separate homes: no process-global diff cache.
    for visit, tag in enumerate(("alpha", "beta", "alpha")):
        home = homes[tag]
        scope = contextlib.ExitStack()
        scope.enter_context(progress._session_profile_runtime_scope({"profile_home": str(home)}, hydrate_secrets=False))
        work = home / f"work-{visit}"
        work.mkdir()
        env = LocalEnvironment(cwd=str(work), timeout=15)
        ops = ShellFileOperations(env, cwd=str(work))
        monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
        path = work / "publish.py"
        before, after = "print('before')\n", f"print('{tag}-{visit}')\n"
        tool_name = "patch" if edit == "patch" else "write_file"
        if edit != "create":
            path.write_text(before, encoding="utf-8")
        args = {"path": "publish.py", "content": before if edit == "noop" else after}
        if edit == "patch":
            args = {"path": "publish.py", "old_string": before.strip(), "new_string": after.strip()}
        name = f"{executor_mode}-{edit}-{tag}-{visit}"
        call_id = "edit-call"
        agent = _make_agent()
        agent.valid_tool_names = {tool_name}
        db_path = home / "state.db"
        db = _attach_store(agent, home, name)
        register_task_env_overrides(name, {"cwd": str(work), "env_type": "local"})
        monkeypatch.setitem(progress._sessions, name, {"agent": agent, "session_key": name})
        # Wire the real gateway callbacks, including pre-commit preparation.
        for key, callback in progress._agent_cbs(name).items():
            setattr(agent, key, callback)
        if edit in {"replace", "noop"}:
            file_tools.read_file_tool("publish.py", task_id=name)
        messages = [
            {"role": "user", "content": "Update the file"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function", "function": {
                    "name": tool_name, "arguments": json.dumps(args),
                },
            }]},
        ]
        agent._flush_messages_to_session_db(messages)
        emitted.clear()
        at_emission.clear()

        def emit(kind, sid, name, args, payload):
            emitted.append((kind, copy.deepcopy(payload)))
            if kind == "tool.complete":
                with open_persistence_reader(db_path) as cold:
                    at_emission.extend(storage_read.transcript_rows(cold, sid))

        monkeypatch.setattr(progress, "_emit_tool_lifecycle", emit)
        try:
            call = _mock_tool_call(tool_name, json.dumps(args), call_id)
            getattr(agent, f"_execute_tool_calls_{executor_mode}")(
                SimpleNamespace(tool_calls=[call]), messages, name,
            )
            completion = next(payload for kind, payload in emitted if kind == "tool.complete")
            row = next(row for row in at_emission if row["role"] == "tool")
            raw = json.loads(row["content"])
            assert raw == completion["result"]
            assert "inline_diff" not in raw
            changed = edit not in {"noop", "failed"}
            assert path.read_text(encoding="utf-8") == (after if changed else before)
            assert bool(raw.get("error")) == (edit == "failed")
            metadata = (row.get("display_metadata") or {}).get("tool_result_metadata") or {}
            # This assertion was red on base: completion saw no persisted sidecar.
            assert bool(metadata.get("inline_diff")) == changed
            assert metadata.get("inline_diff") == completion.get("inline_diff")
            if changed:
                assert after.strip() in metadata["inline_diff"]
            with open_persistence_reader(db_path) as cold:
                conversation = storage_read.conversation(cold, name)
            projected = progress._history_to_messages(conversation)
            projected_tool = next(row for row in projected if row["role"] == "tool")
            assert projected_tool["tool_call_id"] == call_id
            assert projected_tool["content"] == row["content"]
            assert projected_tool.get("display_metadata") == row.get("display_metadata")
            assert projected_tool["timestamp"] == row["timestamp"]

            # Preparation never modifies provider bytes or the cached prefix.
            agent._current_turn_timestamp = 1.0
            frozen = copy.deepcopy(messages)
            def wire(history):
                return build_api_messages(
                    agent, history, current_turn_user_idx=0, ext_prefetch_cache="",
                    plugin_user_context="", active_system_prompt="fixed prefix",
                )
            without_display = [{k: v for k, v in m.items() if k != "display_metadata"} for m in messages]
            assert wire(messages) == wire(without_display)
            before_next_turn = wire(messages)
            assert wire(messages + [{"role": "user", "content": "Continue"}])[0][:-1] == before_next_turn[0]
            assert messages == frozen

            # Cold display does not reread the now-changed target. Exercise real
            # compaction demotion + DB archival, preserving the original tool row.
            path.write_text("print('unrelated later edit')\n", encoding="utf-8")
            compacted = copy.deepcopy(conversation)
            tool_index = next(i for i, m in enumerate(compacted) if m["role"] == "tool")
            assert ContextCompressor._demote_tool_result_at(
                compacted, tool_index, {tool_index: (tool_name, json.dumps(args))}, 0,
            )
            assert compacted[tool_index].get("display_metadata") == row.get("display_metadata")
            db.messages.compact(name, [NewMessage.from_live(m) for m in compacted])
            with open_persistence_reader(db_path) as cold:
                archived = storage_read.transcript_rows(cold, name, TranscriptRead(view=TranscriptView.DISPLAY))
                active = storage_read.conversation(cold, name)
            assert next(m for m in archived if m["id"] == row["id"])["content"] == row["content"]
            assert next(m for m in active if m["role"] == "tool").get("display_metadata") == row.get("display_metadata")
        finally:
            clear_task_env_overrides(name)
            db.close()
            env.cleanup()
            scope.close()


def test_orphaned_preview_never_attaches_to_a_reused_call_id(monkeypatch):
    import tui_gateway.server as progress

    emitted = []
    monkeypatch.setattr(progress, "_emit_tool_lifecycle", lambda kind, sid, name, args, payload: emitted.append(payload))
    session = {"tool_result_metadata": {"call_0": {"inline_diff": "STALE"}}}
    monkeypatch.setitem(progress._sessions, "reuse", session)
    # The prepared call's flush failed, so its completion never fired; a later call reuses the id.
    progress._on_tool_start("reuse", "call_0", "todo", {})
    progress._on_tool_complete("reuse", "call_0", "todo", {}, '{"todos": []}')
    assert emitted and not any("inline_diff" in payload for payload in emitted)
    assert session["tool_result_metadata"] == {}

    # A completion dropped as stale still consumes its prepared entry.
    session["tool_result_metadata"]["call_1"] = {}
    monkeypatch.setattr(progress, "_connector_lifecycle_is_stale", lambda *a: True)
    progress._on_tool_complete("reuse", "call_1", "todo", {}, "{}")
    assert session["tool_result_metadata"] == {}


def test_tool_lifecycle_uses_the_flushed_occurrence_uid(monkeypatch):
    from agent.tool_attempts import record_tool_attempts
    from gateway.run_turn_progress import _tool_complete_payload, _tool_lifecycle_payload
    import tui_gateway.server as progress

    emitted = []
    monkeypatch.setattr(progress, "_emit", lambda *args: emitted.append(args[-1]))
    monkeypatch.setattr(progress, "_tool_progress_enabled", lambda _sid: True)
    agent = SimpleNamespace(session_id="reuse")
    for uid in ("first-call", "second-call"):
        request = {"tool_calls": [{"id": "call_0"}], "_tool_call_uids": {"call_0": uid}}
        with record_tool_attempts(agent, request):
            assert _tool_lifecycle_payload("call_0", "terminal", {})["tool_call_uid"] == uid
            assert _tool_complete_payload("call_0", "terminal", {}, "ok")["tool_call_uid"] == uid
            progress._on_tool_start("reuse", "call_0", "terminal", {})
            progress._on_tool_complete("reuse", "call_0", "terminal", {}, "ok")
            assert [payload["tool_call_uid"] for payload in emitted[-2:]] == [uid, uid]

    assert "tool_call_uid" not in _tool_lifecycle_payload("call_0", "terminal", {})


@pytest.mark.parametrize("before", [None, "alpha\nbeta\n"])
def test_a_gateway_local_turn_stores_the_diff_its_live_row_shows(tmp_path, before):
    """Desktop re-reads the chat when a turn ends: a diff only the live event carried makes the file vanish."""
    from gateway import local_viewer_events
    from gateway.config import Platform
    from tests.gateway.test_local_viewer_events_turn import _turn
    from tools.terminal_tool import clear_task_env_overrides, register_task_env_overrides

    target = tmp_path / "notes.txt"
    if before is not None:
        target.write_text(before, encoding="utf-8")
    published, session_id = [], f"gateway-write-{before is None}"
    turn = _turn(Platform.LOCAL, published)
    turn._ctx.session_id = session_id
    agent = _make_agent()
    agent.valid_tool_names = {"write_file"}
    _attach_store(agent, tmp_path, session_id)
    agent.tool_start_callback = turn.combined_tool_start_callback
    agent.tool_complete_callback = turn.combined_tool_complete_callback
    sinks = local_viewer_events.wire(turn, agent)
    register_task_env_overrides(session_id, {"cwd": str(tmp_path), "env_type": "local"})
    args = json.dumps({"path": str(target), "content": "alpha\ngamma\n"})
    if before is not None:
        from tools.builtin.files import tool as file_tools
        file_tools.read_file_tool(str(target), task_id=session_id)
    messages = [{"role": "user", "content": "Write it"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "w1", "type": "function", "function": {"name": "write_file", "arguments": args}}]}]
    try:
        agent._flush_messages_to_session_db(messages)
        agent._execute_tool_calls_sequential(
            SimpleNamespace(tool_calls=[_mock_tool_call("write_file", args, "w1")]), messages, session_id)
    finally:
        clear_task_env_overrides(session_id)
        local_viewer_events.restore(agent, sinks)
    live = next(payload["inline_diff"] for kind, payload in published if kind == "tool.complete")
    with open_persistence_reader(tmp_path / "state.db") as cold:
        row = next(row for row in storage_read.transcript_rows(cold, session_id) if row["role"] == "tool")
    assert live and "+gamma" in live and ("-beta" in live) == (before is not None)
    assert ((row.get("display_metadata") or {}).get("tool_result_metadata") or {}).get("inline_diff") == live
