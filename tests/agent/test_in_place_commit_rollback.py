"""Regression test for #99477: a FAILED in-place compaction commit must roll
the live transcript back to its pre-compression snapshot.

``compress()`` returns marker-swept copies (``_strip_persistence_markers``,
#57491) and only the post-commit ``stamp_db_persisted_markers`` (#98450) makes
them skippable by the append-only flush.  ``archive_and_compact()`` is atomic,
so when it raises — a concurrent queued-follow-up drain holding the write path,
a lost compression lease, ``database is locked`` — NOTHING was archived and
NOTHING was inserted: every pre-compaction row is still ``active = 1``.

Before this fix the rotation branch rolled the live list back but the in-place
branch (the DEFAULT, ``compression_in_place`` defaults to True) did not, so the
caller adopted the uncommitted, unstamped compacted list.  The next
``_persist_session`` walk then INSERTed the whole compacted transcript ON TOP of
the rows it was supposed to replace: the active set ended up holding the summary
AND the turns it summarized, the next resume reloaded both, the token count went
UP, preflight fired again, and every failed attempt appended another copy of the
protected head + tail (#99477: ~15 real turns stored as 3,814 rows, the first
user message repeated 893 times).
"""

import contextlib
import os
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@contextlib.contextmanager
def _session_db(name):
    """A real store on a temp home, closed before the directory is removed.

    Windows holds the SQLite file open until the connection is closed, so
    letting TemporaryDirectory clean up first raises WinError 32 and masks the
    assertion result.
    """
    from persistence_assembly import open_persistence, profile_scope

    with tempfile.TemporaryDirectory() as tmp:
        db = open_persistence(profile_scope(home=Path(tmp) / name))
        try:
            yield db
        finally:
            db.close()


def _make_agent(session_db, session_id):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=session_db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.compression_in_place = True
    agent._session_db_created = True

    def _fake_compress(messages, current_tokens=None, focus_topic=None, force=False):
        # Mirrors the real compress() contract: marker-swept fresh dicts.
        return [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"},
            {"role": "assistant", "content": "kept reply 1"},
            {"role": "user", "content": "kept question"},
            {"role": "assistant", "content": "kept reply 2"},
        ]

    agent.context_compressor.compress = _fake_compress
    agent.context_compressor._last_compress_aborted = False
    agent.context_compressor._last_summary_error = None
    agent.context_compressor.compression_count = 1
    return agent


def _seed(db, sid, n=8):
    seed_session(db, sid, "gateway", model="test/model")
    for i in range(n):
        seed_messages(db, sid, {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"seed msg {i}",
        })


def _counts(db, sid):
    with raw_holder(db)._read_ctx() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,)
        ).fetchone()[0]
        active = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ? AND active = 1", (sid,)
        ).fetchone()[0]
    return total, active


def _repeat_search(task_id):
    from tools.builtin.files import tracking

    with tracking._read_tracker_lock:
        return tracking._bump_consecutive(tracking._task_data(task_id), ("search", "flag"))


class TestInPlaceCommitFailureRollback:
    def test_failed_commit_does_not_reinsert_the_transcript(self):
        """The store's compaction commit raises → live list must return to the snapshot."""
        from agent.context_compressor import _DB_PERSISTED_MARKER
        from agent.conversation_compression import compress_context

        with _session_db("rollback.db") as db:
            sid = "20260831_120000_rollback"
            _seed(db, sid, n=8)
            agent = _make_agent(db, sid)

            messages = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
                for i in range(8)
            ]
            agent._flush_messages_to_session_db(messages)
            assert _counts(db, sid) == (16, 16)  # 8 seeded + 8 flushed

            # The realistic trigger: a concurrent queued-follow-up drain holds
            # the write path, so the atomic commit raises instead of landing.
            # Raised from the DB method itself, so the compression path's own
            # error handling runs — nothing is stubbed out around it.
            def _locked(*_a, **_kw):
                raise RuntimeError("database is locked (concurrent drain)")

            assert [_repeat_search(sid) for _ in range(3)] == [1, 2, 3]
            with patch.object(type(db.messages), "compact", _locked):
                compressed, _prompt = compress_context(
                    agent, messages, approx_tokens=900_000, system_message="sys", task_id=sid
                )
            assert _repeat_search(sid) == 4  # Rollback retained the previous results.

            # ── Precondition: the commit genuinely did not land. Without this
            # the assertions below would pass vacuously on a path that
            # actually compacted.
            assert _counts(db, sid) == (16, 16)

            # ── The fix: the returned transcript is the pre-compression
            # snapshot, not the uncommitted compacted set.
            assert [m["content"] for m in compressed] == [
                f"m{i}" for i in range(8)
            ], "failed in-place commit must not hand back the compacted set"
            assert all(
                m.get(_DB_PERSISTED_MARKER) for m in compressed
            ), "restored rows must keep their persistence marker"

            # ── The symptom: the post-compression persist walk must not
            # re-INSERT anything. Run it twice — multiple exit paths persist.
            agent._flush_messages_to_session_db(compressed)
            agent._flush_messages_to_session_db(compressed)
            assert _counts(db, sid) == (16, 16), (
                "a failed in-place compaction re-inserted the transcript"
            )

    def test_successful_commit_still_compacts_in_place(self):
        """The rollback must not fire when the commit landed (#98450 guard)."""
        from agent.context_compressor import _DB_PERSISTED_MARKER
        from agent.conversation_compression import compress_context

        with _session_db("committed.db") as db:
            sid = "20260831_120001_committed"
            _seed(db, sid, n=8)
            agent = _make_agent(db, sid)
            agent._last_flushed_db_idx = 8

            messages = [{"role": "user", "content": f"m{i}"} for i in range(8)]
            assert [_repeat_search(sid) for _ in range(3)] == [1, 2, 3]
            compressed, _prompt = compress_context(
                agent, messages, approx_tokens=900_000, system_message="sys", task_id=sid
            )
            assert _repeat_search(sid) == 1

            total, active = _counts(db, sid)
            assert active == len(compressed) == 4, "in-place commit must compact"
            assert total == 12  # 8 soft-archived + 4 active
            assert all(m.get(_DB_PERSISTED_MARKER) for m in compressed)

            agent._flush_messages_to_session_db(compressed)
            assert _counts(db, sid) == (12, 4)


_REJECT_WRITE = {
    "handoff": "BEFORE INSERT ON messages WHEN NEW.content LIKE '%[CONTEXT COMPACTION]%'",
    "prompt": "BEFORE UPDATE OF system_prompt_hash ON sessions",
}


@pytest.mark.parametrize("in_place, fault, commits", [
    (True, None, True), (True, "handoff", False), (True, "prompt", False), (True, "after commit", True),
    (False, None, True), (False, "handoff", False), (False, "after commit", True),
    (True, "annotation", True), (False, "annotation", True),
])
def test_prompt_and_tools_follow_the_commit(monkeypatch, tmp_path, in_place, fault, commits):
    """The running prompt, its cached prefix and the tools must be the ones stored with the transcript: the
    previous ones after an aborted commit, the refreshed ones once the rewrite is durable."""
    import copy

    from agent import context_compressor, conversation_compression as cc
    from agent.agent_init_session import agent_interface
    from agent.tool_snapshot import persist_agent_tool_names
    from tests.fixtures.storage_read import conversation, session_row
    from tools.memory_tool import MemoryStore

    with _session_db(str(tmp_path / "state")) as db:
        sid = "20261222_commit_state"
        _seed(db, sid, n=0)
        agent = _make_agent(db, sid)
        agent.compression_in_place = in_place
        agent._memory_store, agent._memory_enabled = MemoryStore(), True
        # What this chat has been sending: tool text and memory older than what a refresh reads now.
        agent.tools = copy.deepcopy(agent.tools)
        agent.tools[0]["function"]["description"] = "text already sent"
        persist_agent_tool_names(agent)
        prompt = agent._cached_system_prompt = agent._build_system_prompt("sys")
        agent_interface(agent).sessions.update_system_prompt(sid, prompt)
        other = MemoryStore()
        other.load_from_disk()
        assert other.add("memory", "fact saved elsewhere")["success"]
        fields = ("_cached_system_prompt", "_cached_system_prompt_static", "_plugin_system_prompt_sections_snapshot",
                  "tools", "valid_tool_names", "_tool_snapshot_generation", "_tool_snapshot_selection")
        before = {name: getattr(agent, name, None) for name in fields}
        pin = db.sessions.get(sid).tool_pin
        messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " * 50} for i in range(8)]
        agent._flush_messages_to_session_db(messages)

        failed = []
        if fault in _REJECT_WRITE:
            raw_holder(db)._conn.execute(
                f"CREATE TEMP TRIGGER reject {_REJECT_WRITE[fault]} BEGIN SELECT RAISE(ABORT, 'store failed'); END")
        elif fault:
            def _fail(*_a, **_k):
                failed.append(fault)
                raise RuntimeError("bookkeeping failed")
            if fault == "annotation":
                from agent.compaction import conversation_compression_archive
                from persistence.conversation import messages as message_store
                target = (conversation_compression_archive if in_place else message_store, "stamp_live")
            else:
                target = (context_compressor, "stamp_db_persisted_markers") if in_place else (cc, "_carry_session_state_to_child")
            monkeypatch.setattr(*target, _fail)
        compressed, returned = cc.compress_context(agent, messages, approx_tokens=900_000, system_message="sys")
        if fault in _REJECT_WRITE:
            raw_holder(db)._conn.execute("DROP TRIGGER reject")

        row = session_row(db, agent.session_id)
        stored = [m["content"] for m in conversation(db, agent.session_id)]
        assert any("[CONTEXT COMPACTION]" in text for text in stored) is commits
        assert returned == agent._cached_system_prompt == row["system_prompt"]
        assert db.sessions.get(agent.session_id).tool_pin["tools"] == agent.tools
        assert ("fact saved elsewhere" in returned) is commits
        assert (agent.tools[0]["function"]["description"] != "text already sent") is commits
        if not commits:
            assert agent.session_id == sid
            assert [m["content"] for m in compressed] == [m["content"] for m in messages]
            for name in fields:
                assert getattr(agent, name, None) is before[name], name
            assert db.sessions.get(sid).tool_pin == pin
        if fault == "annotation":
            assert failed == [fault]
            assert (agent.session_id == sid) is in_place
            assert agent._last_compaction_in_place is in_place
            assert [m["content"] for m in compressed] == stored
            agent._flush_messages_to_session_db([*compressed, {"role": "user", "content": "next question"}])

    if fault == "annotation":
        with _session_db(str(tmp_path / "state")) as resumed:
            assert resumed.sessions.get(agent.session_id).system_prompt == returned
            assert [m["content"] for m in conversation(resumed, agent.session_id)] == [*stored, "next question"]


def _in_thread(work):
    """Run ``work`` on another thread, as a gateway ``/reload mcp`` does, and wait for it; a hang fails."""
    failed = []

    def _run():
        try:
            work()
        except BaseException as exc:  # health: allow BLE001 -- re-raised on the test's thread below
            failed.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive(), "the reload is blocked"
    if failed:
        raise failed[0]


@pytest.fixture
def register_tool():
    from tools.registry import registry
    names = []

    def _register(name):
        names.append(name)
        registry.register(name=name, toolset="memory", handler=lambda *_a, **_k: "{}", schema={
            "name": name, "description": name, "parameters": {"type": "object", "properties": {}}})

    yield _register
    for name in names:
        registry.deregister(name)


@pytest.mark.parametrize("reload", ["none", "tools", "same tools", "selection", "backend", "before refresh", "during pin"])
def test_aborted_compaction_keeps_a_concurrent_tool_reload(monkeypatch, tmp_path, register_tool, reload):
    """An aborted compaction undoes its own tool refresh only: whatever another thread's reload settled on
    meanwhile stays, in memory and in the saved pin, as does what a reload published before the refresh."""
    from agent import delegation_backends
    from agent.conversation_compression import compress_context
    from agent.tool_snapshot import agent_tool_names, persist_agent_tool_names, refresh_agent_mcp_tools
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text('tools: {tool_search: {enabled: "off"}}\n', encoding="utf-8")
    with _session_db(str(tmp_path / "state")) as db:
        sid = "20261222_reload_race"
        _seed(db, sid, n=0)
        backend = ["default"]
        monkeypatch.setattr(delegation_backends, "saved_backend", lambda: backend[0])
        agent = _make_agent(db, sid)
        refresh_agent_mcp_tools(agent, enabled_override=["memory"])
        persist_agent_tool_names(agent)
        messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " * 50} for i in range(8)]
        agent._flush_messages_to_session_db(messages)
        original = agent_tool_names(agent)
        register_tool("compaction_tool")  # what the compaction's own refresh adds
        settled = {}

        def _reload():
            selection = None
            if reload in ("tools", "before refresh", "during pin"):
                register_tool("late_mcp")
            elif reload == "selection":
                selection = ["memory", "context_engine"]  # an empty toolset: same tools
            elif reload == "backend":
                backend[0] = "elsewhere"
            refresh_agent_mcp_tools(agent, enabled_override=selection)
            settled.update({name: getattr(agent, name) for name in (
                "tools", "valid_tool_names", "_tool_snapshot_generation", "_tool_snapshot_selection",
                "_delegation_backend", "enabled_toolsets")})

        if reload == "during pin":
            sessions, write = type(db.sessions), type(db.sessions).update_tool_pin

            def _slow_write(self, session_id, pin):
                if not settled and "compaction_tool" not in str(pin):  # the rollback's own pin, still in flight
                    _in_thread(_reload)
                write(self, session_id, pin)

            monkeypatch.setattr(sessions, "update_tool_pin", _slow_write)
        elif reload != "none":
            step = "_invalidate_system_prompt" if reload == "before refresh" else "_build_system_prompt"
            run_step = getattr(agent, step)

            def _step(*args, **kwargs):
                if not settled:
                    _in_thread(_reload)
                return run_step(*args, **kwargs)

            monkeypatch.setattr(agent, step, _step)

        raw_holder(db)._conn.execute(
            f"CREATE TEMP TRIGGER reject {_REJECT_WRITE['handoff']} BEGIN SELECT RAISE(ABORT, 'store failed'); END")
        compress_context(agent, messages, approx_tokens=900_000, system_message="sys")
        raw_holder(db)._conn.execute("DROP TRIGGER reject")

        assert bool(settled) is (reload != "none")
        for name, value in settled.items():
            assert getattr(agent, name) == value, name
        expected = {"none": [], "tools": ["compaction_tool", "late_mcp"], "during pin": ["compaction_tool", "late_mcp"],
                    "before refresh": ["compaction_tool", "late_mcp"]}.get(reload, ["compaction_tool"])
        assert sorted(agent_tool_names(agent)) == sorted([*original, *expected])
        live = agent.tools, agent._delegation_backend

    with _session_db(str(tmp_path / "state")) as reopened:
        pin = reopened.sessions.get(sid).tool_pin
        assert (pin["tools"], pin["delegation_backend"]) == live
