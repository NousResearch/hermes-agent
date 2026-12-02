"""Deterministic session work-state: the machine ledger compression must not lose.

Hermes — not the model — owns the spawn tree (delegate registry) and the
auto-reset rotation (gateway). These tests pin the contract that the ledger is
written by those deterministic sites, survives corrupt/absent files, scopes by
session id, and reaches the compression summary prompt as a facts-only block.
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import session_work_state as sws
from tools import delegate_tool_registry as dt

# Home resolution: every test repoints HERMES_HOME via monkeypatch (tmp_path or the
# conftest session sandbox), matching the suite's no-real-home-I/O guard.


class _StubAgent:
    def __init__(self) -> None:
        self.steered: list[str] = []
        self._live_transcript_path: str | None = None

    def steer(self, text):
        self.steered.append(text)
        return True


def test_round_trip_and_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert sws.read_state("sess-1") == {}
    assert sws.update_state("sess-1", subagents=2) is True
    first = sws.read_state("sess-1")
    assert first["subagents"] == 2
    assert isinstance(first["updated_at"], float)
    # merge: a later update keeps sibling keys
    sws.update_state("sess-1", note="phase 2")
    second = sws.read_state("sess-1")
    assert second["subagents"] == 2 and second["note"] == "phase 2"


def test_events_append_and_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for i in range(sws._MAX_EVENTS + 5):
        sws.record_subagent_event("sess-append", "steer", f"sid-{i}")
    state = sws.read_state("sess-append")
    events = state["events"]
    assert len(events) == sws._MAX_EVENTS
    assert events[-1]["subagent_id"] == f"sid-{sws._MAX_EVENTS + 4}"  # newest kept


def test_unsafe_session_ids_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for bad in ("", "   ", "../evil", "a/b", "x" * 200, "with space"):
        assert sws.read_state(bad) == {}
        assert sws.update_state(bad, k=1) is False
        assert sws.record_subagent_event(bad, "steer", "sid") is False
    # no traversal file escaped the session sandbox
    state_dir = tmp_path / "cache" / "work-state"
    assert not state_dir.exists() or not any(state_dir.iterdir())


def test_corrupt_state_file_degrades_to_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "cache" / "work-state" / "sess-corrupt.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json at all", encoding="utf-8")
    assert sws.read_state("sess-corrupt") == {}
    # a write repairs wholesale rather than appending to garbage
    assert sws.update_state("sess-corrupt", note="fresh") is True
    assert sws.read_state("sess-corrupt")["note"] == "fresh"


def test_rotation_record_lands_on_the_fresh_session(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert sws.record_rotation("sess-fresh", "sess-exhausted", "compression_exhausted") is True
    state = sws.read_state("sess-fresh")
    assert state["recovered_from"] == "sess-exhausted"
    assert state["rotation_reason"] == "compression_exhausted"
    block = sws.format_block("sess-fresh")
    assert "sess-exhausted" in block and "session_search" in block
    # the exhausted predecessor itself has no recovered_from
    assert sws.read_state("sess-exhausted").get("recovered_from") is None


def test_format_block_empty_without_state(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert sws.format_block("") == ""
    assert sws.format_block("sess-none") == ""
    assert sws.format_block("../evil") == ""


def test_format_block_names_live_children(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _StubAgent()
    agent._live_transcript_path = "/tmp/t.jsonl"
    session_id = "sess-live-children"
    dt._register_subagent({
        "subagent_id": "sid-live-1",
        "parent_id": None,
        "goal": "port pairing routes",
        "started_at": time.time(),
        "agent": agent,
        "owner_agent_session_id": session_id,
        "accepting_steer": True,
    })
    try:
        block = sws.format_block(session_id)
        assert "Live subagents" in block
        assert "sid-live-1" in block
        assert "port pairing routes" in block
        assert "preserve verbatim" in block
        # a different session must not see the child
        assert "sid-live-1" not in sws.format_block("sess-other")
    finally:
        dt._unregister_subagent("sid-live-1", agent=agent)


def _stub_parent(session_id: str, lineage: dict | None = None):
    """A parent-agent stub; ``lineage`` maps old -> rotated session ids like the real SessionDB."""
    db = SimpleNamespace(resolve_resume_session_id=lambda sid: (lineage or {}).get(sid, sid))
    return SimpleNamespace(session_id=session_id, _session_db=db)


def test_steer_hook_writes_the_session_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session_id = "sess-hook"
    agent = _StubAgent()
    parent = _stub_parent(session_id)
    dt._register_subagent({
        "subagent_id": "sid-hook-1",
        "parent_id": None,
        "goal": "phase 1 foundations",
        "started_at": time.time(),
        "agent": agent,
        "owner_agent_session_id": session_id,
        "accepting_steer": True,
    })
    try:
        out = json.loads(dt._handle_control_action("steer", None, "course correction", parent))
        assert out["status"] == "queued"
        assert agent.steered == ["course correction"]
        events = sws.read_state(session_id)["events"]
        assert events[-1]["kind"] == "steer"
        assert events[-1]["subagent_id"] == "sid-hook-1"
        assert events[-1]["goal"] == "phase 1 foundations"
        block = sws.format_block(session_id)
        assert "sid-hook-1" in block
    finally:
        dt._unregister_subagent("sid-hook-1", agent=agent)


def test_steer_hook_writes_under_both_session_ids(tmp_path, monkeypatch):
    """Compression rotation moves the parent id; the child record keeps the old one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    spawn_time_session = "sess-spawn"
    rotated_session = "sess-rotated"
    agent = _StubAgent()
    parent = _stub_parent(rotated_session, lineage={spawn_time_session: rotated_session})
    dt._register_subagent({
        "subagent_id": "sid-both-1",
        "parent_id": None,
        "goal": "dual ledger",
        "started_at": time.time(),
        "agent": agent,
        "owner_agent_session_id": spawn_time_session,
        "accepting_steer": True,
    })
    try:
        out = json.loads(dt._handle_control_action("steer", None, "keep both", parent))
        assert out["status"] == "queued"
        for sid in (spawn_time_session, rotated_session):
            events = sws.read_state(sid)["events"]
            assert events and events[-1]["subagent_id"] == "sid-both-1"
    finally:
        dt._unregister_subagent("sid-both-1", agent=agent)


def test_steer_hook_failure_never_fails_the_action(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def _boom(*args, **kwargs):
        raise OSError("home unwritable")

    monkeypatch.setattr(sws, "update_state", _boom)
    session_id = "sess-failing-home"
    agent = _StubAgent()
    parent = _stub_parent(session_id)
    dt._register_subagent({
        "subagent_id": "sid-fail-1",
        "parent_id": None,
        "goal": "still steers",
        "started_at": time.time(),
        "agent": agent,
        "owner_agent_session_id": session_id,
        "accepting_steer": True,
    })
    try:
        out = json.loads(dt._handle_control_action("steer", None, "unwritable home", parent))
        assert out["status"] == "queued"
        assert agent.steered == ["unwritable home"]
    finally:
        dt._unregister_subagent("sid-fail-1", agent=agent)


def test_failed_steer_writes_no_ledger_entry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session_id = "sess-no-event"
    agent = _StubAgent()
    parent = _stub_parent(session_id)
    dt._register_subagent({
        "subagent_id": "sid-noevent-1",
        "parent_id": None,
        "goal": "rejected",
        "started_at": time.time(),
        "agent": agent,
        "owner_agent_session_id": session_id,
        "accepting_steer": False,  # not accepting: steer must be rejected
    })
    try:
        dt._handle_control_action("steer", None, "nope", parent)
        assert sws.read_state(session_id) == {}
    finally:
        dt._unregister_subagent("sid-noevent-1", agent=agent)


class _CompressionAgent(SimpleNamespace):
    pass


def test_compression_seam_appends_block_after_memory_context(tmp_path, monkeypatch):
    """append_work_state_block feeds the summarizer; redacted like every provider-bound context."""
    from agent.context_engine import append_work_state_block

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _CompressionAgent(session_id="sess-compress")
    # no state: memory context passes through untouched
    assert append_work_state_block(agent, "provider memory") == "provider memory"
    # a state file for the agent's session is appended after the provider context
    sws.record_rotation("sess-compress", "sess-old", "compression_exhausted")
    out = append_work_state_block(agent, "provider memory")
    assert out.startswith("provider memory\n\n")
    assert "sess-old" in out
    # redaction still applies to model-authored ledger text (steer notes can carry tokens)
    sws.update_state("sess-compress", events=[{"kind": "steer", "subagent_id": "sid-x", "note": "Bearer sk-secretvalue123"}])
    redacted = append_work_state_block(agent, "")
    assert "sk-secretvalue123" not in redacted
    # an agent without a session id never crashes the seam
    assert append_work_state_block(_CompressionAgent(), "provider memory") == "provider memory"