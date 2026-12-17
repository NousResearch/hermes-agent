"""/execute follows its chat across a ``compression.in_place: false`` rotation, and only across that: a /branch,
reset, delegated child or /new chat never sees (or accepts) another chat's handoff. Real SQLite store throughout."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.plan_execution import _store_path, context_for_agent, load_record, run_execute_command, save_record
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_session

PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n"
CONFIG = {"delegation": {"executors": {"fast": {"provider": "openrouter", "model": "exec-model"}}}}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True)
    (plans / "2026-12-14_120000-greet.md").write_text(PLAN, encoding="utf-8")
    db = open_persistence(profile_scope(home=tmp_path / "home"))
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    session_db=db, persistence=db, enabled_toolsets=[], skip_context_files=True, skip_memory=True)
    seed_session(db, agent.session_id, "cli")
    calls = []

    def run(who, arg, sender=""):
        ctx = context_for_agent(who, tmp_path, CONFIG)
        ctx = replace(ctx, spawn=lambda **kw: calls.append(kw) or {"status": "dispatched", "delegation_id": "d-1"},
                      lookup=lambda _id: None, chat_usage=dict, proposer=sender)
        return run_execute_command(ctx, arg)

    try:
        yield SimpleNamespace(db=db, agent=agent, calls=calls, run=run)
    finally:
        agent.close()
        db.close()


def _rotate(agent):
    """The real legacy rotation: only the summary model is stubbed."""
    compressor = MagicMock(compression_count=1, last_prompt_tokens=0, last_completion_tokens=0,
                           _last_summary_error=None, _last_compress_aborted=False)
    compressor.compress.return_value = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}]
    agent.context_compressor, agent._compression_feasibility_checked = compressor, True
    agent.compression_in_place = False
    before = agent.session_id
    agent._compress_context([{"role": "user", "content": "history " * 200}], "sys", approx_tokens=10000)
    assert agent.session_id != before
    return before


def test_handoff_survives_rotation_and_never_crosses_into_forks(chat):
    db, agent = chat.db, chat.agent
    assert "Nothing has started" in chat.run(agent, "greet --with fast")
    assert "started" in chat.run(agent, "accept")
    _rotate(agent)
    _rotate(agent)
    # Same chat after two rotations: the running handoff is still its own and cannot be accepted twice.
    assert "State: running" in chat.run(agent, "status")
    assert "Nothing to accept" in chat.run(agent, "accept")
    assert "still running" in chat.run(agent, "greet --with fast")
    assert len(chat.calls) == 1

    tip = agent.session_id
    db.sessions.end(tip, "compression")
    seed_session(db, "branch", "cli", parent_session_id=tip, model_config={"_branched_from": tip})
    seed_session(db, "reset", "cli", parent_session_id=tip, model_config={"_reset_from": tip})
    seed_session(db, "delegate", "cli", parent_session_id=tip, model_config={"_delegate_from": tip})
    seed_session(db, "fresh", "cli")
    for sid in ("branch", "reset", "delegate", "fresh"):
        other = SimpleNamespace(session_id=sid, _session_db=db, persistence=db, provider="p", model="m")
        assert "No plan handoff" in chat.run(other, "status"), sid
        assert "Nothing has started" in chat.run(other, "greet --with fast"), sid
        assert "started" in chat.run(other, "accept"), sid
    assert len(chat.calls) == 5
    # Their own handoffs never touched the original chat's.
    assert "State: running" in chat.run(agent, "status")


def _legacy(chat, sender):
    """Two rotations; returns (root, middle segment, a proposal by *sender* removed from the root)."""
    root = _rotate(chat.agent)
    middle = _rotate(chat.agent)
    chat.run(chat.agent, "greet --with fast", sender=sender)
    proposed = load_record(root)
    _store_path(root).unlink()
    return root, middle, proposed


def test_handoff_saved_under_an_older_rotated_segment_is_kept_and_guarded(chat):
    agent = chat.agent
    # Written before handoffs followed rotation, while the middle segment was live; an interrupted adoption left
    # the same record under the live segment too.
    root, middle, proposed = _legacy(chat, "alice")
    save_record(middle, proposed)
    save_record(agent.session_id, proposed)

    assert "another participant" in chat.run(agent, "accept", sender="bob")
    assert load_record(middle) is None and load_record(agent.session_id) is None
    assert asdict(load_record(root)) == asdict(proposed)
    assert not chat.calls
    assert "started" in chat.run(agent, "accept", sender="alice")
    assert "Nothing to accept" in chat.run(agent, "accept", sender="alice")
    assert len(chat.calls) == 1


def test_unreadable_root_never_yields_to_an_old_proposal(chat):
    root, middle, proposed = _legacy(chat, "alice")
    save_record(middle, proposed)
    _store_path(root).write_bytes(b'{"state":')
    for arg in ("accept", "greet --with fast", "status"):
        assert "could not be read" in chat.run(chat.agent, arg, sender="alice")
    assert not chat.calls
    assert _store_path(root).read_bytes() == b'{"state":'
    assert load_record(middle) == proposed


def test_conflicting_handoffs_do_not_disclose_other_participants_plans(chat):
    root, middle, proposed = _legacy(chat, "alice")
    save_record(root, proposed)
    save_record(middle, replace(proposed, state="running", executor="private-executor"))
    for arg in ("status", "accept", "reject", "greet --with fast"):
        reply = chat.run(chat.agent, arg, sender="bob")
        assert "another participant" in reply
        assert "greet" not in reply and "private-executor" not in reply and "running" not in reply
    assert not chat.calls


def test_old_root_proposal_never_dispatches_beside_a_newer_segment_handoff(chat):
    agent = chat.agent
    root, middle, proposed = _legacy(chat, "alice")
    save_record(root, proposed)
    running = replace(proposed, state="running", delegation_id="d-old", created_at=proposed.created_at + 1)
    save_record(middle, running)

    for arg in ("accept", "status", "greet --with fast", "reject"):
        reply = chat.run(agent, arg, sender="alice")
        assert "no telling which one is current" in reply and "running" in reply, arg
    assert not chat.calls
    assert asdict(load_record(root)) == asdict(proposed) and asdict(load_record(middle)) == asdict(running)
