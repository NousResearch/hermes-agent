"""Lessons recovered from picked older sessions: only sessions still available when the review
starts contribute, and every write the review makes is staged for approval."""

import json

from agent.session_lessons import build_recovery, check_sources
from approval import write_approval as wa
from hermes_state import SessionDB
from tools.memory_tool import MemoryStore
from tools.registry import registry
from tools.skill_provenance import _review_stage_batch, set_review_stage_batch


def _seed(db, session_id, text, **kwargs):
    db.create_session(session_id, "cli", **kwargs)
    db.append_message(session_id, "user", f"{text} broke again")
    db.append_message(session_id, "assistant", f"Fixed {text}: run scripts/run_tests.sh, never bare pytest")


def test_only_sessions_still_available_at_start_reach_the_review(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    _seed(db, "incident-a", "flaky suite alpha")
    _seed(db, "incident-b", "flaky suite beta")
    _seed(db, "hidden-c", "secret gamma")
    _seed(db, "other-d", "elsewhere delta", profile_name="work")
    db._store.sessions.set_hidden("hidden-c", True)
    refs = ["incident-a", "incident-b", "hidden-c", "other-d", "missing-e"]

    preview = {c.ref: c.excluded for c in check_sources(db, refs, profile="default")}
    assert preview["incident-a"] is None and preview["incident-b"] is None
    assert preview["hidden-c"] and preview["other-d"] and preview["missing-e"]

    db.delete_session("incident-b")  # removed between the preview and the start
    checks, snapshot, batch = build_recovery(db, refs, profile="default")
    assert [c.session_id for c in checks if c.excluded is None] == ["incident-a"]
    text = json.dumps(snapshot)
    assert "alpha" in text
    assert not any(word in text for word in ("beta", "gamma", "delta"))
    assert batch.startswith("recovered-")

    db.delete_session("incident-a")
    assert build_recovery(db, refs, profile="default")[1:] == ([], "")


def test_recovered_lesson_writes_are_staged_even_with_the_gate_off():
    store = MemoryStore()
    store.load_from_disk()
    args = {"action": "add", "target": "memory", "content": "Run scripts/run_tests.sh, never bare pytest"}
    token = set_review_stage_batch("recovered-abc123")
    try:
        result = json.loads(registry.dispatch("memory", args, store=store))
    finally:
        _review_stage_batch.reset(token)
    assert result.get("staged") is True, result
    path = store._path_for("memory")
    assert not path.exists() or "never bare pytest" not in path.read_text(encoding="utf-8")
    [record] = wa.list_pending(wa.MEMORY)
    assert record["batch"] == "recovered-abc123"

    # Control: outside a recovery batch, the default (gate off) writes directly.
    result = json.loads(registry.dispatch("memory", {**args, "content": "Another fact"}, store=store))
    assert result.get("success") and not result.get("staged")
    assert len(wa.list_pending(wa.MEMORY)) == 1
