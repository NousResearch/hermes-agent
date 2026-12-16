"""Meeting boundaries and recall policy (WORK-043) over a real profile store, both facades."""

import warnings

import pytest

from agent.meeting_recall import MeetingTagConflict, can_recall, is_meeting, mark_meeting
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence_assembly import open_persistence, profile_scope


def _store(home):
    home.mkdir(parents=True, exist_ok=True)
    return open_persistence(profile_scope(home=home))


def _policy(home, value):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(f"meetings:\n  recall: {value}\n", encoding="utf-8")


def _session(db, sid, **kw):
    db.sessions.create(NewSession(session_id=sid, source="cli", **kw))


def _meta_rows(db):
    return [(e.key, e.value) for e in db.state_meta.list_prefix("meeting_recall:")]


def test_policy_is_off_by_default_and_gates_only_tagged_sources(tmp_path):
    home = tmp_path / "a"
    with _store(home) as db:
        for sid in ("m1", "m2", "plain", "other"):
            _session(db, sid)
        mark_meeting(db, "m1", meeting_id="Board sync 2026-12-15", workspace="acme")
        mark_meeting(db, "m2", meeting_id="Board sync 2026-12-15", workspace="acme")
        mark_meeting(db, "m1", meeting_id="Board sync 2026-12-15", workspace="acme")  # idempotent
        rows_before = _meta_rows(db)

        assert can_recall(db, "plain", current_session_id="other")
        assert can_recall(db, "plain")
        assert not can_recall(db, "m1", current_session_id="m2")  # default off
        assert not can_recall(db, "m1", current_session_id="other")

        _policy(home, "same_meeting")
        assert can_recall(db, "m1", current_session_id="m2")
        assert not can_recall(db, "m1", current_session_id="other")
        assert not can_recall(db, "m1")
        _policy(home, "everything")  # invalid -> closed default
        assert not can_recall(db, "m1", current_session_id="m2")

        assert _meta_rows(db) == rows_before  # lookups never write
        assert all("Board" not in k + v and "acme" not in k + v for k, v in rows_before)  # digests only
        with pytest.raises(MeetingTagConflict):
            mark_meeting(db, "m1", meeting_id="Other meeting", workspace="acme")
        with pytest.raises(LookupError):
            mark_meeting(db, "missing", meeting_id="x", workspace="acme")


def test_tag_survives_compaction_and_branch_and_stays_per_profile(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _policy(a, "same_meeting")
    _policy(b, "same_meeting")
    with _store(a) as db_a, _store(b) as db_b:
        _session(db_a, "seg1")
        mark_meeting(db_a, "seg1", meeting_id="standup", workspace="ws")
        assert db_a.coordination.try_acquire_compression_lock(session_id="seg1", holder="t")
        try:
            db_a.lineage.publish_compression_child(
                "seg1", CompressionChild(session_id="seg2", source="cli"),
                [NewMessage.from_live({"role": "user", "content": "kept"})], compression_lock_holder="t")
        finally:
            db_a.coordination.release_compression_lock(session_id="seg1", holder="t")
        _session(db_a, "fork", parent_session_id="seg2", lineage_kind=SessionLineageKind.BRANCH)
        _session(db_a, "fresh", parent_session_id="seg2", lineage_kind=SessionLineageKind.RESET)
        assert is_meeting(db_a, "seg2") and is_meeting(db_a, "fork")
        assert not is_meeting(db_a, "fresh")
        assert can_recall(db_a, "seg1", current_session_id="fork")

        # Same ids in another profile's store: no collision either way.
        _session(db_b, "seg1")
        _session(db_b, "peer")
        assert not is_meeting(db_b, "seg1")
        mark_meeting(db_b, "peer", meeting_id="standup", workspace="ws")
        assert can_recall(db_b, "seg1", current_session_id="peer")  # untagged in b
        # A tag row copied from profile a (cloned state.db) never matches in b.
        for key, value in _meta_rows(db_a):
            db_b.state_meta.set(key, value)
        assert is_meeting(db_b, "seg1")
        assert not can_recall(db_b, "seg1", current_session_id="peer")


def _compress(db, parent, child, text):
    assert db.coordination.try_acquire_compression_lock(session_id=parent, holder="t")
    try:
        db.lineage.publish_compression_child(
            parent, CompressionChild(session_id=child, source="cli"),
            [NewMessage.from_live({"role": "user", "content": text})], compression_lock_holder="t")
    finally:
        db.coordination.release_compression_lock(session_id=parent, holder="t")


@pytest.mark.parametrize("child_kind", ["compression", "branch", "plain_child"])
def test_content_carrying_child_keeps_tag_after_ancestor_delete(tmp_path, child_kind):
    """Deleting the tagged ancestor (orphaning its children) must not strip the tag from a child that
    already carries the meeting's content; a /new reset child created alongside stays untagged."""
    home = tmp_path / "a"
    with _store(home) as db:
        _session(db, "seg1")
        mark_meeting(db, "seg1", meeting_id="standup", workspace="ws")
        if child_kind == "compression":
            _compress(db, "seg1", "child", "kept meeting text")
        else:
            kind = SessionLineageKind.BRANCH if child_kind == "branch" else SessionLineageKind.NONE
            _session(db, "child", parent_session_id="seg1", lineage_kind=kind)
        _session(db, "fresh", parent_session_id="seg1", lineage_kind=SessionLineageKind.RESET)
        _session(db, "other")
        rows_before = _meta_rows(db)
        assert is_meeting(db, "child") and not is_meeting(db, "fresh")
        assert _meta_rows(db) == rows_before  # lookups never write

        assert "seg1" in db.sessions.delete("seg1", media_root=str(home / "media"))
        assert db.sessions.get("seg1") is None and db.sessions.get("child") is not None
        assert is_meeting(db, "child")
        assert not can_recall(db, "child", current_session_id="other")
        assert not is_meeting(db, "fresh")


def test_sessiondb_facade_reads_the_same_tags(tmp_path):
    home = tmp_path / "a"
    _policy(home, "same_meeting")
    with _store(home) as db:
        _session(db, "m1")
        _session(db, "m2")
        mark_meeting(db, "m1", meeting_id="retro", workspace="ws")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from hermes_state import SessionDB

        legacy = SessionDB(home / "state.db")
    try:
        assert is_meeting(legacy, "m1") and not is_meeting(legacy, "m2")
        assert not can_recall(legacy, "m1", current_session_id="m2")
        mark_meeting(legacy, "m2", meeting_id="retro", workspace="ws")
        assert can_recall(legacy, "m1", current_session_id="m2")
    finally:
        legacy.close()
