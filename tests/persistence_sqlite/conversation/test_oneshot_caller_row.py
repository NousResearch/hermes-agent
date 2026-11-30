"""A new oneshot session row logs its caller, on a fresh and an old-schema store."""

import sqlite3
from contextlib import closing

from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def test_new_oneshot_row_stores_the_exact_caller(backend, scope_a):
    sessions = backend.open(scope_a).sessions

    sessions.create(NewSession(session_id="oneshot-explicit", source="oneshot", caller="script:relay.py"))

    assert sessions.get("oneshot-explicit").caller == "script:relay.py"
    assert sessions.get("oneshot-explicit").title is None


def test_repeated_caller_tags_share_one_label(backend, scope_a):
    """The reason the caller is a column: two runs of one script carry the same tag."""
    sessions = backend.open(scope_a).sessions

    sessions.create(NewSession(session_id="oneshot-first", source="oneshot", caller="script:relay.py"))
    sessions.create(NewSession(session_id="oneshot-second", source="oneshot", caller="script:relay.py"))

    assert sessions.get("oneshot-first").caller == sessions.get("oneshot-second").caller == "script:relay.py"


def test_other_sources_record_no_caller(backend, scope_a):
    sessions = backend.open(scope_a).sessions

    sessions.create(NewSession(session_id="cli-chat", source="local"))

    assert sessions.get("cli-chat").caller is None


def test_old_schema_store_gains_the_caller_column_and_stores_a_tag(tmp_path):
    """A store from before the ``caller`` column is caught up at open, then the tag lands."""
    home = tmp_path / "profiles" / "scribe"
    home.mkdir(parents=True)
    path = home / "state.db"
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "kept", "cli")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("ALTER TABLE sessions DROP COLUMN caller")
        conn.commit()

    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(session_id="oneshot-old-schema", source="oneshot",
                                         caller="script:relay.py"))
        assert store.sessions.get("oneshot-old-schema").caller == "script:relay.py"


def test_committed_oneshot_receipt_stores_the_caller(backend, scope_a):
    """The gateway's own creation path (a committed local receipt) keeps the caller tag."""
    from dataclasses import asdict

    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_lifecycle import _now
    from gateway.session_policy import build_policy, created_surface
    from persistence.authority.bindings import local_session_id
    from persistence.sqlite.authority._local import commit_local_session
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence.sqlite.conversation._store.sessions import get_session

    db = backend.open(scope_a).holder()
    epoch = begin_runtime_epoch(db, instance_id="caller-tag-test")
    sid = local_session_id("profile", "human", "oneshot-caller")
    source = SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id="human", chat_type="dm")
    now = _now()
    entry = SessionEntry("local:" + sid, sid, now, now, origin=source, platform=Platform.LOCAL)
    policy = build_policy(
        {"source": "oneshot", "caller": "script:relay.py", "cwd": "/tmp", "model": "m", "toolsets": []},
        {"platform_toolsets": {"cli": []}}, private_secrets={},
    )
    commit_local_session(
        db, epoch=epoch,
        receipt={"profile_id": "profile", "principal_id": "human", "request_id": "oneshot-caller",
                 "session_id": sid, "route": entry.session_key, "entry": entry.to_dict(),
                 "policy": asdict(policy)},
        client_request=None, created_source=created_surface(policy.source),
    )

    row = get_session(db, sid)
    assert row is not None
    assert row["caller"] == "script:relay.py"

