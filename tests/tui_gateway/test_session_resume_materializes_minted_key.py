"""``session.resume`` materializes a row for a minted-but-never-persisted key.

Bug class: the backend dies between ``session.create`` (which intentionally
writes no state.db row until the first prompt — no "Untitled" litter) and that
first ``prompt.submit``. The stored key exists client-side (pinned tile,
sidebar) but has no row anywhere, and after a restart the in-memory live-lazy
lookup can't find it either — so resume used to 4007 forever and the desktop
surfaced "no route to the backend holding this session".

The fix: when the resume target is a well-formed server-minted key
(``%Y%m%d_%H%M%S_`` + 6 hex, the exact shape ``_new_session_key()`` produces),
materialize the row and continue the normal empty resume instead of failing.
Abandoned drafts still leave no row — nothing is written until a client
explicitly resumes the exact key. Fail-closed: garbage, 8-hex runtime ids,
and titles still 4007, and lazy subagent watch windows are excluded.
"""

from __future__ import annotations

import errno
from pathlib import Path

import pytest

from persistence.conversation.sessions import SessionQuery
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope, store_exists
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server

MINTED_KEY = "20260828_053121_3427a9"  # the morning's lost session shape
EXISTING_KEY = "20260827_224618_956bf8"


@pytest.fixture()
def real_db(monkeypatch, tmp_path):
    """A real store handle behind ``_get_db``, with the heavy resume machinery off."""
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_enable_gateway_prompts", lambda: None)
    monkeypatch.setattr(server, "_find_live_session_by_key", lambda _key, _home=None: None)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *a, **k: None)
    monkeypatch.setattr(server, "_maybe_schedule_auto_continue", lambda *a, **k: None)
    monkeypatch.setattr(server, "_default_session_cwd", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(server, "_profile_configured_cwd", lambda _home: str(tmp_path))
    monkeypatch.setattr(server, "_child_run_active", lambda _key, _home=None: False)
    known = set(server._sessions)
    yield db
    with server._sessions_lock:
        for sid in [s for s in server._sessions if s not in known]:
            server._sessions.pop(sid, None)
    db.close()


def _resume(**params):
    return server.handle_request({"id": "1", "method": "session.resume", "params": params})


def _assert_resumed_ok(resp, target):
    assert "error" not in resp, resp
    assert resp["result"]["resumed"] == target
    assert resp["result"]["session_id"], "a live runtime must be registered"


def test_resume_materializes_row_for_minted_key(real_db):
    """The core fix: a minted-but-never-persisted key resumes, row now exists."""
    resp = _resume(session_id=MINTED_KEY)

    _assert_resumed_ok(resp, MINTED_KEY)
    row = session_row(real_db, MINTED_KEY)
    assert row is not None, "resume must materialize the DB row"
    assert row["source"] == "tui"
    assert row["model"] == "test-model"
    # Materialization stamps the launch profile explicitly (the #99222 contract
    # _ensure_session_db_row applies on first-prompt persistence: profile_name_for_home
    # or _current_profile_name, never NULL). A bare create_session leaves NULL, so the
    # oracle is the production expression itself, not a bare insert.
    assert row.get("profile_name") == (
        server.profile_name_for_home(None) or server._current_profile_name())


def test_resume_existing_row_unaffected(real_db):
    """A persisted session resumes normally and its row is not duplicated."""
    seed_session(real_db, EXISTING_KEY, "tui", model="test-model")
    seed_messages(real_db, EXISTING_KEY, {"role": "user", "content": "hello"})

    resp = _resume(session_id=EXISTING_KEY)

    _assert_resumed_ok(resp, EXISTING_KEY)
    # message_count stays 1 — a second create would have been an INSERT-OR-IGNORE
    # no-op, but the row must remain the same single conversation.
    assert session_row(real_db, EXISTING_KEY)["message_count"] == 1


def test_resume_garbage_id_still_4007(real_db):
    """Non-key garbage stays fail-closed: same error, no write."""
    resp = _resume(session_id="not-a-session")

    assert resp["error"]["code"] == 4007
    # nothing materialized for arbitrary strings
    assert len(real_db.sessions.list_sessions(SessionQuery(sources=("tui",)))) == 0


def test_resume_8hex_runtime_id_still_4007(real_db):
    """8-hex runtime session ids (``uuid4().hex[:8]``) are NOT stored keys."""
    resp = _resume(session_id="5a81f231")

    assert resp["error"]["code"] == 4007
    assert len(real_db.sessions.list_sessions(SessionQuery(sources=("tui",)))) == 0


def test_resume_lazy_watch_missing_key_still_4007(real_db):
    """Lazy subagent watch windows must not mint phantom rows for dead children."""
    resp = _resume(session_id=MINTED_KEY, lazy=True)

    assert resp["error"]["code"] == 4007
    assert session_row(real_db, MINTED_KEY) is None


def test_resume_minted_key_claimed_by_other_profile_fails_closed(real_db):
    """A key claimed by a live session under ANOTHER profile must not mint here.

    Mirrors test_resume_live_lazy_session's unscoped-resume fail-closed rule
    (#93296): the materialize gate must not turn a cross-profile leak into a
    phantom launch-store row. The key looks server-minted, but a live record
    owns it — routing guesses are forbidden.
    """
    record = {
        "history": [],
        "last_active": 0.0,
        "pending_title": "Bot Chat",
        "pending_hidden": True,
        "profile_home": "/tmp/other-profile",
        "running": False,
        "session_key": MINTED_KEY,
        "source": "desktop",
    }
    server._sessions["live-other-profile"] = record
    try:
        resp = _resume(session_id=MINTED_KEY)
        assert resp["error"]["code"] == 4007
        assert session_row(real_db, MINTED_KEY) is None
    finally:
        with server._sessions_lock:
            server._sessions.pop("live-other-profile", None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("20260828_053121_3427a9", True),
        ("20260827_224618_956bf8", True),
        ("5a81f231", False),  # 8-hex runtime sid
        ("fcd97d0c", False),  # 8-hex runtime sid
        ("not-a-session", False),
        ("", False),
        ("20260828_053121_3427", False),  # too-short hex tail
        ("20260828_053121_3427a9ZZ", False),  # trailing garbage
        ("Bot Chat", False),  # titles are not keys
    ],
)
def test_is_server_minted_key_shape(value, expected):
    assert server._is_server_minted_key(value) is expected

# ── Cross-store: an id another profile's store already holds is not minted ────
# A resume that reaches the wrong store (a profile's session resumed without its
# profile, so it lands on the launch store) used to mint an empty second row
# under an id that lives in another profile store: one id, two conversations.

SIBLING_KEY = "20250101_000000_abc123"  # fictional, minted shape
UNHELD_KEY = "20250101_000000_def456"  # fictional, minted shape, in no store


@pytest.fixture()
def install(real_db, monkeypatch, tmp_path):
    """``real_db`` as the default root store of an install; named profiles go under ``profiles/``."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    return real_db


def _profile(root, name, *session_ids):
    """A live named profile under ``root`` whose store holds ``session_ids`` (no store when none)."""
    home = root / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    if session_ids:
        with open_persistence(profile_scope(home=home)) as db:
            for sid in session_ids:
                seed_session(db, sid, "tui", title="Bot Chat")
                seed_messages(db, sid, {"role": "user", "content": "hi"},
                              {"role": "assistant", "content": "hello"})
    return home


def _row_in(home, session_id):
    """The row in ``home``'s store, read without creating the store."""
    scope = profile_scope(home=home)
    if not store_exists(scope):
        return None
    with open_persistence_reader(scope.profile_dir) as reader:
        return session_row(reader, session_id)


def test_unscoped_resume_of_key_held_by_profile_store_4007s_without_row(install, tmp_path):
    """Unscoped resume (launch store) of a minted-shape id that lives in a profile store."""
    bot_home = _profile(tmp_path, "bot", SIBLING_KEY)

    resp = _resume(session_id=SIBLING_KEY)

    assert resp["error"]["code"] == 4007, resp
    assert session_row(install, SIBLING_KEY) is None, "no second row in the launch store"
    assert _row_in(bot_home, SIBLING_KEY)["message_count"] == 2


def test_unreadable_profile_store_fails_closed(install, tmp_path):
    """A store that exists but cannot be read may hold the id: do not mint."""
    broken = _profile(tmp_path, "broken")
    (broken / "state.db").write_bytes(b"not a sqlite database\n" * 64)

    resp = _resume(session_id=UNHELD_KEY)

    assert resp["error"]["code"] == 4007, resp
    assert session_row(install, UNHELD_KEY) is None


def test_unlistable_profiles_folder_fails_closed(install, tmp_path, monkeypatch):
    """A backend denied ``profiles/`` lists only its own profile: siblings went unchecked, so do not mint."""
    developer_home = _profile(tmp_path, "developer")
    _profile(tmp_path, "bot", SIBLING_KEY)
    monkeypatch.setenv("HERMES_HOME", str(developer_home))
    profiles_root, real_iterdir = developer_home.parent, Path.iterdir

    def iterdir(self):
        if self == profiles_root:
            raise PermissionError(errno.EACCES, "Access is denied", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)

    resp = _resume(session_id=SIBLING_KEY, profile="developer")

    assert resp["error"]["code"] == 4007, resp
    assert _row_in(developer_home, SIBLING_KEY) is None


def test_key_in_no_store_still_materializes_beside_other_stores(install, tmp_path):
    """#96793 control: populated and store-less profiles next door do not block an id that exists nowhere."""
    bot_home = _profile(tmp_path, "bot", SIBLING_KEY)
    _profile(tmp_path, "fresh")  # live profile that has not written a store yet

    resp = _resume(session_id=UNHELD_KEY)

    _assert_resumed_ok(resp, UNHELD_KEY)
    assert session_row(install, UNHELD_KEY) is not None
    assert _row_in(bot_home, UNHELD_KEY) is None
    assert not store_exists(profile_scope(home=tmp_path / "profiles" / "fresh")), "probe must not create stores"
