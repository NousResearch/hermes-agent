"""What a recovery writes and what it leaves: both files, installable as a store, or nothing when it is refused."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence import ProfileScope, SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.admin import SessionRecoverySafetyError, SessionRecoverySourceError
from persistence.sqlite_v2 import SQLiteV2Backend
from persistence.sqlite_v2.admin import V2StoreAdmin


@pytest.fixture(autouse=True)
def _no_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_SQLITE_V2_JOB_RUNNER", "0")


def _open(home: Path):
    scope = ProfileScope(profile_dir=home, name="default")
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    return backend, backend.open(scope)


def _build(home: Path, chats: dict[str, list[str]]) -> Path:
    home.mkdir()
    backend, store = _open(home)
    for sid, texts in chats.items():
        store.sessions.create(NewSession(SessionId(sid), "cli", model="m", system_prompt=f"prompt of {sid}"))
        store.messages.append_batch(SessionId(sid), [NewMessage("assistant" if i % 2 else "user", text)
                                                     for i, text in enumerate(texts)])
    backend.close()
    for name in ("state.db", "payloads.db"):
        with closing(sqlite3.connect(home / name)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    return home / "state.db"


def _read(out: Path, chats) -> dict[str, list[str]]:
    backend, store = _open(out.parent)
    try:
        return {sid: [m.content for m in store.messages.read_conversation(SessionId(sid))] for sid in chats}
    finally:
        backend.close()


def _out(tmp_path: Path, name: str = "out") -> Path:
    (tmp_path / name).mkdir()
    return tmp_path / name / "state.db"


def test_a_recovery_names_both_files_and_they_install_as_a_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from hermes_cli.sessions_cmd import _print_second_output
    from persistence.sqlite_v2._holder import StoreHolder

    chats = {"s": ["question", "A" * 100_000]}
    db = _build(tmp_path / "home", chats)
    out = tmp_path / "recovered-state.db"
    report = V2StoreAdmin.recover_transcripts(db, out)
    bodies = tmp_path / "recovered-state.db.payloads.db"
    assert report["payloads_output"] == str(bodies) and bodies.exists()
    _print_second_output(report)
    said = capsys.readouterr().out
    assert str(bodies) in said and "as payloads.db" in said and "hermes sessions repair" in said

    installed = tmp_path / "installed"                    # what the message says to do
    installed.mkdir()
    out.rename(installed / "state.db")
    bodies.rename(installed / "payloads.db")
    assert V2StoreAdmin(installed / "state.db").opens_cleanly() is not None
    assert V2StoreAdmin(installed / "state.db", read_only=False).repair_schema()["repaired"] is True
    StoreHolder(installed / "state.db", read_only=True).close()
    assert _read(installed / "state.db", chats) == chats


def test_a_refused_recovery_leaves_no_file_and_can_be_run_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from persistence.sqlite_v2.admin import _recovery

    db = _build(tmp_path / "home", {"s": ["question", "A" * 100_000]})
    out = _out(tmp_path)

    def refuse(conn, *_args, **_kwargs):                  # what step 1 does where WAL is off or unsafe
        conn.execute("PRAGMA page_size = 4096")
        conn.execute("PRAGMA journal_mode = WAL")
        raise sqlite3.OperationalError("a sqlite-v2 store runs only in SQLite's WAL mode")
    with monkeypatch.context() as patched:
        patched.setattr(_recovery._ddl, "initialize", refuse)
        with pytest.raises(sqlite3.OperationalError, match="WAL mode"):
            V2StoreAdmin.recover_transcripts(db, out)
    assert list(out.parent.iterdir()) == []

    with closing(sqlite3.connect(db, isolation_level=None)) as conn:      # a row the new file's schema rejects
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute("INSERT INTO messages (session_id, seq, kind, role, created_at) VALUES ('s', 99, 'message', 'robot', 0)")
    with pytest.raises(SessionRecoverySourceError, match="--allow-partial"):
        V2StoreAdmin.recover_transcripts(db, out)
    assert list(out.parent.iterdir()) == []
    assert V2StoreAdmin.recover_transcripts(db, out, allow_partial=True)["verified"] is True      # what it says to do

    kept = out.read_bytes()
    with pytest.raises(SessionRecoverySafetyError, match="Refusing to overwrite"):
        V2StoreAdmin.recover_transcripts(db, out)
    assert out.read_bytes() == kept                       # a file that was there before is never removed


@pytest.mark.parametrize("where", ["a page of messages", "the schema"])
def test_a_damaged_source_is_refused_and_left_as_it_was(tmp_path: Path, where: str):
    db = _build(tmp_path / "home", {"s": ["question", "answer"]})
    with closing(sqlite3.connect(db)) as conn:
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        root = conn.execute("SELECT rootpage FROM sqlite_schema WHERE name = 'messages'").fetchone()[0]
    data = bytearray(db.read_bytes())
    if where == "the schema":
        text = b"NOT NULL REFERENCES sessions(id)"
        assert text in data
        data = data.replace(text, b"N" + b"\xfe" * 7 + text[8:])
    else:
        data[(root - 1) * size:(root - 1) * size + 8] = b"\xff" * 8
    db.write_bytes(data)
    out = _out(tmp_path)
    for allow_partial in (False, True, False):            # no option gets around it, and a second try says the same
        with pytest.raises(SessionRecoverySourceError, match="restore a backup instead") as refused:
            V2StoreAdmin.recover_transcripts(db, out, allow_partial=allow_partial)
        assert "--allow-partial" not in str(refused.value)
        assert list(out.parent.iterdir()) == [] and db.read_bytes() == data
