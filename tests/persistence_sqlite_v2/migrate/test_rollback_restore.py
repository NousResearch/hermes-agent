"""``migrate-store --rollback``, restore and reverse. Runs the command in a subprocess through
``kill_wrapper``. The kill points of a restore are in ``test_kill_matrix``."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate import _engine
from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

RESTORE = ["sessions", "migrate-store", "--rollback", "restore", "--yes"]
REVERSE = ["sessions", "migrate-store", "--rollback", "reverse", "--yes"]


@pytest.fixture(scope="module")
def migrated(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("rollback")
    template = kw.build_template(root / "template" / "home")
    home = kw.copy_home(template, root / "migrated" / "home")
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    return home


@pytest.fixture
def home(migrated, tmp_path) -> Path:
    return kw.copy_home(migrated, tmp_path / "case" / "home")


def _manifest(home: Path) -> dict:
    led = json.loads(Layout(home).migration_json.read_text())
    return json.loads((home / led["backup"]["dir"] / "MANIFEST.json").read_text())


def test_rollback_restore_returns_the_original_bytes(home):
    """After migrate then restore, sha256(state.db) == MANIFEST.sha256, config sqlite, sqlite-v2 files retired."""
    manifest = _manifest(home)
    v2 = {name: kw.sha(home / name) for name in V2_FILES}
    done = kw.run(home, {"argv": RESTORE})
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.sha(home / "state.db") == manifest["sha256"]
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    [retired] = list(home.glob("state.db.v2-retired-*"))
    assert {name: kw.sha(retired / name) for name in V2_FILES} == v2
    assert not (home / "payloads.db").exists() and not (home / "projections.db").exists()
    assert not (home / "state.db-wal").exists() or (home / "state.db-wal").stat().st_size == 0
    record = json.loads(Layout(home).rollback_json.read_text())
    assert record["state"] == "done" and record["pass"] is True
    assert kw.invariant(home) == []
    seen = json.loads(kw.run(home, {"kind": "inspect"}).stdout.strip().splitlines()[-1])
    assert seen["opened"] is True and seen["kind"] == "legacy"


def test_a_restored_store_migrates_again(home):
    assert kw.run(home, {"argv": RESTORE}).returncode == 0
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert kw.invariant(home) == []


def test_the_restore_prompt_counts_an_unwritten_v2_store_like_its_backup(home):
    """The prompt counts both stores by M1's measure: one session per legacy session, one message per stored row."""
    with closing(sqlite3.connect(f"{(home / 'state.db').resolve().as_uri()}?mode=ro", uri=True)) as conn:
        sessions, entries = conn.execute(
            "SELECT (SELECT COUNT(*) FROM sessions), (SELECT COUNT(*) FROM messages WHERE kind = 'compaction')"
        ).fetchone()
    assert entries, "the fixture holds compaction entries"
    prompts: list[str] = []

    def decline(text: str) -> bool:
        prompts.append(text)
        return False

    done = _engine.rollback_restore(home, confirm=decline, write_provider=lambda _p: None,
                                    reserve=lambda _home: nullcontext())
    assert done == {"status": "cancelled"}
    manifest = _manifest(home)
    assert (f"The backup holds {manifest['sessions']} sessions and {manifest['messages']} messages; the sqlite-v2 store"
            f" now holds {manifest['sessions']} sessions and {manifest['messages']} messages.") in prompts[0], prompts
    assert manifest["sessions"] == sessions


def test_rollback_without_a_mode_explains_both(home):
    done = kw.run(home, {"argv": ["sessions", "migrate-store", "--rollback"]})
    assert done.returncode == 1 and "--rollback restore" in done.stdout and "--rollback reverse" in done.stdout
    assert kw.provider(home) == "sqlite-v2" and not Layout(home).rollback.exists()


def _refused(home: Path, reason: str, done) -> None:
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"({reason})" in done.stdout, done.stdout
    assert not Layout(home).rollback_json.exists() and not list(home.glob("state.db.v2-retired-*"))


def test_rollback_refuses_with_wrong_provider(home):
    """Config sqlite refuses (wrong_provider); nothing written."""
    kw.write_config(home, "sqlite")
    _refused(home, "wrong_provider", kw.run(home, {"argv": RESTORE}))
    assert kw.store_kind(home / "state.db") == "v2"


@pytest.fixture
def template_legacy(tmp_path) -> Path:
    return kw.build_template(tmp_path / "legacy" / "home")


def test_rollback_refuses_with_a_legacy_store_under_sqlite_v2(template_legacy):
    """Config sqlite-v2 over a legacy state.db is not a sqlite-v2 store (not_v2)."""
    kw.write_config(template_legacy, "sqlite-v2")
    _refused(template_legacy, "not_v2", kw.run(template_legacy, {"argv": RESTORE}))


def test_rollback_refuses_with_holders(home):
    """A second process holding the sqlite-v2 state.db refuses (held); the sqlite-v2 store stays live."""
    holder = subprocess.Popen([sys.executable, "-c", (
        "import sqlite3, sys, time\n"
        "c = sqlite3.connect(sys.argv[1]); c.execute('SELECT COUNT(*) FROM sqlite_master').fetchall()\n"
        "print('ready', flush=True); time.sleep(120)\n"), str(home / "state.db")], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        done = kw.run(home, {"argv": RESTORE})
    finally:
        holder.kill()
        holder.wait()
    _refused(home, "held", done)
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"


def test_rollback_refuses_a_tampered_backup(home):
    led = json.loads(Layout(home).migration_json.read_text())
    backup = home / led["backup"]["dir"] / "state.db"
    data = bytearray(backup.read_bytes())
    data[-1] ^= 0xFF
    backup.write_bytes(bytes(data))
    _refused(home, "backup_mismatch", kw.run(home, {"argv": RESTORE}))
    assert kw.provider(home) == "sqlite-v2"


def test_rollback_refuses_without_a_recorded_backup(home):
    Layout(home).migration_json.unlink()
    _refused(home, "no_backup", kw.run(home, {"argv": RESTORE}))


def test_rollback_reverse_switches_back_to_a_rebuilt_legacy_store(home):
    """The reverse rollback: reverse_build, the reverse checks, then the reverse switch with config written last."""
    v2 = {name: kw.sha(home / name) for name in V2_FILES}
    done = kw.run(home, {"argv": REVERSE})
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    [retired] = list(home.glob("state.db.v2-retired-*"))
    assert {name: kw.sha(retired / name) for name in V2_FILES} == v2
    checks = json.loads((Layout(home).rollback / "CHECKS.json").read_text())
    assert checks["all_pass"] is True
    record = json.loads(Layout(home).rollback_json.read_text())
    assert record["mode"] == "reverse" and record["state"] == "done" and record["pass"] is True
    seen = json.loads(kw.run(home, {"kind": "inspect"}).stdout.strip().splitlines()[-1])
    assert seen["opened"] is True and seen["kind"] == "legacy"


class _Killed(BaseException):
    """A kill at one engine point, raised in-process."""


def _reverse(home: Path, monkeypatch, *, kill_at: str | None = None, progress=None) -> dict:
    """``rollback_reverse`` in-process, raising ``_Killed`` at ``kill_at``."""
    def point(name: str) -> None:
        if name == kill_at:
            raise _Killed(name)

    monkeypatch.setattr(_engine, "point", point)
    return _engine.rollback_reverse(home, write_provider=lambda name: kw.write_config(home, name),
                                    reserve=lambda _home: nullcontext(), provider_of=kw.provider,
                                    progress=progress or (lambda _info: None))


def _legacy_session(home: Path, sid: str):
    import persistence_assembly
    from persistence import SessionId
    from persistence.sqlite import SQLiteBackend

    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteBackend({scope.hermes_home_key: home / "state.db"}, read_only=True)
    try:
        return backend.open(scope).sessions.get(SessionId(sid))
    finally:
        backend.close()


def test_a_reverse_resumed_after_a_write_keeps_the_write(home, monkeypatch):
    """A session written through sqlite-v2 between a reverse killed after staging and its rerun is in the switched-back
    legacy store."""
    from tests.persistence_sqlite_v2.migrate.test_reverse import _write_new_session

    with pytest.raises(_Killed):
        _reverse(home, monkeypatch, kill_at="RV:staged")
    _write_new_session(home)
    done = _reverse(home, monkeypatch)
    assert done["status"] == "reversed" and done["pass"] is True
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert _legacy_session(home, "after") is not None


def test_a_reverse_resumed_unchanged_does_not_rebuild(home, monkeypatch):
    with pytest.raises(_Killed):
        _reverse(home, monkeypatch, kill_at="RV:staged")
    labels: list[str] = []
    done = _reverse(home, monkeypatch, progress=lambda info: labels.append(info.get("label", "")))
    assert done["status"] == "reversed" and not any("rebuild" in label.lower() for label in labels), labels


def test_a_reverse_rebuilds_a_target_changed_after_its_checks(home, monkeypatch):
    """A staged target that no longer hashes to its record is rebuilt, never switched in."""
    with pytest.raises(_Killed):
        _reverse(home, monkeypatch, kill_at="RV:staged")
    target = Layout(home).rollback_work / "state.db"
    with closing(sqlite3.connect(target)) as conn:
        sid, title = conn.execute("SELECT id, title FROM sessions ORDER BY rowid LIMIT 1").fetchone()
        conn.execute("UPDATE sessions SET title = 'tampered' WHERE id = ?", (sid,))
        conn.commit()
    done = _reverse(home, monkeypatch)
    assert done["status"] == "reversed" and done["pass"] is True
    assert _legacy_session(home, sid).title == title


def test_a_second_reverse_after_migrating_again_starts_from_its_own_work(home):
    """migrate, reverse, migrate, reverse: the second reverse does not resume the first one's finished work."""
    for argv in (REVERSE, None, REVERSE):
        done = kw.run(home, {"argv": argv} if argv else {})
        assert done.returncode == 0, done.stdout + done.stderr
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert json.loads((Layout(home).rollback / "CHECKS.json").read_text())["all_pass"] is True


def test_a_reverse_refuses_a_family_it_does_not_carry_before_writing_anything(home, monkeypatch):
    from persistence.sqlite_v2.migrate.errors import MigrationRefused

    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("INSERT INTO chat_labels (platform, scope_id, chat_id, updated_at) VALUES ('p', 's', 'c', 1)")
        conn.commit()
    with pytest.raises(MigrationRefused) as refused:
        _reverse(home, monkeypatch)
    assert refused.value.reason == "unsupported" and "chat_labels" in refused.value.detail
    assert not Layout(home).rollback.exists() and kw.provider(home) == "sqlite-v2"


def test_a_reverse_resumed_after_an_uncarried_write_refuses_and_leaves_restore_open(home, monkeypatch):
    from persistence.sqlite_v2.migrate.errors import MigrationRefused

    with pytest.raises(_Killed):
        _reverse(home, monkeypatch, kill_at="RV:staged")
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("INSERT INTO chat_labels (platform, scope_id, chat_id, updated_at) VALUES ('p', 's', 'c', 1)")
        conn.commit()
    with pytest.raises(MigrationRefused) as refused:
        _reverse(home, monkeypatch)
    assert refused.value.reason == "unsupported" and "chat_labels" in refused.value.detail
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert not Layout(home).rollback_json.exists()
    done = kw.run(home, {"argv": RESTORE})
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_reverse_whose_checks_fail_leaves_restore_open(home, monkeypatch):
    """A rebuilt store that fails the reverse checks switches nothing, drops its record and work (its CHECKS.json
    stays), and ``--rollback restore`` then returns the backup."""
    from persistence.sqlite_v2.migrate.errors import MigrationRefused

    layout = Layout(home)

    def point(name: str) -> None:
        if name == "RV:built":
            with closing(sqlite3.connect(layout.rollback_work / "state.db")) as conn:
                conn.execute("DELETE FROM messages WHERE id = (SELECT MAX(id) FROM messages)")
                conn.commit()

    monkeypatch.setattr(_engine, "point", point)
    with pytest.raises(MigrationRefused) as refused:
        _engine.rollback_reverse(home, write_provider=lambda name: kw.write_config(home, name),
                                 reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert refused.value.reason == "checks_failed"
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert json.loads((layout.rollback / "CHECKS.json").read_text())["all_pass"] is False
    assert not layout.rollback_json.exists() and not layout.rollback_work.exists()
    manifest = _manifest(home)
    done = kw.run(home, {"argv": RESTORE})
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.sha(home / "state.db") == manifest["sha256"] and kw.provider(home) == "sqlite"


def test_a_stopped_restore_asks_again_and_leaves_reverse_open(home, tmp_path):
    """Nothing is switched while the backup is copied: the user may still choose the rollback that keeps later writes."""
    stopped = kw.run(home, {"kind": "point", "target": "R:copying", "signal": "INT", "argv": RESTORE})
    assert stopped.returncode == 130, stopped.stdout + stopped.stderr
    other = kw.copy_home(home, tmp_path / "other" / "home")
    unanswered = kw.run(home, {"argv": RESTORE[:-1]})
    assert unanswered.returncode == 1 and kw.store_kind(home / "state.db") == "v2", unanswered.stdout
    done = kw.run(other, {"argv": REVERSE})
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_write_after_the_reverse_checks_is_refused_not_left_behind(home, monkeypatch):
    from persistence.sqlite_v2.migrate.errors import MigrationRefused

    def point(name: str) -> None:
        if name == "RV:staged":
            with closing(sqlite3.connect(home / "state.db")) as conn:
                conn.execute("UPDATE sessions SET title = 'late' WHERE id = 'rw'")
                conn.commit()

    monkeypatch.setattr(_engine, "point", point)
    with pytest.raises(MigrationRefused) as refused:
        _engine.rollback_reverse(home, write_provider=lambda name: kw.write_config(home, name),
                                 reserve=lambda _home: nullcontext(), provider_of=kw.provider)
    assert refused.value.reason == "changed" and kw.store_kind(home / "state.db") == "v2"
    done = kw.run(home, {"argv": REVERSE})
    assert done.returncode == 0, done.stdout + done.stderr
    with closing(sqlite3.connect(home / "state.db")) as conn:
        assert conn.execute("SELECT title FROM sessions WHERE id = 'rw'").fetchone() == ("late",)
