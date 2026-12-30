"""Backup and import of a sqlite-v2 store: the snapshot size cap counts all of its files, and an import handles the
three files as one store (F35, F36, F37)."""

import json
import sqlite3
import stat
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from tests.hermes_cli.test_backup import _advance_backup_clock, _no_real_gateway_service  # the second is autouse


@pytest.fixture
def hermes_home(tmp_path):
    """A home holding a config and a small real ``state.db``."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  provider: openrouter\n")
    conn = sqlite3.connect(str(home / "state.db"))
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT)")
    conn.execute("INSERT INTO sessions VALUES ('s1', 'hello world')")
    conn.commit()
    conn.close()
    return home


@pytest.mark.parametrize("extra", ["payloads.db", "projections.db"])
def test_the_size_cap_counts_every_file_of_the_session_store(hermes_home, extra):
    from hermes_cli.backup import create_quick_snapshot

    cap = (hermes_home / "state.db").stat().st_size + 1024
    kept = create_quick_snapshot(label="small", hermes_home=hermes_home, max_file_size=cap)
    assert (hermes_home / "state-snapshots" / kept / "state.db").exists()
    (hermes_home / extra).write_bytes(b"x" * 2048)
    _advance_backup_clock()
    skipped = create_quick_snapshot(label="large", hermes_home=hermes_home, max_file_size=cap)
    folder = hermes_home / "state-snapshots" / skipped
    assert not (folder / "state.db").exists()
    assert json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["oversized_skipped"] == ["state.db"]


def _seed_profile_store(home: Path, provider: str, sessions: list[tuple[str, list[str]]]) -> None:
    """Create a real Hermes store at *home* under *provider*, populate *sessions*
    as ``[(session_id, [message_content, ...]), ...]``, close it, and checkpoint WAL."""
    from contextlib import closing

    import persistence_assembly
    from persistence import SessionId
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_session

    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as store:
        for sid, contents in sessions:
            seed_session(store, sid, "cli")
            for text in contents:
                store.messages.append(SessionId(sid), NewMessage(role="user", content=text))
    persistence_assembly.close_all_stores()
    for name in ("state.db", "payloads.db", "projections.db"):
        db_file = home / name
        if db_file.exists():
            with closing(sqlite3.connect(db_file, isolation_level=None)) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _zip_profile_store(src_home: Path, zip_path: Path) -> None:
    """Archive config.yaml and all store .db files from *src_home* into *zip_path*."""
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in ("config.yaml", "state.db", "payloads.db", "projections.db"):
            path = src_home / name
            if path.exists():
                zf.write(path, name)


class TestImportSqliteV2Store:
    @pytest.mark.platforms("posix")
    def test_every_file_of_an_imported_store_is_owner_only(self, tmp_path, monkeypatch):
        from hermes_cli.backup import run_import

        home = tmp_path / ".hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        src = tmp_path / "src-v2"
        _seed_profile_store(src, "sqlite-v2", [("one", ["m1"])])
        zip_path = tmp_path / "v2-backup.zip"
        _zip_profile_store(src, zip_path)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) is None

        names = ("state.db", "payloads.db", "projections.db")
        assert {name: stat.S_IMODE((home / name).stat().st_mode) for name in names} == dict.fromkeys(names, 0o600)

    def test_import_sqlite_v2_over_legacy_warns_when_sessions_shrink(
        self, tmp_path, monkeypatch, capsys
    ):
        """F35: importing a sqlite-v2 backup over a legacy sqlite store must count the
        live legacy rows before config.yaml switches the provider, so the shrink warning fires."""
        from hermes_cli.backup import run_import

        home = tmp_path / ".hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        _seed_profile_store(home, "sqlite", [
            ("one", ["m1", "m2"]),
            ("two", ["m3", "m4"]),
            ("three", ["m5", "m6"]),
        ])

        src = tmp_path / "src-v2"
        _seed_profile_store(src, "sqlite-v2", [("one", ["m1"])])
        zip_path = tmp_path / "v2-backup.zip"
        _zip_profile_store(src, zip_path)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) is None

        out = capsys.readouterr().out
        assert "Session data replaced by older backup contents:" in out
        assert "state.db: 3 session(s) / 6 message(s) -> 1 / 1" in out

    def test_import_sqlite_v2_over_legacy_leaves_projections_ready_for_sessions_list(
        self, tmp_path, monkeypatch, capsys
    ):
        """F36: projections.db must be imported after state.db so restoring state.db does
        not remove it and read-only `hermes sessions list` works immediately after import."""
        from hermes_cli.backup import run_import
        from hermes_cli.sessions_cmd import cmd_sessions

        home = tmp_path / ".hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        _seed_profile_store(home, "sqlite", [("old", ["before"])])

        src = tmp_path / "src-v2"
        _seed_profile_store(src, "sqlite-v2", [("imported-chat", ["hello from v2"])])
        zip_path = tmp_path / "v2-backup.zip"
        _zip_profile_store(src, zip_path)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) is None
        capsys.readouterr()

        assert (home / "projections.db").exists()
        rc = cmd_sessions(Namespace(sessions_action="list", limit=20, source=None, include_archived=False))
        out = capsys.readouterr().out
        assert rc is None, out
        assert "imported-chat" in out

    def test_refused_state_db_import_leaves_payloads_db_untouched(
        self, tmp_path, monkeypatch
    ):
        """F37: when state.db import is refused (e.g. held by a live dashboard), payloads.db
        must not be overwritten beforehand, so newer >64 KB messages stay intact."""
        import hermes_cli.backup_restore as backup_restore_mod
        import persistence_assembly
        from hermes_cli.backup import run_import
        from persistence import SessionId

        home = tmp_path / ".hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        big = "M" * 100_000
        _seed_profile_store(home, "sqlite-v2", [("live", [big])])

        src = tmp_path / "src-v2"
        _seed_profile_store(src, "sqlite-v2", [("older", ["short"])])
        zip_path = tmp_path / "v2-backup.zip"
        _zip_profile_store(src, zip_path)

        real_restore = backup_restore_mod._safe_restore_db

        def refuse_state_db(src_path, dst_path):
            if dst_path.name == "state.db":
                return False
            return real_restore(src_path, dst_path)

        monkeypatch.setattr(backup_restore_mod, "_safe_restore_db", refuse_state_db)

        assert run_import(Namespace(zipfile=str(zip_path), force=True)) == 1

        with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as store:
            assert [row.content for row in store.messages.read_transcript(SessionId("live"))] == [big]
        persistence_assembly.close_all_stores()
