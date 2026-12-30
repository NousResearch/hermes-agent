"""One profile on sqlite-v2 and its neighbour on the current store: ``hermes update`` snapshots, checks and restores each
profile's store by that profile's own provider, whichever profile runs the command."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import persistence_assembly
from hermes_cli import backup, update_cmd_config, update_cmd_maint
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_seed import seed_session

BIG = "B" * 100_000  # sqlite-v2 keeps a body this long in payloads.db


def _open(home: Path):
    return persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True)


def _set_provider(home: Path, provider: str) -> None:
    (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    from hermes_cli.profiles import create_profile
    return root, create_profile("work", no_alias=True, no_skills=True)


def _damage(state: Path) -> None:
    """Overwrite the start of the sessions table's root page; the rest, the runtime epoch included, stays readable."""
    with closing(sqlite3.connect(state, isolation_level=None)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'sessions'").fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
    with state.open("r+b") as stream:
        stream.seek((page - 1) * size)
        stream.write(b"\xff" * 8)


@pytest.mark.parametrize("neighbour", ["sqlite", "sqlite-v2"])
@pytest.mark.parametrize("running", ["sqlite", "sqlite-v2"])
def test_an_update_protects_a_neighbours_store_whatever_its_provider(homes, monkeypatch, capsys, running, neighbour):
    root, work = homes
    _set_provider(root, running)
    _set_provider(work, neighbour)
    with _open(work) as store:
        seed_session(store, "chat", "cli")
        store.messages.append(SessionId("chat"), NewMessage(role="user", content=BIG))
    persistence_assembly.close_all_stores()

    snapshots = backup.create_pre_update_snapshots_all_profiles(root)
    held = {p.name for p in (work / "state-snapshots" / snapshots["work"]).glob("*.db")}
    assert held == ({"state.db", "payloads.db", "projections.db"} if neighbour == "sqlite-v2" else {"state.db"})

    _damage(work / "state.db")
    monkeypatch.setattr(update_cmd_config, "_LAST_SIBLING_SNAPSHOTS", snapshots)
    update_cmd_maint._verify_and_restore_state_dbs_post_update(None)
    out = capsys.readouterr().out
    assert "is corrupted after update (profile work)" in out and "Auto-restored from snapshot" in out, out
    with _open(work) as store:
        assert [row.content for row in store.messages.read_transcript(SessionId("chat"))] == [BIG]


@pytest.mark.parametrize("provider", ["sqlite", "sqlite-v2"])
def test_a_backup_of_the_shared_state_file_is_that_file(homes, tmp_path, provider):
    """The root's shared-state.db lies beside state.db and goes through the same copy."""
    root, _work = homes
    _set_provider(root, provider)
    _open(root).close()
    persistence_assembly.close_all_stores()
    with closing(sqlite3.connect(root / "shared-state.db", isolation_level=None)) as conn:
        conn.execute("CREATE TABLE rooms (name TEXT)")
    assert backup._snapshot_db(root / "shared-state.db", tmp_path / "copy.db")
    with closing(sqlite3.connect(tmp_path / "copy.db")) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == [("rooms",)]


def test_a_snapshot_of_the_other_store_is_refused_and_changes_nothing(homes):
    """Taken on sqlite-v2, restored after going back: its config.yaml would name a provider the store cannot open under."""
    root, _work = homes
    _set_provider(root, "sqlite-v2")
    with _open(root) as store:
        seed_session(store, "chat", "cli")
    persistence_assembly.close_all_stores()
    snapshot = backup.create_quick_snapshot(hermes_home=root)
    for name in ("state.db", "payloads.db", "projections.db"):
        (root / name).unlink()
    _set_provider(root, "sqlite")
    with _open(root) as store:
        seed_session(store, "later", "cli")
    persistence_assembly.close_all_stores()

    assert backup.restore_quick_snapshot(snapshot, hermes_home=root) is False
    with _open(root) as store:
        assert store.sessions.get(SessionId("later")) is not None
