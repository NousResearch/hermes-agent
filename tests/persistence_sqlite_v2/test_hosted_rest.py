"""sqlite-v2 hosted rooms rest: the driver, peer and attachment repositories, the work-record capture their writes run,
and the hand-off's attachment blobs.

The behaviour every backend shares is the contract suites' (``tests/contracts/gateway/test_hosted_*``); the cases here
hold what is sqlite-v2's own: the work-record rows and triggers, the blob files, the stored-payload check a contract case
leaves to each backend's storage, what each verb costs, and that every statement it runs is registered.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

import pytest

from persistence.core import io_guard
from persistence.gateway.hosted_rooms import (
    AttachmentIntegrityError, HostedTaskIdentity, RemoteRunReceipt, RoomGrantClaims, RoomLinkRecord, TaskConflictError,
)
from persistence.sqlite_v2 import _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Store
from persistence.sqlite_v2.gateway import _hosted_store, _hosted_work, hosted_room_attachments
from persistence.sqlite_v2.gateway._hosted_store import HostedConnection, HostedFiles, shared_state_path
from session_rules.hosted_rooms import INVALID_TABLE, SOURCE_TABLE
from tests.persistence_sqlite_v2.test_hosted_core import _backend, counted

LOCAL, HANDOFF = "gw", "hand"
#: A local seat and a peer seat: the work record checks each task's and each receipt's target against the roster.
MEMBERS = [{"member_id": "m1", "profile": "p1"},
           {"member_id": "m2", "profile": "p2", "target": {"kind": "peer", "installation_id": "peer", "profile": "p2"}}]


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    _registry.close_all()


@pytest.fixture(autouse=True)
def _fresh_attachment_setup():
    """Every case starts as a new process would: the attachment setup runs on each file's first verb."""
    hosted_room_attachments._STARTED.clear()
    yield
    hosted_room_attachments._STARTED.clear()


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "profiles" / "p"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def store(home: Path) -> Iterator[SQLiteV2Store]:
    with _backend(home) as handle:
        yield handle


def _raw(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    with closing(sqlite3.connect(str(path))) as conn:
        return conn.execute(sql, params).fetchall()


def test_a_first_upload_check_on_the_root_profile_creates_no_shared_file(tmp_path: Path):
    """The root profile keeps its blobs beside the shared file; opening that file for a write imports the profile's
    rooms into it, and the Desktop then sends to that copy."""
    with _backend(tmp_path) as root:
        _room(root)
        root.hosted_room_attachments.prepare(placement="profile")
        assert not shared_state_path(tmp_path).exists()


def _room(store: SQLiteV2Store, room_id: str = "room", *, placement: str = "profile") -> None:
    store.hosted_rooms.create_room(placement=placement, room_id=room_id, name=room_id, members=MEMBERS,
                                   authority_gateway_id=LOCAL, now=100.0)


def _identity(n: int = 1, room_id: str = "room") -> HostedTaskIdentity:
    return HostedTaskIdentity(room_id, f"task-{n}", f"thread-{n}", f"turn-{n}")


def _admit(store: SQLiteV2Store, n: int = 1, *, room_id: str = "room", placement: str = "profile") -> dict:
    """Log user message ``n`` (a replay when logged already), then admit its task at that event's seq."""
    store.hosted_rooms.append_event(
        placement=placement, room_id=room_id, event_id=f"user:{room_id}:{n}", kind="message.user",
        actor={"kind": "user", "id": "u1"}, payload={"text": f"message {n}", "thread_id": f"thread-{n}"},
        authority_gateway_id=LOCAL, authority_epoch=1, now=100.0 + n)
    return dict(store.hosted_room_driver.admit_task(
        _identity(n, room_id), placement=placement, payload={"target_profile": "p1", "target_member_id": "m1",
                                                             "prompt": "hi", "source_event_seq": n}, now=100.0 + n))


def _lease(store: SQLiteV2Store, room_id: str = "room", *, placement: str = "profile"):
    return store.hosted_room_driver.acquire_lease(placement=placement, room_id=room_id, gateway_id=LOCAL,
                                                  authority_epoch=1, process_generation="proc", ttl_seconds=600.0,
                                                  now=100.0)


def _records(path: Path, table: str = SOURCE_TABLE) -> list[tuple]:
    return _raw(path, f"SELECT room_id, producer_gateway_id, producer_epoch, revision, disposition, record_json "
                      f"FROM {table} ORDER BY room_id, producer_epoch")


def _put(store: SQLiteV2Store, upload: str, data: bytes, *, room_id: str = "room", placement: str = "profile",
         now: float = 110.0) -> dict:
    return dict(store.hosted_room_attachments.put(placement=placement, room_id=room_id, upload_id=upload, kind="file",
                                                  name=f"{upload}.txt", mime="text/plain", data=data, now=now))


def _commit(store: SQLiteV2Store, meta: dict, *, room_id: str = "room", placement: str = "profile",
            event_id: str = "e1") -> None:
    entry = {key: meta[key] for key in ("attachment_id", "kind", "name", "size", "mime")}
    store.hosted_room_attachments.commit_message_with_receipt(
        placement=placement, room_id=room_id, event_id=event_id, manifest=[entry], recipient_member_ids=["m1"],
        now=120.0)


def _read(store: SQLiteV2Store, meta: dict, *, room_id: str = "room", event_id: str = "e1") -> bytes:
    return store.hosted_room_attachments.read(placement="profile", room_id=room_id,
                                              attachment_id=meta["attachment_id"], recipient_member_id="m1",
                                              event_id=event_id, now=130.0).data


def _blob_root(directory: Path) -> Path:
    return directory / _hosted_store.ATTACHMENT_DIR_NAME / "blobs"


# ------------------------------------------------------------------ work records

def test_the_open_hook_creates_the_work_record_tables_strict_with_their_triggers(store: SQLiteV2Store, home: Path):
    store.ready()
    tables = {row[1]: row[5] for row in _raw(home / "state.db", "PRAGMA table_list")}
    assert all(tables[name] == 1 for name in (SOURCE_TABLE, INVALID_TABLE))      # strict
    triggers = {row[0] for row in _raw(home / "state.db", "SELECT name FROM sqlite_master WHERE type='trigger'")}
    assert {name for name, _ in _hosted_work._TRIGGERS} <= triggers
    assert not [name for name in triggers if "budget" in name]          # no trigger sums the work-record rows


def test_each_driver_transition_commits_a_new_revision_of_the_rooms_work_record(store: SQLiteV2Store, home: Path):
    _room(store)
    _admit(store)
    [(room, producer, epoch, revision, disposition, record_json)] = _records(home / "state.db")
    record = json.loads(record_json)
    assert (room, producer, epoch, revision, disposition) == ("room", LOCAL, 1, 1, "current")
    assert [(task["task_id"], task["phase"]) for task in record["tasks"]] == [("task-1", "queued")]
    lease = _lease(store)
    store.hosted_room_driver.start_task(_identity(), lease, placement="profile", expected_cancel_generation=0,
                                        now=110.0)
    [row] = _records(home / "state.db")
    assert row[3] == 2 and [task["phase"] for task in json.loads(row[5])["tasks"]] == ["running"]
    # A replay changes nothing, so no revision is written.
    _admit(store)
    assert _records(home / "state.db")[0][3] == 2


def test_a_full_work_record_budget_leaves_the_transition_committed_without_evidence(
        store: SQLiteV2Store, home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    _room(store)
    monkeypatch.setattr(_hosted_work, "MAX_STORE_ROWS", 0)
    with caplog.at_level(logging.WARNING, logger="gateway.hosted_room_work_records"):
        assert _admit(store)["status"] == "queued"
    assert _records(home / "state.db") == []
    assert store.hosted_room_driver.get_task(_identity(), placement="profile")["status"] == "queued"
    assert "Hosted work evidence unavailable for room room" in caplog.text


def test_a_tampered_current_record_is_classified_invalid_in_place(store: SQLiteV2Store, home: Path):
    _room(store)
    _admit(store)
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:
        conn.execute(f"UPDATE {SOURCE_TABLE} SET record_json='broken'")
        conn.commit()
    _admit(store, 2)
    assert [row[4:] for row in _records(home / "state.db")] == [("invalid", "broken")]
    assert len(store.hosted_room_driver.list_tasks(placement="profile", room_id="room")) == 2


def test_an_authority_change_freezes_the_old_owners_record(store: SQLiteV2Store, home: Path):
    _room(store)
    _admit(store)
    store.hosted_room_replicas.demote_room(placement="profile", room_id="room", observed_gateway_id=HANDOFF,
                                           observed_epoch=2, local_gateway_id=LOCAL, now=110.0)
    assert [row[4] for row in _records(home / "state.db")] == ["historical"]
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="historical work record is immutable"):
            conn.execute(f"UPDATE {SOURCE_TABLE} SET record_json='{{}}'")


def test_a_capture_on_the_shared_file_creates_its_plain_tables_there(store: SQLiteV2Store, home: Path):
    store.ready()
    _room(store, placement="shared")
    _admit(store, placement="shared")
    shared = shared_state_path(home)
    tables = {row[1]: row[5] for row in _raw(shared, "PRAGMA table_list")}
    assert tables[SOURCE_TABLE] == 0                                     # main's plain layout
    assert [row[:5] for row in _records(shared)] == [("room", LOCAL, 1, 1, "current")]
    assert _records(home / "state.db") == []


def test_a_remote_run_receipt_and_its_drop_each_capture(store: SQLiteV2Store, home: Path):
    _room(store)
    receipt = RemoteRunReceipt(room_id="room", home_install_id=LOCAL, authority_gateway_id=LOCAL, authority_epoch=1,
                               member_id="m2", target_install_id="peer", target_profile="p2", task_id="task-1",
                               execution_generation=1, run_id="run-1", session_id="s-1")
    store.hosted_room_peers.upsert_remote_run_receipt(placement="profile", receipt=receipt, now=110.0)
    [row] = _records(home / "state.db")
    assert [r["run_id"] for r in json.loads(row[5])["receipts"]] == ["run-1"]
    assert store.hosted_room_peers.drop_remote_run_receipt(placement="profile", identity=receipt, run_id="run-1")
    [row] = _records(home / "state.db")
    assert (row[3], json.loads(row[5])["receipts"]) == (2, [])


# ------------------------------------------------------------------ the driver

def test_a_stored_task_payload_is_checked_on_every_read(store: SQLiteV2Store, home: Path):
    _room(store)
    _admit(store)
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:
        conn.execute("UPDATE hosted_room_driver_tasks SET payload_digest=?", ("0" * 64,))
        conn.commit()
    with pytest.raises(TaskConflictError, match="^stored task payload failed its integrity check$"):
        store.hosted_room_driver.get_task(_identity(), placement="profile")
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:
        conn.execute("UPDATE hosted_room_driver_tasks SET payload_json='{\"prompt\":\"x\"}'")
        conn.commit()
    for read in (lambda: store.hosted_room_driver.list_tasks(placement="profile", room_id="room"),
                 lambda: store.hosted_room_driver.get_task_for_turn(_identity(), placement="profile")):
        with pytest.raises(TaskConflictError, match="^stored task payload is invalid$"):
            read()


@pytest.mark.parametrize("rooms", [2, 12])
def test_room_change_rows_is_one_statement_whatever_the_rooms(store: SQLiteV2Store, rooms: int):
    for index in range(rooms):
        _room(store, f"room-{index}")
        _admit(store, room_id=f"room-{index}")
    with counted(store) as seen:
        rows = store.hosted_room_driver.room_change_rows(placement="profile")
    assert len(seen) == 1
    assert sorted(rows) == sorted(f"room-{index}" for index in range(rooms))
    assert all(change.tasks == (("task-1", "queued", 0, 0),) for change in rows.values())


def test_a_transition_costs_the_same_whatever_the_rooms_queue(store: SQLiteV2Store):
    costs = []
    for room_id, queued in (("short", 1), ("long", 15)):
        _room(store, room_id)
        for n in range(1, queued + 1):
            _admit(store, n, room_id=room_id)
        lease = _lease(store, room_id)
        with counted(store) as seen:
            store.hosted_room_driver.start_task(_identity(1, room_id), lease, placement="profile",
                                                expected_cancel_generation=0, now=110.0)
        costs.append(len(seen))
    assert costs[0] == costs[1], costs


def test_prune_deletes_one_batch_in_one_statement(store: SQLiteV2Store, home: Path):
    _room(store)
    lease = _lease(store)
    for n in range(1, 4):
        _admit(store, n)
        attempt = store.hosted_room_driver.start_task(_identity(n), lease, placement="profile",
                                                      expected_cancel_generation=0, now=110.0)
        store.hosted_room_driver.settle_task(attempt, placement="profile", settlement_id=f"s{n}", status="settled",
                                             result={"ok": True}, now=120.0 + n)
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:     # the policy sync's publication records
        conn.executemany("INSERT INTO hosted_room_policy_publications (room_id, task_id, kind, execution_generation, "
                         "seq) VALUES ('room', ?, 'turn.settled', 1, ?)", [(f"task-{n}", n) for n in range(1, 4)])
        conn.commit()
    with counted(store) as seen:
        assert store.hosted_room_driver.prune_published_terminal_tasks(placement="profile", room_id="room",
                                                                       now=200.0, retain=1) == 2
    assert len(seen) == 2                              # the candidates, then one executemany
    assert [t["identity"].task_id for t in store.hosted_room_driver.list_tasks(placement="profile",
                                                                                room_id="room")] == ["task-3"]


# ------------------------------------------------------------------ attachments

def test_blobs_are_private_files_beside_the_store_shared_by_identical_bytes(store: SQLiteV2Store, home: Path):
    _room(store)
    first, second = _put(store, "u1", b"same"), _put(store, "u2", b"same")
    [(blob_id, ref_count)] = _raw(home / "state.db", "SELECT blob_id, ref_count FROM hosted_room_attachment_blobs")
    assert ref_count == 2
    path = _blob_root(home) / blob_id
    assert path.read_bytes() == b"same"
    if os.name != "nt":                                             # Windows has no such permission bits
        assert (path.stat().st_mode & 0o777, path.parent.stat().st_mode & 0o777) == (0o600, 0o700)
    assert first["sha256"] == second["sha256"] == hashlib.sha256(b"same").hexdigest()


def _age(path: Path) -> None:
    """Make ``path`` older than the sweep's grace for files an upload may still be recording."""
    old = time.time() - hosted_room_attachments._ORPHAN_GRACE_S - 60
    os.utime(path, (old, old))


@pytest.fixture
def writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The placement of every hosted write transaction, and ``time.sleep`` calls as ``sleep``."""
    seen: list[str] = []
    write = HostedFiles.write

    def record(self: HostedFiles, placement: str, fn: Any, **kwargs: Any) -> Any:
        seen.append(placement)
        return write(self, placement, fn, **kwargs)

    monkeypatch.setattr(HostedFiles, "write", record)
    monkeypatch.setattr(hosted_room_attachments.time, "sleep", lambda seconds: seen.append(f"sleep {seconds}"))
    return seen


def test_the_prune_takes_one_room_per_transaction_with_a_gap(store: SQLiteV2Store, home: Path, writes: list[str]):
    for room_id in ("a", "b"):
        _room(store, room_id)
    _put(store, "u1", b"kept", room_id="a")
    _put(store, "u2", b"gone", room_id="a")
    _put(store, "u3", b"gone", room_id="b")
    writes.clear()
    later = 110.0 + 60 * 60 + 1
    assert store.hosted_room_attachments._prune("profile", later) == 3
    # Room a, the gap, room b, then the sweep.
    assert writes == ["profile", "sleep 0.1", "profile", "profile"]
    assert _raw(home / "state.db", "SELECT COUNT(*) FROM hosted_room_attachment_blobs") == [(0,)]
    assert list(_blob_root(home).iterdir()) == []


def test_a_room_past_the_batch_is_pruned_over_several_transactions(store: SQLiteV2Store, home: Path,
                                                                   writes: list[str]):
    _room(store)
    _put(store, "u0", b"shared bytes")
    [(blob_id,)] = _raw(home / "state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")
    batch = hosted_room_attachments._PRUNE_BATCH
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:     # rows naming the one blob, all expired
        conn.executemany(
            "INSERT INTO hosted_room_attachments (attachment_id, upload_id, room_id, kind, name, size, mime, sha256, "
            "blob_id, state, created_at, updated_at, expires_at) VALUES (?, ?, 'room', 'file', 'f', 12, 'text/plain', "
            "?, ?, 'uploaded', 1, 1, 2)",
            [(f"att_{n:032x}", f"seed-{n}", hashlib.sha256(b"shared bytes").hexdigest(), blob_id)
             for n in range(batch)])
        conn.execute("UPDATE hosted_room_attachment_blobs SET ref_count=?", (batch + 1,))
        conn.commit()
    writes.clear()
    assert store.hosted_room_attachments._prune("profile", 110.0 + 60 * 60 + 1) == batch + 1
    assert writes == ["profile", "sleep 0.1", "profile", "profile"]
    assert _raw(home / "state.db", "SELECT COUNT(*) FROM hosted_room_attachments") == [(0,)]
    assert not (_blob_root(home) / blob_id).exists()


def test_a_new_upload_writes_its_blob_before_the_transaction(store: SQLiteV2Store, home: Path,
                                                             monkeypatch: pytest.MonkeyPatch):
    _room(store)
    open_writes: list[int] = []
    active = [0]
    write, write_blob = HostedFiles.write, hosted_room_attachments._write_blob

    def tracked(self: HostedFiles, placement: str, fn: Any, **kwargs: Any) -> Any:
        active[0] += 1
        try:
            return write(self, placement, fn, **kwargs)
        finally:
            active[0] -= 1

    monkeypatch.setattr(HostedFiles, "write", tracked)
    monkeypatch.setattr(hosted_room_attachments, "_write_blob",
                        lambda target, data: (open_writes.append(active[0]), write_blob(target, data)))
    meta = _put(store, "u1", b"new bytes")
    _put(store, "u2", b"new bytes")                         # known bytes: nothing written
    assert open_writes == [0]
    _commit(store, meta)
    assert _read(store, meta) == b"new bytes"
    assert len(list(_blob_root(home).iterdir())) == 1


def test_first_touch_sweeps_staging_and_unreferenced_files(store: SQLiteV2Store, home: Path):
    _room(store)
    meta = _put(store, "u1", b"live")
    _commit(store, meta)
    root = _blob_root(home)
    stray = [root / ".tmp-crashed", root / f"blob_{'a' * 32}", root / ".prune-1-2-3-4"]
    for path in stray:
        path.write_bytes(b"x")
        _age(path)
    _age(root / _raw(home / "state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")[0][0])
    in_flight = [root / ".tmp-uploading", root / f"blob_{'b' * 32}"]   # an upload written ahead of its row
    for path in in_flight:
        path.write_bytes(b"y")
    hosted_room_attachments._STARTED.clear()
    store.hosted_room_attachments.prepare(placement="profile", now=130.0)
    assert sorted(path.name for path in root.iterdir()) == sorted(
        [path.name for path in in_flight] + [_raw(home / "state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")[0][0]])
    assert _read(store, meta) == b"live"


def test_one_blob_directory_for_both_files_sweeps_neither_files_blobs(tmp_path: Path):
    # The install's root profile: state.db and shared-state.db sit side by side and share the blob directory.
    with _backend(tmp_path) as root_store:
        _room(root_store)
        _room(root_store, "desk", placement="shared")
        mine = _put(root_store, "u1", b"profile bytes")
        _commit(root_store, mine)
        theirs = _put(root_store, "u2", b"shared bytes", room_id="desk", placement="shared")
        _commit(root_store, theirs, room_id="desk", placement="shared")
        for path in _blob_root(tmp_path).iterdir():
            _age(path)
        hosted_room_attachments._STARTED.clear()
        for placement in ("shared", "profile"):
            root_store.hosted_room_attachments.prepare(placement=placement, now=130.0)
        assert _read(root_store, mine) == b"profile bytes"
        assert root_store.hosted_room_attachments.read(
            placement="shared", room_id="desk", attachment_id=theirs["attachment_id"], recipient_member_id="m1",
            event_id="e1", now=130.0).data == b"shared bytes"


# ------------------------------------------------------------------ the hand-off's attachment blobs

def _hand_off(store: SQLiteV2Store) -> int:
    store.hosted_room_replicas.demote_room(placement="shared", room_id="desk", observed_gateway_id=HANDOFF,
                                           observed_epoch=2, local_gateway_id=LOCAL, now=150.0)
    return store.hosted_rooms.import_fenced_rooms(epoch=None, room_ids={"desk"}, owner="alice",
                                                  local_gateway_id=LOCAL, handoff_gateway_id=HANDOFF, now=200.0)


def test_a_handed_room_brings_its_attachment_blobs(store: SQLiteV2Store, home: Path, tmp_path: Path):
    _room(store, "desk", placement="shared")
    meta = _put(store, "u1", b"handed bytes", room_id="desk", placement="shared")
    _commit(store, meta, room_id="desk", placement="shared")
    assert _hand_off(store) == 1
    assert _read(store, meta, room_id="desk") == b"handed bytes"
    [(blob_id, ref_count)] = _raw(home / "state.db", "SELECT blob_id, ref_count FROM hosted_room_attachment_blobs")
    assert ref_count == 1 and (_blob_root(home) / blob_id).read_bytes() == b"handed bytes"
    # The shared file is only read.
    assert (_blob_root(tmp_path) / blob_id).is_file()


def test_a_handed_blob_the_profile_holds_already_is_shared_not_copied(store: SQLiteV2Store, home: Path):
    _room(store)
    _put(store, "mine", b"common")
    _room(store, "desk", placement="shared")
    meta = _put(store, "u1", b"common", room_id="desk", placement="shared")
    _commit(store, meta, room_id="desk", placement="shared")
    _hand_off(store)
    assert _raw(home / "state.db", "SELECT COUNT(*), SUM(ref_count) FROM hosted_room_attachment_blobs") == [(1, 2)]
    assert len(list(_blob_root(home).iterdir())) == 1
    assert _read(store, meta, room_id="desk") == b"common"


def test_a_handed_blob_the_profile_holds_but_lost_is_written_back(store: SQLiteV2Store, home: Path):
    _room(store)
    mine = _put(store, "mine", b"common")
    _commit(store, mine)
    for path in _blob_root(home).iterdir():
        path.unlink()
    _room(store, "desk", placement="shared")
    meta = _put(store, "u1", b"common", room_id="desk", placement="shared")
    _commit(store, meta, room_id="desk", placement="shared")
    _hand_off(store)
    assert _read(store, meta, room_id="desk") == b"common"
    assert _read(store, mine) == b"common"


def test_a_handed_blob_in_the_one_shared_directory_is_copied_under_a_fresh_id(tmp_path: Path):
    with _backend(tmp_path) as root_store:
        _room(root_store, "desk", placement="shared")
        meta = _put(root_store, "u1", b"handed bytes", room_id="desk", placement="shared")
        _commit(root_store, meta, room_id="desk", placement="shared")
        _hand_off(root_store)
        [(shared_id,)] = _raw(tmp_path / "shared-state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")
        [(profile_id,)] = _raw(tmp_path / "state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")
        assert profile_id != shared_id
        assert {path.name for path in _blob_root(tmp_path).iterdir()} == {shared_id, profile_id}
        assert _read(root_store, meta, room_id="desk") == b"handed bytes"


def test_a_handed_blob_whose_id_the_profile_uses_for_other_bytes_takes_a_fresh_id(store: SQLiteV2Store, home: Path,
                                                                                  tmp_path: Path):
    _room(store, "desk", placement="shared")
    meta = _put(store, "u1", b"shared bytes", room_id="desk", placement="shared")
    _commit(store, meta, room_id="desk", placement="shared")
    [(shared_id,)] = _raw(tmp_path / "shared-state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")
    _room(store)
    _put(store, "mine", b"profile bytes")
    # Give the profile's blob the shared blob's id (a raw connection: foreign keys off).
    [(mine,)] = _raw(home / "state.db", "SELECT blob_id FROM hosted_room_attachment_blobs")
    with closing(sqlite3.connect(str(home / "state.db"))) as conn:
        conn.execute("UPDATE hosted_room_attachment_blobs SET blob_id=?", (shared_id,))
        conn.execute("UPDATE hosted_room_attachments SET blob_id=?", (shared_id,))
        conn.commit()
    (_blob_root(home) / mine).rename(_blob_root(home) / shared_id)
    _hand_off(store)
    blobs = dict(_raw(home / "state.db", "SELECT sha256, blob_id FROM hosted_room_attachment_blobs"))
    assert blobs[hashlib.sha256(b"profile bytes").hexdigest()] == shared_id
    assert blobs[hashlib.sha256(b"shared bytes").hexdigest()] not in (shared_id, mine)
    assert _read(store, meta, room_id="desk") == b"shared bytes"
    assert (_blob_root(home) / shared_id).read_bytes() == b"profile bytes"


def test_a_handed_blob_missing_from_the_shared_root_arrives_unavailable(store: SQLiteV2Store, tmp_path: Path):
    _room(store, "desk", placement="shared")
    meta = _put(store, "u1", b"lost", room_id="desk", placement="shared")
    _commit(store, meta, room_id="desk", placement="shared")
    for path in _blob_root(tmp_path).iterdir():
        path.unlink()
    assert _hand_off(store) == 1
    with pytest.raises(AttachmentIntegrityError):
        _read(store, meta, room_id="desk")


# ------------------------------------------------------------------ the memory-lock guard

def test_a_contended_shared_write_checks_the_guard_before_waiting(store: SQLiteV2Store, home: Path,
                                                                 monkeypatch: pytest.MonkeyPatch):
    _room(store, placement="shared")
    lock = _hosted_store._file_lock(shared_state_path(home))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    assert lock.acquire(timeout=1)                     # another write of this process holds the file
    try:
        with io_guard.MemoryLock("test.v2.hosted.rest"):
            with pytest.raises(io_guard.StorageIOUnderMemoryLock):
                _room(store, "other", placement="shared")
    finally:
        lock.release()


# ------------------------------------------------------------------ every statement is registered

def test_every_statement_the_rest_runs_on_either_file_is_registered(store: SQLiteV2Store,
                                                                    monkeypatch: pytest.MonkeyPatch):
    seen: list[str] = []
    execute, executemany = HostedConnection.execute, HostedConnection.executemany

    def record(self: HostedConnection, sql: str, params: Any = ()) -> Any:
        seen.append(sql)
        return execute(self, sql, params)

    def record_many(self: HostedConnection, sql: str, seq: Any) -> Any:
        seen.append(sql)
        return executemany(self, sql, seq)

    monkeypatch.setattr(HostedConnection, "execute", record)
    monkeypatch.setattr(HostedConnection, "executemany", record_many)
    claims = RoomGrantClaims(room_id="room", home_install_id=LOCAL, authority_gateway_id=LOCAL, authority_epoch=1,
                             member_id="m2", target_install_id="peer", target_profile="p2", issued_at=100.0)
    link = RoomLinkRecord(room_id="room", member_id="m1", target_url="https://peer", target_profile="p1", grant="g",
                          catalog_json="{}", cancellation_scope_id="c", trace_id="t", transport_security="tls",
                          status="ready", updated_at=100.0)
    for placement in ("profile", "shared"):
        _room(store, placement=placement)
        _admit(store, placement=placement)
        lease = _lease(store, placement=placement)
        driver = store.hosted_room_driver
        attempt = driver.start_task(_identity(), lease, placement=placement, expected_cancel_generation=0, now=110.0)
        driver.mark_attempt_indeterminate(attempt, lease, placement=placement, now=111.0)
        driver.recover_room(lease, placement=placement, now=112.0)
        driver.room_task_summary(placement=placement, room_id="room", statuses=("queued", "indeterminate"))
        driver.room_change_rows(placement=placement)
        driver.release_lease(lease, placement=placement, now=113.0)
        peers = store.hosted_room_peers
        peers.upsert_room_link_record(placement=placement, record=link, max_links=10)
        peers.reserve_peer_room(placement=placement, claims=claims, expires_at=500.0, now=100.0)
        peers.revoke_room_grant_scope(placement=placement, claims=claims, expires_at=500.0, now=101.0)
        peers.hold_room_grant_revoke(placement=placement, room_id="room", member_id="m1", target_url="u", grant="h",
                                     expires_at=500.0, now=102.0)
        peers.retire_room_link_records(placement=placement, room_id="room", owe_routes=True, now=103.0)
        peers.due_room_grant_revokes(placement=placement, limit=10, now=104.0)
        peers.list_room_link_records(placement=placement)
        meta = _put(store, "u1", b"bytes", placement=placement)
        _commit(store, meta, placement=placement)
        store.hosted_room_attachments.abort_message_commit(placement=placement, room_id="room", event_id="e1",
                                                           attachment_ids=[meta["attachment_id"]], now=125.0)
    control = ("SAVEPOINT ", "RELEASE ", "ROLLBACK TO ")
    unregistered = sorted({sql for sql in seen if not sql.startswith(control) and not sql_registry.is_registered(sql)})
    assert seen and unregistered == []
