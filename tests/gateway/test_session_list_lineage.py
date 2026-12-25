"""Owner lists read a fresh, backward-only compression lineage."""
import asyncio
import random
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.subagents import registry
from gateway import session_ancillary as ancillary
from gateway.session_transcript_subagent import _child
from persistence.core.errors import StoreContention
from persistence.core.io_guard import MemoryLock
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from terminal_backends.process_registry import ProcessSession, process_registry
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def store(tmp_path, monkeypatch):
    # The private test directory can be inside the checkout. Never seed a home there.
    monkeypatch.setattr("hermes_cli.config.ensure_hermes_home", lambda: None)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "root", "cli", end_reason="compression")
        seed_session(db, "mid", "cli", parent_session_id="root", end_reason="compression")
        seed_session(db, "sibling", "cli", parent_session_id="mid")
        yield db


@pytest.mark.parametrize("marker", ["_branched_from", "_reset_from", "_delegate_from", None])
def test_first_fork_blocks_every_earlier_ancestor(store, marker):
    config = {marker: "mid"} if marker else {}
    seed_session(store, "fork", "cli" if marker else "tool", parent_session_id="mid",
                 model_config=config, end_reason="compression")
    seed_session(store, "tip", "cli", parent_session_id="fork", model_config=config)
    for sid, expected in [("tip", {"tip", "fork"}), ("fork", {"fork"}),
                          ("sibling", {"sibling", "mid", "root"}), ("missing", {"missing"})]:
        assert store.lineage.compression_ancestors(sid) == ancillary._compression_lineage(store, sid) == expected


def test_missing_parent_matches_stock(store):
    with closing(sqlite3.connect(raw_holder(store).db_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("UPDATE sessions SET parent_session_id='missing' WHERE id='mid'")

    for sid, expected in [("mid", {"mid"}), ("sibling", {"sibling", "mid"})]:
        assert store.lineage.compression_ancestors(sid) == ancillary._compression_lineage(store, sid) == expected


def test_seeded_compression_and_fork_branches_match_stock(store):
    rng = random.Random(42)
    ids = ["root", "mid"]
    for i in range(40):
        parent = rng.choice(ids)
        marker = rng.choice(("_branched_from", "_reset_from", "_delegate_from")) if rng.random() < 0.4 else None
        sid = seed_session(store, f"node-{i}", "cli", parent_session_id=parent,
                           model_config={marker: parent} if marker else {}, end_reason="compression")
        ids.append(sid)

    for sid in ids:
        assert store.lineage.compression_ancestors(sid) == ancillary._compression_lineage(store, sid), sid


def test_cycle_and_depth_match_stock(store):
    def seed(conn):
        conn.execute("UPDATE sessions SET parent_session_id='mid' WHERE id='root'")
        conn.executemany("INSERT INTO sessions(id, parent_session_id, source, started_at, end_reason) "
                         "VALUES (?, ?, 'cli', 1, 'compression')",
                         [(str(i), str(i - 1) if i else None) for i in range(201)])

    raw_holder(store)._execute_write(seed)
    for sid, expected in [("mid", {"mid", "root"}), ("200", {str(i) for i in range(1, 201)})]:
        assert store.lineage.compression_ancestors(sid) == ancillary._compression_lineage(store, sid) == expected


def test_one_read_per_poll_and_failures_propagate(store, monkeypatch):
    holder = raw_holder(store)
    read = Mock(wraps=holder._read_ctx)
    monkeypatch.setattr(holder, "_read_ctx", read)
    assert "root" in ancillary._list_lineage(store, "sibling")
    read.assert_called_once()
    read.side_effect = sqlite3.OperationalError("database is locked")
    with pytest.raises(StoreContention):
        ancillary._list_lineage(store, "sibling")
    store.close()
    with pytest.raises(RuntimeError, match="after close"):
        ancillary._list_lineage(store, "sibling")


def test_legacy_list_keeps_its_own_walk():
    legacy = SimpleNamespace(get_compression_lineage=lambda sid: ["root", sid])
    assert ancillary._list_lineage(legacy, "tip") == {"root", "tip"}
    assert ancillary._list_lineage(legacy, "") == frozenset()


@pytest.mark.asyncio
async def test_only_owner_lists_project_and_see_other_handle_commits(store, tmp_path, monkeypatch):
    async def inline(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    ref = SimpleNamespace(session_id="sibling")
    live = SimpleNamespace(source=None, route="route", event_stream=SimpleNamespace(lock=MemoryLock("events")))
    routes = SimpleNamespace(_lock=MemoryLock("routes"), _entries={"route": ref})
    process = ProcessSession("proc", "test", session_key="route", owner_task_id="root")
    monkeypatch.setattr(process_registry, "_running", {"proc": process})
    monkeypatch.setattr(process_registry, "_finished", {})
    child = SimpleNamespace(session_id="child", _session_db=store)
    record = dict(agent=child, subagent_id="sub", owner_agent_session_id="root")
    monkeypatch.setattr(registry, "_active_subagents", {"sub": record})
    with open_persistence_reader(tmp_path) as reader:
        authority = SimpleNamespace(persistence=reader, sessions={"sibling": live}, agent=lambda ref: None,
                                    runner=SimpleNamespace(session_store=routes), authorize=lambda *args: None)
        connection = SimpleNamespace(authority=authority, actor=object())
        handlers = ancillary.handlers(connection)
        project = Mock(wraps=reader.lineage.compression_ancestors)
        monkeypatch.setattr(reader.lineage, "compression_ancestors", project)

        async def check_lists(visible):
            for method, key in (("process.list", "processes"), ("subagent.list", "subagents")):
                assert bool((await handlers[method](ref, {}))[key]) is visible
                project.assert_called_once_with("sibling")
                project.reset_mock()

        await check_lists(True)
        store.sessions.reopen("mid")
        await check_lists(False)
        store.sessions.end("mid", "compression")
        await check_lists(True)
        assert (await ancillary._owned_targets(connection, ref, {}, select=lambda p: True))[1] == ["proc"]
        assert _child(authority, live, ref, "sub") == ("child", True)
        assert not (await handlers["subagent.tail"](ref, {"subagent_id": "sub"}))["available"]
        project.assert_not_called()
        store.sessions.patch_model_config("sibling", {"_branched_from": "mid"})
        await check_lists(False)
        monkeypatch.setattr(reader.lineage, "compression_ancestors", None)
        store.sessions.patch_model_config("sibling", {"_branched_from": "root"})
        assert (await handlers["process.list"](ref, {}))["processes"]


def test_roster_cap_does_not_cap_turn_lease_or_hide_reopen(store):
    # Roster stops at 200 IDs while turn leases still walk to the root (per @rdeepmath91).
    holder = raw_holder(store)

    def seed(conn):
        conn.executemany(
            "INSERT INTO sessions(id,parent_session_id,source,started_at,end_reason) VALUES(?,?,'cli',1,?)",
            [
                (
                    f"l{i}",
                    f"l{i - 1}" if i else None,
                    "compression" if i < 201 else None,
                )
                for i in range(202)
            ],
        )

    holder._execute_write(seed)
    assert ancillary._list_lineage(store, "l201") == {f"l{i}" for i in range(2, 202)}

    lease = store.coordination
    assert lease.try_acquire_turn_lease(session_id="l0", holder="turn-root", ttl_seconds=30)
    try:
        assert not lease.try_acquire_turn_lease(
            session_id="l201", holder="turn-tip", ttl_seconds=30
        )
    finally:
        lease.release_turn_lease(session_id="l0", holder="turn-root")

    store.sessions.reopen("l200")
    assert ancillary._list_lineage(store, "l201") == {"l201"}
    assert ancillary._list_lineage(store, "unknown-session") == {"unknown-session"}
