"""An idle multiplexed gateway leaves a served profile's store alone until one of its files moves.

Reading every profile's store on every tick costs more than the reads: the process-wide reader pool is
smaller than a large profile set, so each poll evicted the connection the next one needed.
"""
import asyncio
import os
import sqlite3
import time
import types
from pathlib import Path

import pytest

from gateway import run
from hermes_cli.goals import manager as goals
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

pytestmark = pytest.mark.platforms("posix")  # on Windows every poll reads (utils/unchanged_empty.py)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Three served profiles with real, settled stores: ``{home: handle}``."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    homes = [root / "profiles" / name for name in ("a", "b", "c")]
    stores = {}
    for home in homes:
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        stores[home] = open_persistence(profile_scope(home=home), eager=True)
        stores[home].sessions.create(NewSession(session_id="s1", source="cli"))
        settle(home)
    monkeypatch.setattr(goals, "_DB_CACHE", {str(home): store for home, store in stores.items()})
    yield stores
    for store in stores.values():
        store.close()


def settle(home):
    """Date the profile's files outside the window in which a same-tick write could hide."""
    then = time.time() - 60
    for name in ("state.db", "state.db-wal", "config.yaml"):
        if (home / name).exists():
            os.utime(home / name, (then, then))


def commit_elsewhere(home, sql):
    """A commit through a connection the gateway's handles know nothing about, as another process makes."""
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute(sql)
    conn.close()


@pytest.mark.asyncio
async def test_handoff_poll_reads_an_unchanged_store_once_and_still_sees_another_process(served, monkeypatch):
    from gateway import run_idle_gates

    monkeypatch.setattr(run, "_handoff_watch_scopes", lambda _r: [(None, None), *((h.name, h) for h in served)])
    reads, handled, ticks = [], [], 0
    probe = run_idle_gates._profile_session_db_probe
    monkeypatch.setattr(run_idle_gates, "_profile_session_db_probe", lambda home: (reads.append(home), probe(home))[1])
    target = list(served)[1]

    class Runner:
        _run_in_executor_with_context = staticmethod(asyncio.to_thread)

        @property
        def persistence(self):
            from hermes_constants import get_hermes_home
            return served.get(Path(get_hermes_home()))

        @property
        def _running(self):
            nonlocal ticks
            ticks += 1
            if ticks == 6:
                assert sorted(reads) == sorted(served), "one read per store across five idle ticks"
                commit_elsewhere(target, "UPDATE sessions SET handoff_state='pending', handoff_platform='telegram'")
            return ticks <= 7

        async def _process_handoff(self, row, profile_name=None):
            handled.append((profile_name, row["id"]))

    sleep = asyncio.sleep
    monkeypatch.setattr(run.asyncio, "sleep", lambda _s: sleep(0))
    await asyncio.wait_for(run.GatewayRunner._handoff_watcher(Runner(), interval=0.0), timeout=30)
    assert handled == [(target.name, "s1")]


def test_disabled_auto_resume_reads_an_unchanged_profile_once(served, monkeypatch):
    from gateway import run_idle_gates
    from gateway.run_auto_resume import tick_profiles

    reads, entered = [], []
    probe = run_idle_gates._profile_session_db_probe
    monkeypatch.setattr(run_idle_gates, "_profile_session_db_probe", lambda home: (reads.append(home), probe(home))[1])
    scope = run._profile_runtime_scope
    monkeypatch.setattr(run, "_profile_runtime_scope", lambda home, *a: (entered.append(Path(home)), scope(home, *a))[1])
    first, second, _third = served
    runner = types.SimpleNamespace(_served_profile_homes={h.name: h for h in served}, _primary_profile_name="a")

    for _ in range(3):
        tick_profiles(runner)
    assert sorted(reads) == sorted(served), "one read per profile while nothing moves"
    assert entered == []

    reads.clear()
    commit_elsewhere(first, "UPDATE sessions SET title='moved'")
    (second / "config.yaml").write_text("delegation:\n  auto_resume: true\n", encoding="utf-8")
    tick_profiles(runner)
    assert reads == [first], "a store commit is read again"
    assert entered == [second], "a config edit turns the full pass on"

    entered.clear()
    settle(second)
    tick_profiles(runner)
    tick_profiles(runner)
    assert entered == [second, second], "auto-resume on is time-driven: never skipped"


def test_a_commit_to_a_linked_store_is_seen_on_the_next_poll(served):
    """An owner may link state.db to another file; its WAL then lives beside that file, not beside the link."""
    from gateway.run_idle_gates import store_files
    from utils.unchanged_empty import UnchangedEmpty

    home = next(iter(served)).with_name("linked")
    home.mkdir()
    (home / "state.db").symlink_to("current.db")
    with sqlite3.connect(home / "current.db") as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE work (id)")
        writer.commit()
        then = time.time() - 60
        for name in ("current.db", "current.db-wal"):
            os.utime(home / name, (then, then))
        watched, found = UnchangedEmpty(), []
        assert not watched.has_work("k", store_files(home), lambda: bool(found))
        writer.execute("INSERT INTO work VALUES (1)")
        writer.commit()
        found.append(1)
        assert watched.has_work("k", store_files(home), lambda: bool(found))
    writer.close()
