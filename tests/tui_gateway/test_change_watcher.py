"""The generalized change watcher (#73618): cheap on-disk signatures →
``pet.changed`` / ``cron.changed`` / ``sessions.changed`` global broadcasts.

Behavior contracts, exercised against a real temp HERMES_HOME (no mocks on the
filesystem path): first sighting seeds silently, a moved signature broadcasts
once, the sessions floor coalesces a write burst but keeps its trailing edge,
and the pet signature only moves for a *renderable* pet.
"""

import os
import sqlite3
import sys
import time
from contextlib import closing

import pytest

from tui_gateway import server


@pytest.fixture()
def watcher_home(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("display: {}\n")
    (tmp_path / "cron").mkdir()

    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    monkeypatch.setattr(server, "_pairing_roots_cache", None, raising=False)
    monkeypatch.setattr(server, "_sessions_db_sig_cache", {})
    server._reset_change_notice_state()

    events = []
    monkeypatch.setattr(
        server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload))
    )
    return tmp_path, events


def _event_payloads(events, kind):
    return [payload for ev, payload in events if ev == kind]


def _write_session_change(db_path, title):
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions "
        "(id TEXT PRIMARY KEY, title TEXT, last_activity_at REAL, message_count INTEGER)"
    )
    conn.execute(
        "INSERT INTO sessions(id, title, last_activity_at, message_count) VALUES ('s1', ?, 1, 1) "
        "ON CONFLICT(id) DO UPDATE SET title = excluded.title",
        (title,),
    )
    conn.commit()
    conn.close()


def test_first_sighting_seeds_without_broadcasting(watcher_home):
    home, events = watcher_home
    (home / "cron" / "jobs.json").write_text("[]")
    (home / "state.db").write_text("x")

    server._broadcast_watched_changes(now=0.0)

    assert events == []


def test_cron_jobs_file_move_broadcasts_cron_changed(watcher_home):
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    (home / "cron" / "jobs.json").write_text("[]")
    server._broadcast_watched_changes(now=10.0)

    assert ("cron.changed", {}) in events


def test_state_db_move_broadcasts_sessions_changed(watcher_home):
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    _write_session_change(home / "state.db", "created")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "sessions.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


def _seed_store(db_path):
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, started_at REAL, "
        "message_count INTEGER, last_activity_at REAL, last_activity_description TEXT);"
        "CREATE TABLE gateway_heartbeats (backend_id TEXT PRIMARY KEY, last_heartbeat REAL);"
        "INSERT INTO sessions VALUES ('s1', 'hello', 1, 3, 1, NULL);"
        "INSERT INTO gateway_heartbeats VALUES ('backend-1', 1);"
    )
    conn.commit()
    conn.close()


def _write(db_path, sql, *params):
    conn = sqlite3.connect(db_path)
    conn.execute(sql, params)
    conn.commit()
    conn.close()


def test_activity_heartbeats_do_not_broadcast_sessions_changed(watcher_home):
    """#98005: the gateway heartbeat and the session activity stamp rewrite state.db every
    minute with no session change. Each used to fire sessions.changed, so the Desktop
    Sessions panel refreshed on its own every heartbeat window."""
    home, events = watcher_home
    db = home / "state.db"
    _seed_store(db)
    server._broadcast_watched_changes(now=0.0)

    for tick in range(1, 4):
        time.sleep(0.02)
        _write(db, "UPDATE gateway_heartbeats SET last_heartbeat = ?", tick * 60.0)
        _write(db, "UPDATE sessions SET last_activity_at = ?, last_activity_description = ? "
                   "WHERE id = 's1'", tick * 60.0, f"tool {tick}")
        server._broadcast_watched_changes(now=tick * 10.0)

    assert not _event_payloads(events, "sessions.changed")


@pytest.mark.parametrize("sql", [
    "INSERT INTO sessions VALUES ('s2', 'new', 2, 0, 2, NULL)",
    "UPDATE sessions SET title = 'renamed' WHERE id = 's1'",
    "UPDATE sessions SET message_count = 4 WHERE id = 's1'",
    "DELETE FROM sessions WHERE id = 's1'",
])
def test_session_row_changes_broadcast_sessions_changed(watcher_home, sql):
    home, events = watcher_home
    db = home / "state.db"
    _seed_store(db)
    server._broadcast_watched_changes(now=0.0)

    time.sleep(0.02)
    _write(db, sql)
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "sessions.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


@pytest.mark.parametrize("probe", ["sessions", "profile", "shared"])
def test_locked_store_does_not_stall_the_watcher_or_replace_the_store_error(tmp_path, monkeypatch, probe):
    """One busy store must not hold up every profile on the shared watcher thread."""
    import storage_user_copy
    from persistence import StoreContention

    db = tmp_path / "state.db"
    _seed_store(db)
    locked = tmp_path / "shared-state.db" if probe == "shared" else db

    def read():
        if probe == "sessions":
            return server._session_rows_sig(db, None)
        return server._room_rows_sig(db, probe, locked, None)

    monkeypatch.setattr(storage_user_copy, "_last_init_error", "previous error")
    with closing(sqlite3.connect(locked)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        start = time.monotonic()
        with pytest.raises(StoreContention):
            read()
        assert time.monotonic() - start < 2.0
        assert storage_user_copy.get_last_init_error() == "previous error"
    _, fallback = read()
    assert not fallback


def test_unreadable_store_keeps_last_digest(watcher_home):
    """A locked/unreadable moment after a good read must not flip to the mtime signature:
    digest -> mtime -> digest would broadcast twice for nothing."""
    home, events = watcher_home
    db = home / "state.db"
    _seed_store(db)
    server._broadcast_watched_changes(now=0.0)

    db.write_text("not-sqlite")
    server._broadcast_watched_changes(now=10.0)

    assert not _event_payloads(events, "sessions.changed")


def test_projects_db_move_broadcasts_projects_changed(watcher_home):
    """#53046 / #56757: the CLI and other windows write projects.db directly, in
    processes that never touch this gateway's transports. Without a watch, a
    `hermes projects create` (or a set_primary / folder edit from another
    window) leaves the Desktop's project tree stale until an unrelated refresh."""
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    (home / "projects.db").write_text("x")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "projects.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


def test_served_profile_projects_db_move_broadcasts_projects_changed(watcher_home, monkeypatch):
    """A backend serving a sibling profile watches that profile's projects.db too —
    the sibling-home half of the sessions.changed contract (#53046)."""
    home, events = watcher_home
    coder_home = home / "profiles" / "coder"
    coder_home.mkdir(parents=True)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: home / "profiles" / name)
    assert server._profile_home("coder") == coder_home
    server._broadcast_watched_changes(now=0.0)

    (coder_home / "projects.db").write_text("x")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "projects.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["coder"]


def test_shared_projects_db_move_broadcasts_every_profile_on_the_host(watcher_home, monkeypatch):
    """Agents on one host share `<root>/projects.db`; a rename/color/share/delete written there
    must refresh every served profile's sidebar, not just the launch profile."""
    home, events = watcher_home
    coder_home = home / "profiles" / "coder"
    coder_home.mkdir(parents=True)
    monkeypatch.setattr(server, "_served_profile_homes", {coder_home})
    (home / "projects.db").write_text("x", encoding="utf-8")
    server._broadcast_watched_changes(now=0.0)

    (home / "projects.db").write_text("xx", encoding="utf-8")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "projects.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["coder", "default"]


def test_reader_empty_projects_wal_does_not_broadcast_projects_changed(watcher_home):
    """A WAL-mode reader creates an empty projects.db-wal and deletes it on close. That carries no
    commit, but counting it fired projects.changed; every client then re-read projects.tree, which
    opened projects.db again, so the long-RPC pool never drained."""
    home, events = watcher_home
    (home / "projects.db").write_text("x", encoding="utf-8")
    server._broadcast_watched_changes(now=0.0)

    (home / "projects.db-wal").write_bytes(b"")
    server._broadcast_watched_changes(now=10.0)
    (home / "projects.db-wal").unlink()
    server._broadcast_watched_changes(now=20.0)

    assert not _event_payloads(events, "projects.changed")


def test_committed_projects_wal_frames_broadcast_projects_changed(watcher_home):
    """A writer's commit lands as WAL frames before any checkpoint, so a non-empty WAL still moves."""
    home, events = watcher_home
    (home / "projects.db").write_text("x", encoding="utf-8")
    server._broadcast_watched_changes(now=0.0)

    (home / "projects.db-wal").write_bytes(b"frame")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "projects.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


def test_projects_sig_does_not_track_state_db_writes(watcher_home):
    """A state.db move must not fire projects.changed — the two stores are
    independent and their consumers refetch different surfaces."""
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    (home / "state.db").write_text("x")
    server._broadcast_watched_changes(now=10.0)

    assert not _event_payloads(events, "projects.changed")


def test_served_profile_store_move_broadcasts_sessions_changed(watcher_home, monkeypatch):
    """A backend serving a sibling profile must see that profile's state.db
    move too — otherwise a routed profile's Bot Chat never refreshes (#99333)."""
    home, events = watcher_home
    bot_home = home / "profiles" / "bot"
    bot_home.mkdir(parents=True)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: home / "profiles" / name)
    assert server._profile_home("bot") == bot_home
    server._broadcast_watched_changes(now=0.0)

    _write_session_change(bot_home / "state.db", "created")
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "sessions.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["bot"]


def test_gateway_state_move_broadcasts_platforms_changed(watcher_home):
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    (home / "gateway_state.json").write_text('{"platforms": {}}')
    server._broadcast_watched_changes(now=10.0)

    assert ("platforms.changed", {}) in events


def test_pending_pairing_request_broadcasts_pairing_changed(watcher_home):
    """A new pending request must reach the Messaging page on its own signal.

    The messaging gateway writes the pending code from a different process, and
    it moves nothing in gateway_state.json — so platforms.changed cannot stand
    in for this. Without a dedicated signal the badge stays invisible until an
    unrelated connect/disconnect happens to fire.
    """
    home, events = watcher_home
    store = home / "platforms" / "pairing"
    store.mkdir(parents=True)
    server._broadcast_watched_changes(now=0.0)

    (store / "telegram-pending.json").write_text('{"abc": {"user_id": "1"}}')
    server._broadcast_watched_changes(now=10.0)

    assert ("pairing.changed", {}) in events
    assert ("platforms.changed", {}) not in events


def test_pairing_signal_follows_a_profile_store(watcher_home):
    """Each profile keeps its own whitelist, and the page can be scoped to any."""
    home, events = watcher_home
    store = home / "profiles" / "work" / "platforms" / "pairing"
    store.mkdir(parents=True)
    (home / "profiles" / "work" / "config.yaml").write_text("{}\n")  # identity marker: a bare dir is not a profile
    server._broadcast_watched_changes(now=0.0)

    (store / "telegram-approved.json").write_text('{"u1": {"user_id": "u1"}}')
    server._broadcast_watched_changes(now=10.0)

    assert ("pairing.changed", {}) in events


def test_pairing_probe_reuses_live_profile_roots_until_the_profile_set_moves(watcher_home, monkeypatch):
    """The per-profile liveness probe (~14 stats each) runs once per profiles/ mtime + TTL, not
    on every 2 s tick (#114041 §2); ledger writes under known roots are still seen each tick,
    and a newly created profile is picked up because creating it bumps the parent's mtime."""
    import hermes_constants

    home, events = watcher_home
    live_calls = []
    real_live = hermes_constants.named_profile_is_live
    monkeypatch.setattr(hermes_constants, "named_profile_is_live",
                        lambda p: live_calls.append(p.name) or real_live(p))

    def _profile(name):
        (home / "profiles" / name / "platforms" / "pairing").mkdir(parents=True)
        (home / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")

    _profile("work")
    server._broadcast_watched_changes(now=0.0)
    (home / "profiles" / "work" / "platforms" / "pairing" / "telegram-pending.json").write_text("{}", encoding="utf-8")
    server._broadcast_watched_changes(now=10.0)
    assert events == [("pairing.changed", {})]
    assert live_calls == ["work"]  # second tick reused the cached roots, still saw the ledger

    _profile("play")
    os.utime(home / "profiles", ns=(0, 10**18))  # deterministic parent-mtime bump
    server._broadcast_watched_changes(now=20.0)
    (home / "profiles" / "play" / "platforms" / "pairing" / "discord-approved.json").write_text("{}", encoding="utf-8")
    server._broadcast_watched_changes(now=30.0)
    assert events == [("pairing.changed", {})] * 2
    assert sorted(live_calls) == ["play", "work", "work"]


def test_second_ledger_with_the_same_mtime_still_broadcasts_pairing_changed(watcher_home):
    """Coarse-timestamp filesystems give two ledgers written in one tick the same mtime; a
    newest-mtime signature cannot see the second one, so the badge for it never appears."""
    home, events = watcher_home
    store = home / "platforms" / "pairing"
    store.mkdir(parents=True)
    first = store / "telegram-pending.json"
    first.write_text("{}", encoding="utf-8")
    server._broadcast_watched_changes(now=0.0)

    second = store / "discord-pending.json"
    second.write_text("{}", encoding="utf-8")
    pinned = first.stat().st_mtime_ns
    os.utime(second, ns=(pinned, pinned))
    server._broadcast_watched_changes(now=10.0)

    assert events == [("pairing.changed", {})]


def test_sibling_projects_db_write_in_the_same_mtime_tick_broadcasts(watcher_home, monkeypatch):
    """One served profile's projects.db write that lands in the same timestamp tick as
    another's must not be masked by a newest-mtime-across-homes signature."""
    home, events = watcher_home
    coder_home = home / "profiles" / "coder"
    coder_home.mkdir(parents=True)
    monkeypatch.setattr(server, "_served_profile_homes", {coder_home})
    (home / "projects.db").write_text("x", encoding="utf-8")
    server._broadcast_watched_changes(now=0.0)

    (coder_home / "projects.db").write_text("x", encoding="utf-8")
    pinned = (home / "projects.db").stat().st_mtime_ns
    os.utime(coder_home / "projects.db", ns=(pinned, pinned))
    server._broadcast_watched_changes(now=10.0)

    payloads = _event_payloads(events, "projects.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["coder"]


def test_rate_limit_churn_does_not_broadcast_pairing_changed(watcher_home):
    """_rate_limits.json moves on every unauthorized DM, including ones that
    produce no new row — signalling on it would refetch for nothing."""
    home, events = watcher_home
    store = home / "platforms" / "pairing"
    store.mkdir(parents=True)
    (store / "telegram-pending.json").write_text("{}")
    server._broadcast_watched_changes(now=0.0)

    (store / "_rate_limits.json").write_text('{"telegram:1": 123}')
    server._broadcast_watched_changes(now=10.0)

    assert ("pairing.changed", {}) not in events


def test_sessions_floor_coalesces_burst_but_keeps_trailing_edge(watcher_home, monkeypatch):
    home, events = watcher_home
    interval, read_sigs, *rest = server._CHANGE_WATCHES["sessions.changed"]
    reads = []
    counted = (interval, lambda: reads.append(1) or read_sigs(), *rest)
    monkeypatch.setitem(server._CHANGE_WATCHES, "sessions.changed", counted)
    server._broadcast_watched_changes(now=0.0)

    _write_session_change(home / "state.db", "first")
    server._broadcast_watched_changes(now=10.0)
    events.clear()

    # A second write lands inside the 2s floor: no broadcast yet…
    time.sleep(0.02)
    _write_session_change(home / "state.db", "second")
    reads.clear()
    server._broadcast_watched_changes(now=11.0)
    assert events == []
    assert reads == []  # and no store read whose answer could not be sent

    # …but the change is not lost — it fires once the window opens.
    server._broadcast_watched_changes(now=13.0)
    payloads = _event_payloads(events, "sessions.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


def test_only_the_sessions_probe_waits_for_its_floor(watcher_home, monkeypatch):
    """Other floored watches keep probing at their own interval while a broadcast is held back."""
    probes = []

    def watch(event, interval):
        return interval, lambda: probes.append(event) or len(probes), dict

    monkeypatch.setattr(server, "_CHANGE_WATCHES", {
        "sessions.changed": watch("sessions.changed", 0.5), "platforms.changed": watch("platforms.changed", 0.5),
    })
    server._broadcast_watched_changes(now=0.0)
    server._broadcast_watched_changes(now=10.0)  # both broadcast: their floors run to 12.0 and 15.0
    probes.clear()

    server._broadcast_watched_changes(now=11.0)
    assert probes == ["platforms.changed"]


def test_pet_sig_stays_off_without_a_renderable_pet(watcher_home):
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    # Config flips enabled but no pet exists on disk → signature stays ("off",).
    (home / "config.yaml").write_text("display:\n  pet:\n    enabled: true\n    slug: boba\n")
    server._cfg_cache = None
    server._broadcast_watched_changes(now=10.0)

    assert not [e for e in events if e[0] == "pet.changed"]


def test_renderable_pet_broadcasts_meta_payload(watcher_home, monkeypatch):
    home, events = watcher_home
    (home / "config.yaml").write_text("display:\n  pet:\n    enabled: true\n    slug: boba\n")
    server._cfg_cache = None
    server._broadcast_watched_changes(now=0.0)

    sheet = home / "sheet.png"
    sheet.write_text("png")

    class FakePet:
        slug = "boba"
        display_name = "Boba"
        exists = True
        spritesheet = sheet

    monkeypatch.setattr(server, "_pet_active_selection", lambda: (True, FakePet(), 0.33))
    server._broadcast_watched_changes(now=10.0)

    pet_events = [e for e in events if e[0] == "pet.changed"]
    assert pet_events
    payload = pet_events[0][1]
    assert payload["enabled"] is True
    assert payload["slug"] == "boba"
    assert payload["spritesheetRevision"]


def test_enqueued_envelope_broadcasts_outbox_pending(watcher_home):
    """A cross-connection envelope written by the agent process must reach the
    Desktop's push-triggered drain on its own signal (#93091) — the drain poll
    is the backstop, not the transport."""
    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    server._broadcast_watched_changes(now=0.0)

    (outbox / ("a" * 32 + ".json")).write_text('{"id": "' + "a" * 32 + '"}')
    server._broadcast_watched_changes(now=10.0)

    assert ("bot_relay.outbox.pending", {}) in events


def test_named_profile_envelope_signals_and_is_delivered_after_an_empty_drain(watcher_home, monkeypatch):
    """One connection serves every profile of a machine (#171694): mail a named profile queues while the
    launch profile sends nothing must still signal the Desktop, whose drain then gets the envelope."""
    from types import SimpleNamespace

    from bots.relay import claim_pending_envelopes, enqueue_envelope

    home, events = watcher_home
    beta = home / "profiles" / "beta"
    beta.mkdir(parents=True)
    runner = SimpleNamespace(_served_profile_homes={"default": home, "beta": beta})
    monkeypatch.setitem(sys.modules, "gateway.run_api", SimpleNamespace(_ACTIVE_RUNNER=runner))
    assert claim_pending_envelopes(beta) == []
    server._broadcast_watched_changes(now=0.0)

    queued = enqueue_envelope(beta, target={"connection_id": "local", "profile": "ada", "handle": "ada"},
                              message="hi", sender_profile="beta", sender_handle="beta")
    server._broadcast_watched_changes(now=10.0)

    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}]
    assert [env["id"] for env in claim_pending_envelopes(beta)] == [queued["id"]]
    server._broadcast_watched_changes(now=20.0)
    assert len(_event_payloads(events, "bot_relay.outbox.pending")) == 1


def test_drained_outbox_does_not_rebroadcast_pending(watcher_home):
    """Signature is monotone: a drain empties outbox/ (rename → claimed/), and
    that emptying must NOT look like a change — only new envelopes fire."""
    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    envelope = outbox / ("b" * 32 + ".json")
    envelope.write_text("{}")
    server._broadcast_watched_changes(now=0.0)

    envelope.unlink()  # the Desktop drained it
    server._broadcast_watched_changes(now=10.0)
    server._broadcast_watched_changes(now=20.0)

    assert not [e for e in events if e[0] == "bot_relay.outbox.pending"]


def test_new_envelope_after_drain_fires_pending_again(watcher_home):
    """The other half of the monotone contract: the watermark must not eat
    GENUINELY new envelopes. write → drain → write-newer fires twice."""
    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    first = outbox / ("c" * 32 + ".json")
    first.write_text("{}")
    server._broadcast_watched_changes(now=0.0)
    first.write_text("{}")  # make the first sighting a change, not a seed
    bump_ns = first.stat().st_mtime_ns + 1_000_000
    os.utime(first, ns=(bump_ns, bump_ns))  # strictly newer, FS-independent
    server._broadcast_watched_changes(now=10.0)

    first.unlink()  # the Desktop drained it
    server._broadcast_watched_changes(now=20.0)

    second = outbox / ("d" * 32 + ".json")
    second.write_text("{}")
    newer_ns = bump_ns + 1_000_000  # strictly beyond the watermark
    os.utime(second, ns=(newer_ns, newer_ns))
    server._broadcast_watched_changes(now=30.0)

    assert [e for e in events if e[0] == "bot_relay.outbox.pending"] == [
        ("bot_relay.outbox.pending", {}),
        ("bot_relay.outbox.pending", {}),
    ]


def test_no_outbox_dir_never_fires_pending(watcher_home):
    _home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)
    server._broadcast_watched_changes(now=10.0)

    assert not [e for e in events if e[0] == "bot_relay.outbox.pending"]


@pytest.mark.parametrize("poll_after_drain", [True, False])
def test_backdated_envelope_moved_into_outbox_fires_pending(watcher_home, poll_after_drain):
    """#179216: renaming a staged envelope into outbox/ preserves its older mtime, which a
    monotone max-mtime watermark silently missed."""
    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    first = outbox / ("e" * 32 + ".json")
    first.write_text("{}")
    server._broadcast_watched_changes(now=0.0)

    staged = home / ("f" * 32 + ".json")
    staged.write_text("{}")
    older_ns = first.stat().st_mtime_ns - 2_000_000_000
    os.utime(staged, ns=(older_ns, older_ns))
    first.unlink()  # the Desktop drained it
    if poll_after_drain:
        server._broadcast_watched_changes(now=10.0)

    staged.rename(outbox / staged.name)  # new pending envelope, older mtime
    server._broadcast_watched_changes(now=20.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}]

    # Staying untouched or draining must not refire.
    server._broadcast_watched_changes(now=30.0)
    (outbox / staged.name).unlink()
    server._broadcast_watched_changes(now=40.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}]


def test_same_mtime_envelope_and_replacement_fire_without_drain_refire(watcher_home):
    """#179216: a second envelope in the same mtime tick (or an atomic replacement of a pending
    envelope) fires pending, while a partial drain or unchanged poll stays silent."""
    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    first = outbox / ("1" * 32 + ".json")
    first.write_text("{}")
    server._broadcast_watched_changes(now=0.0)

    second = outbox / ("2" * 32 + ".json")
    second.write_text("{}")
    pinned_ns = first.stat().st_mtime_ns
    os.utime(second, ns=(pinned_ns, pinned_ns))
    server._broadcast_watched_changes(now=10.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}]

    # Partial drain (first drained, second still pending) + unchanged poll: no spurious refire.
    first.unlink()
    server._broadcast_watched_changes(now=20.0)
    server._broadcast_watched_changes(now=30.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}]

    # Replacing a pending envelope with different content/inode at the same mtime still signals.
    replacement = home / "replacement.json"
    replacement.write_text('{"replaced": true}')
    os.utime(replacement, ns=(pinned_ns, pinned_ns))
    os.replace(replacement, second)
    server._broadcast_watched_changes(now=40.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == [{}, {}]


def test_transient_outbox_scandir_error_preserves_prior_snapshot(watcher_home, monkeypatch):
    """A transient scandir OSError (e.g. PermissionError) must not replace the confirmed
    outbox snapshot with an empty set and trigger a spurious pending alert on recovery."""
    from pathlib import Path

    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    (outbox / ("a" * 32 + ".json")).write_text("{}")
    (outbox / ("b" * 32 + ".json")).write_text("{}")
    server._broadcast_watched_changes(now=0.0)
    prior_sig = server._change_sigs["bot_relay.outbox.pending"]
    assert len(prior_sig) == 2

    real_scandir = os.scandir
    fail_scan = True

    def flaky_scandir(path="."):
        if fail_scan and Path(path) == outbox:
            raise PermissionError("transient outbox scandir failure")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", flaky_scandir)
    with pytest.raises(PermissionError, match="transient outbox scandir failure"):
        server._bot_relay_outbox_sig()
    server._broadcast_watched_changes(now=10.0)
    assert server._change_sigs["bot_relay.outbox.pending"] == prior_sig

    fail_scan = False
    server._broadcast_watched_changes(now=20.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == []
    assert server._change_sigs["bot_relay.outbox.pending"] == prior_sig


def test_transient_outbox_entry_stat_error_preserves_prior_snapshot(watcher_home, monkeypatch):
    """A transient entry.stat() OSError must not store a partial outbox snapshot that causes
    the next healthy poll to spuriously broadcast bot_relay.outbox.pending."""
    from pathlib import Path

    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    (outbox / ("a" * 32 + ".json")).write_text("{}")
    second = outbox / ("b" * 32 + ".json")
    second.write_text("{}")
    server._broadcast_watched_changes(now=0.0)
    prior_sig = server._change_sigs["bot_relay.outbox.pending"]
    assert len(prior_sig) == 2

    real_scandir = os.scandir
    fail_stat = True

    class _FlakyEntry:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.name = wrapped.name

        def stat(self, *args, **kwargs):
            if fail_stat and self.name == second.name:
                raise PermissionError("transient entry stat failure")
            return self._wrapped.stat(*args, **kwargs)

    class _WrappedScan:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return (_FlakyEntry(e) for e in self._inner)

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def flaky_scandir(path="."):
        scan = real_scandir(path)
        return _WrappedScan(scan) if Path(path) == outbox else scan

    monkeypatch.setattr(os, "scandir", flaky_scandir)
    with pytest.raises(PermissionError, match="transient entry stat failure"):
        server._bot_relay_outbox_sig()
    server._broadcast_watched_changes(now=10.0)
    assert server._change_sigs["bot_relay.outbox.pending"] == prior_sig

    fail_stat = False
    server._broadcast_watched_changes(now=20.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == []
    assert server._change_sigs["bot_relay.outbox.pending"] == prior_sig


def test_outbox_entry_unlinked_between_scandir_and_stat_succeeds_cleanly(watcher_home, monkeypatch):
    """A genuine FileNotFoundError on entry.stat() (concurrent drain) skips only that entry
    without aborting the rest of the directory scan or falsely alerting."""
    from pathlib import Path

    home, events = watcher_home
    outbox = home / "bot_relay" / "outbox"
    outbox.mkdir(parents=True)
    first = outbox / ("a" * 32 + ".json")
    second = outbox / ("b" * 32 + ".json")
    first.write_text("{}")
    second.write_text("{}")
    server._broadcast_watched_changes(now=0.0)
    assert len(server._change_sigs["bot_relay.outbox.pending"]) == 2

    real_scandir = os.scandir
    simulate_race = True

    class _RacingEntry:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.name = wrapped.name

        def stat(self, *args, **kwargs):
            if simulate_race and self.name == second.name:
                second.unlink()
                raise FileNotFoundError(second.name)
            return self._wrapped.stat(*args, **kwargs)

    class _OrderedScan:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            entries = list(self._inner.__enter__())
            # Yield the racing entry first so we also prove skipping it does not abort remaining entries.
            entries.sort(key=lambda e: e.name != second.name)
            return (_RacingEntry(e) for e in entries)

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def racing_scandir(path="."):
        scan = real_scandir(path)
        return _OrderedScan(scan) if Path(path) == outbox else scan

    monkeypatch.setattr(os, "scandir", racing_scandir)
    server._broadcast_watched_changes(now=10.0)
    remaining = server._change_sigs["bot_relay.outbox.pending"]
    assert {entry[1] for entry in remaining} == {first.name}
    assert _event_payloads(events, "bot_relay.outbox.pending") == []

    simulate_race = False
    server._broadcast_watched_changes(now=20.0)
    assert _event_payloads(events, "bot_relay.outbox.pending") == []
    assert server._change_sigs["bot_relay.outbox.pending"] == remaining


def test_broken_probe_never_kills_the_pass(watcher_home, monkeypatch):
    home, events = watcher_home
    server._broadcast_watched_changes(now=0.0)

    monkeypatch.setitem(
        server._CHANGE_WATCHES,
        "cron.changed",
        (1.0, lambda: (_ for _ in ()).throw(RuntimeError("boom")), dict),
    )
    _write_session_change(home / "state.db", "created")
    server._broadcast_watched_changes(now=10.0)

    # The broken cron probe is skipped; sessions still broadcasts.
    payloads = _event_payloads(events, "sessions.changed")
    assert len(payloads) == 1
    assert payloads[0]["profiles"] == ["default"]


def test_skill_installed_from_another_terminal_broadcasts_skills_changed(watcher_home, monkeypatch):
    """CFG-8: the gateway notices a new skill dir and tells attached clients to refetch
    ``commands.catalog``; clients never rescan disk themselves."""
    home, events = watcher_home
    import tools.skills_tool as st
    skills = home / "skills"
    skills.mkdir()
    monkeypatch.setattr(st, "SKILLS_DIR", skills)
    server._broadcast_watched_changes(now=0.0)
    assert not [e for e in events if e[0] == "skills.changed"]

    skill = skills / "new-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: new-skill\ndescription: d\n---\nbody\n")
    os.utime(skills, (time.time() + 5, time.time() + 5))
    server._broadcast_watched_changes(now=10.0)

    assert ("skills.changed", {}) in events


def test_a_skill_installed_in_another_sessions_repo_broadcasts_skills_changed(watcher_home, monkeypatch, tmp_path):
    """The gateway runs in repo A; a session's catalog resolved under repo B (its workspace, via the
    session cwd). Installing a skill in B's ``.hermes/skills`` must still notify viewers: the watcher
    signs every scope a session resolved commands in, not only the launch repo."""
    import json
    import agent.skill_commands as sc
    import tools.skills_tool as st
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    home, events = watcher_home
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "skills").mkdir()
    monkeypatch.setattr(st, "SKILLS_DIR", home / "skills")
    monkeypatch.setattr(sc, "_skill_commands_by_key", {})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    repo_a, repo_b = tmp_path / "repo-a", tmp_path / "repo-b"
    for repo in (repo_a, repo_b):
        (repo / ".git").mkdir(parents=True)
        (repo / ".hermes" / "skills").mkdir(parents=True)
    (home / "config.yaml").write_text(json.dumps({"skills": {"trusted_project_dirs": [str(repo_a), str(repo_b)]}}))
    monkeypatch.chdir(repo_a)
    st.clear_skills_cache()
    token = set_session_cwd(str(repo_b))
    try:
        assert "/workspace-only" not in sc.get_skill_commands()  # B's session catalog: publishes B's scope
    finally:
        reset_session_cwd(token)
    server._broadcast_watched_changes(now=0.0)
    assert not [e for e in events if e[0] == "skills.changed"]

    skill = repo_b / ".hermes" / "skills" / "workspace-only"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: workspace-only\ndescription: d\n---\nbody\n")
    server._broadcast_watched_changes(now=10.0)
    assert ("skills.changed", {}) in events
    token = set_session_cwd(str(repo_b))
    try:
        assert "/workspace-only" in sc.get_skill_commands()
    finally:
        reset_session_cwd(token)


def test_projects_sig_omits_profiles_with_no_store(watcher_home):
    assert server._projects_sig() == {}


def test_a_plugin_page_replaced_by_an_update_broadcasts_plugins_changed(watcher_home):
    """An app runs a copy of a plugin's page, so an update from a terminal or the daily check has to be told to it.
    What the plugin writes beside its page (its data, bytecode) is not an update."""
    home, events = watcher_home
    package = home / "plugins" / "board"
    (package / "desktop").mkdir(parents=True)
    (package / "plugin.yaml").write_text("name: board\nversion: 1.0.0\n")
    (package / "desktop" / "plugin.js").write_text("export default 1")
    server._broadcast_watched_changes(now=0.0)
    (package / "notes.json").write_text("{}")
    server._broadcast_watched_changes(now=60.0)
    assert _event_payloads(events, "plugins.changed") == []

    (package / "desktop" / "plugin.js").write_text("export default 'two'")
    server._broadcast_watched_changes(now=120.0)
    server._broadcast_watched_changes(now=180.0)

    assert _event_payloads(events, "plugins.changed") == [{}]
