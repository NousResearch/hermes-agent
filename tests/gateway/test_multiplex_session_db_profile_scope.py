"""Regression coverage for #88532.

A multiplexed gateway serves every profile from one process.  ``SessionStore``
used to bind a single store handle during ``__init__``, freezing it to the
process's own root home, so a named profile's sessions were physically written
to the root ``state.db`` even though ``_profile_runtime_scope`` had already
redirected ``get_hermes_home()`` for that turn.  The rows carried the correct
``profile_name``, which is why the only visible symptom was the desktop listing
a profile's session under the default bot: the desktop reads
``profiles/<name>/state.db``, which never received the write.

These tests pin the handle to the *active* scope rather than to construction
time.  ``test_write_under_profile_scope_lands_in_profile_store`` is the one
that reproduces the report; it fails against the pre-fix code with the session
row sitting in the root store.

The second group covers #66887: scoping the handle to the *active* scope is
only half an answer, because only the inbound path ever installs one.  Every
background caller — the expiry watcher above all — walks the single
process-wide ``_entries`` dict, which holds every profile's keys, with no
scope at all, and so resolved the root store for rows living under
``profiles/<name>/``.  Those tests resolve the store from the profile encoded
in the key instead, and pin that single-profile installs still resolve exactly
where they always did.
"""

import asyncio
import sqlite3
from datetime import datetime, timezone, UTC
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import persistence_assembly

from gateway.config import GatewayConfig
from gateway.platforms.base import Platform, SessionSource
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionStore
from hermes_constants import (
    get_hermes_home,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def multiplex_homes(tmp_path, monkeypatch):
    """A root home plus a named profile home, with HERMES_HOME on the root.

    Mirrors the reported layout: one gateway process launched under the root
    home, serving a ``fitness`` profile whose store lives under
    ``profiles/fitness``.
    """
    root = tmp_path / "hermes"
    profile = root / "profiles" / "fitness"
    root.mkdir(parents=True)
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker: a bare dir is not a profile
    # Resolution goes through ``get_hermes_home()``, which is what production does;
    # ``HERMES_HOME`` keeps it inside ``tmp_path``, so no real store is ever opened.
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root, profile


def _make_store(root: Path) -> SessionStore:
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(sessions_dir=root / "sessions", config=GatewayConfig())
    store._loaded = True
    return store


def _session_ids(db_path: Path) -> set:
    """Read session ids straight out of a state.db, or empty if absent."""
    if not db_path.exists():
        return set()
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT id FROM sessions").fetchall()
    except sqlite3.OperationalError:
        # No sessions table: nothing was ever written here.
        return set()
    finally:
        conn.close()
    return {r[0] for r in rows}


def test_primary_handler_rejected_route_falls_back_and_marks_sentinel(multiplex_homes):
    """A rejected explicit route sets the observable drop marker once.

    ``profile_route_rejected`` is not write-only: the primary handler stamps it
    when routing raises ``ProfileRouteRejected``, dispatches under the default
    home, and ``_handle_message``'s ingress gate reads the same marker to drop
    the message fail-closed without re-running routing.
    """
    from gateway.profile_routing import ProfileRouteRejected
    from gateway.run import GatewayRunner

    root, _profile = multiplex_homes

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    route_calls = []

    def rejecting_route(source, adapter_profile=None):
        route_calls.append(source.chat_id)
        raise ProfileRouteRejected("unserved profile")

    runner._profile_name_for_source = rejecting_route
    seen = []

    async def capture_scope(event):
        seen.append((Path(get_hermes_home()), event.source.profile_route_rejected))

    runner._handle_message = capture_scope
    source = SessionSource(
        platform=Platform.DISCORD,
        chat_id="unserved-channel",
        user_id="user-1",
    )
    event = MessageEvent(text="hi", source=source)

    handler = runner._primary_message_handler()
    asyncio.run(handler(event))
    # A second delivery must not re-run routing: the sentinel says
    # "already attempted, don't retry".
    asyncio.run(handler(event))

    assert seen == [(root, True), (root, True)]
    assert route_calls == ["unserved-channel"]
    assert source.profile_route_rejected is True


def test_primary_route_keeps_transport_authorization_scope(multiplex_homes):
    """A shared bot authorizes with its own allowlist before using routed state.

    Routed profiles commonly disable their Discord/Telegram adapters and carry
    no platform credentials or allowlists. Scoping the complete cold-message
    pipeline to that profile must not make the gateway reject a sender that the
    live primary transport already admitted.
    """
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from gateway.run import GatewayRunner

    root, profile = multiplex_homes
    (root / ".env").write_text("DISCORD_ALLOWED_USERS=user-1\n", encoding="utf-8")
    (profile / ".env").write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.adapters = {}
    runner._profile_adapters = {}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    runner.pairing_stores = {}
    seen = []

    async def capture_scope_and_auth(event):
        seen.append(
            (
                Path(get_hermes_home()),
                runner._is_user_authorized_for_source(event.source),
            )
        )

    runner._handle_message = capture_scope_and_auth
    event = MessageEvent(
        text="hello from the shared bot",
        source=SessionSource(
            platform=Platform.DISCORD,
            chat_id="routed-channel",
            user_id="user-1",
            chat_type="group",
            profile="fitness",
        ),
    )

    previous_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        asyncio.run(runner._primary_message_handler()(event))
    finally:
        set_multiplex_active(previous_multiplex)

    assert seen == [(profile, True)]
    assert Path(get_hermes_home()) == root


def test_two_primary_routed_turns_reload_profile_transcript(multiplex_homes):
    """A second routed turn sees the first turn in the profile database."""
    from gateway.profile_routing import ProfileRoute
    from gateway.run import GatewayRunner

    root, profile = multiplex_homes
    (profile / "config.yaml").write_text("{}\n", encoding="utf-8")

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        multiplex_profiles=True,
        profile_routes=[
            ProfileRoute(
                name="fitness-channel",
                platform="discord",
                profile="fitness",
                chat_id="routed-channel",
            )
        ],
    )
    observed_histories = []
    session_id = "routed-two-turn-session"

    async def run_turn(event):
        db = persistence_assembly.open_persistence(persistence_assembly.profile_scope())
        try:
            history = transcript_rows(db, session_id)
            observed_histories.append(
                [(message["role"], message["content"]) for message in history]
            )
            if not history:
                seed_session(db, session_id, "discord")
                seed_messages(db, session_id, {"role": "user", "content": event.text},
                              {"role": "assistant", "content": "first response"})
        finally:
            db.close()

    runner._handle_message = run_turn
    handler = runner._primary_message_handler()

    def event(text):
        return MessageEvent(
            text=text,
            source=SessionSource(
                platform=Platform.DISCORD,
                chat_id="routed-channel",
                user_id="user-1",
            ),
        )

    asyncio.run(handler(event("first turn")))
    asyncio.run(handler(event("second turn")))

    assert observed_histories == [
        [],
        [("user", "first turn"), ("assistant", "first response")],
    ]
    assert session_id in _session_ids(profile / "state.db")
    assert session_id not in _session_ids(root / "state.db")


def test_db_handle_follows_the_active_profile_scope(multiplex_homes):
    """The handle is resolved per access, not frozen at construction."""
    root, profile = multiplex_homes
    store = _make_store(root)

    # Constructed outside any scope, exactly as the gateway constructs it.
    assert Path(persistence_assembly.store_location(store.persistence.scope)) == root / "state.db"

    token = set_hermes_home_override(str(profile))
    try:
        assert Path(persistence_assembly.store_location(store.persistence.scope)) == profile / "state.db"
    finally:
        reset_hermes_home_override(token)

    # And the scope is restored once the turn's scope exits.
    assert Path(persistence_assembly.store_location(store.persistence.scope)) == root / "state.db"


def test_write_under_profile_scope_lands_in_profile_store(multiplex_homes):
    """The reported bug: the row must be in the profile's own file.

    This is the assertion the issue makes by hand with ``sqlite3``: the
    session for profile ``fitness`` belongs in ``profiles/fitness/state.db``
    and must NOT be in the root store.
    """
    root, profile = multiplex_homes
    store = _make_store(root)

    token = set_hermes_home_override(str(profile))
    try:
        seed_session(store.persistence, "20260817_233028_542fda58", "feishu")
    finally:
        reset_hermes_home_override(token)

    assert _session_ids(profile / "state.db") == {"20260817_233028_542fda58"}
    assert _session_ids(root / "state.db") == set()


def test_handles_are_cached_per_path(multiplex_homes):
    """One handle per profile: no reopen per message, no sharing across profiles."""
    root, profile = multiplex_homes
    store = _make_store(root)

    root_first = store.persistence
    root_second = store.persistence
    assert root_first is root_second

    token = set_hermes_home_override(str(profile))
    try:
        profile_first = store.persistence
        profile_second = store.persistence
    finally:
        reset_hermes_home_override(token)

    assert profile_first is profile_second
    assert profile_first is not root_first


def test_close_all_db_handles_sweeps_every_profile_handle(multiplex_homes):
    """Teardown must release every cached per-profile handle, not just the
    one the tearing-down task's own scope resolves.

    Follow-up hardening for the per-path cache: ``gateway/run.py``'s
    teardown path closes ``store._db`` (root scope only); the sweep closes
    the rest so secondary profiles' WAL locks are released before a
    ``--replace`` restart reopens their stores.
    """
    root, profile = multiplex_homes
    store = _make_store(root)

    root_db = store.persistence
    token = set_hermes_home_override(str(profile))
    try:
        profile_db = store.persistence
    finally:
        reset_hermes_home_override(token)
    assert root_db is not profile_db

    store.close_all_db_handles()

    # Both handles are closed (their store reference released) and the cache is empty,
    # so the next access opens a fresh handle rather than a dead one.
    with persistence_assembly.live_stores() as stores:
        live = {persistence_assembly.store_location(handle.scope) for handle in stores}
    assert persistence_assembly.store_location(root_db.scope) not in live
    assert persistence_assembly.store_location(profile_db.scope) not in live
    assert store._db_handles == {}
    fresh = store.persistence
    assert fresh is not root_db
    with persistence_assembly.live_stores() as stores:
        live = {persistence_assembly.store_location(handle.scope) for handle in stores}
    assert persistence_assembly.store_location(fresh.scope) in live
    fresh.close()


def test_runner_session_db_follows_the_active_profile_scope(multiplex_homes):
    """GatewayRunner._session_db is the same frozen-handle class of bug.

    /resume, /title, /history and session search run inside
    ``_profile_runtime_scope`` on a multiplexed gateway and must read the
    serving profile's state.db.  Exercise the property on a bare runner shell
    (full construction wires adapters and is irrelevant to the seam under
    test).
    """
    import threading

    from gateway.run import GatewayRunner, _SESSION_DB_UNPINNED

    root, profile = multiplex_homes
    runner = object.__new__(GatewayRunner)
    runner._session_db_pinned = _SESSION_DB_UNPINNED
    runner._session_db_handles = {}
    runner._session_db_handles_lock = threading.Lock()

    root_db = runner._session_db
    assert Path(persistence_assembly.store_location(root_db.scope)) == root / "state.db"

    token = set_hermes_home_override(str(profile))
    try:
        profile_db = runner._session_db
        assert Path(persistence_assembly.store_location(profile_db.scope)) == profile / "state.db"
        # Cached per path: same wrapper identity on re-access.
        assert runner._session_db is profile_db
    finally:
        reset_hermes_home_override(token)

    assert runner._session_db is root_db

    # Pinning (how suites install fakes / disable the DB) wins across scopes.
    runner._session_db = None
    token = set_hermes_home_override(str(profile))
    try:
        assert runner._session_db is None
    finally:
        reset_hermes_home_override(token)
    runner._session_db_pinned = _SESSION_DB_UNPINNED

    runner.close_all_session_db_handles()
    assert runner._session_db_handles == {}
    with persistence_assembly.live_stores() as stores:
        live = {persistence_assembly.store_location(handle.scope) for handle in stores}
    assert persistence_assembly.store_location(root_db.scope) not in live
    assert persistence_assembly.store_location(profile_db.scope) not in live


# ---------------------------------------------------------------------------
# #66887 — the store must follow the key, not whatever scope happens to be on
# ---------------------------------------------------------------------------


def _session_end_reason(db_path: Path, session_id: str):
    """Read the durable explicit boundary from the owning profile database."""
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT end_reason FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return None if row is None else row[0]
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def _multiplex_store(root: Path) -> SessionStore:
    """A store whose keys carry the profile namespace (``agent:<profile>:...``)."""
    with patch("gateway.session.SessionStore._ensure_loaded"):
        store = SessionStore(
            sessions_dir=root / "sessions",
            config=GatewayConfig(multiplex_profiles=True),
        )
    store._loaded = True
    return store


def _profile_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM, chat_id="555", user_id="u1", profile="fitness"
    )


def test_unscoped_explicit_reset_reaches_the_key_owner_store(multiplex_homes):
    """Explicit lifecycle work follows the routing key, not the ambient scope."""
    root, profile = multiplex_homes
    store = _multiplex_store(root)

    token = set_hermes_home_override(str(profile))
    try:
        entry = store.get_or_create_session(_profile_source())
    finally:
        reset_hermes_home_override(token)

    # No ambient profile scope: the key must still own both sides of the reset.
    replacement = store.reset_session(entry.session_key)

    assert replacement.session_id != entry.session_id
    assert _session_end_reason(profile / "state.db", entry.session_id) == "session_reset"
    assert _session_ids(profile / "state.db") == {entry.session_id, replacement.session_id}
    assert _session_ids(root / "state.db") == set()


def test_unscoped_staleness_check_reads_the_key_owner_store(multiplex_homes):
    """The routing guard must consult the row it actually routes to.

    ``_is_session_ended_in_db`` decides whether the #54878 self-heal fires.
    Reading the ambient store lets another store's copy answer the question,
    which is how a live session gets reported as ended and dropped.
    """
    root, profile = multiplex_homes
    store = _multiplex_store(root)

    token = set_hermes_home_override(str(profile))
    try:
        entry = store.get_or_create_session(_profile_source())
    finally:
        reset_hermes_home_override(token)

    # Alive in the profile store, and the root store has never heard of it.
    assert store._is_session_ended_in_db(entry.session_id) is False

    token = set_hermes_home_override(str(profile))
    try:
        store.persistence.sessions.end(entry.session_id, "agent_close")
    finally:
        reset_hermes_home_override(token)

    assert store._is_session_ended_in_db(entry.session_id) is True


def test_cached_agent_dead_check_reads_the_routed_profile_store(multiplex_homes):
    """The agent cache's dead-session guard reads the store of the profile that owns the key (#118862).

    Once routing has moved a key to another session, the cached agent's session id is in neither
    the routing index nor the owner hints, so resolving its store from the id falls back to the
    launch home. A routed profile's row never lives there: the guard answered from the wrong store
    (a live row read as gone, an ended row read as live) while the default profile, whose store the
    launch store happens to be, was judged correctly. A -> B -> A: default, routed, default again.
    """
    import threading
    from types import SimpleNamespace

    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from gateway.run_turn_runner import TurnRunner

    root, profile = multiplex_homes
    store = _multiplex_store(root)
    default_source = SessionSource(platform=Platform.TELEGRAM, chat_id="555", user_id="u1")

    def guard(entry, current_sid):
        cache = {entry.session_key: (object(), "sig", 0, entry.session_id)}
        turn = TurnRunner(
            SimpleNamespace(session_store=store),
            SimpleNamespace(session_key=entry.session_key, session_id=current_sid),
        )
        return turn._cached_sid_is_dead(threading.Lock(), cache)

    previous_multiplex = is_multiplex_active()
    set_multiplex_active(True)
    try:
        # A: the default profile's cached agent is bound to a live row in the launch store.
        a_entry = store.get_or_create_session(default_source)
        assert guard(a_entry, "some-other-live-session") == (a_entry.session_id, False)

        # B: the routed profile's row lives only in profiles/fitness/state.db. Routing has moved
        # the key on while this process's cached agent still holds the old id: that id is in no
        # index, so only the key names its store (the launch store has never heard of it).
        token = set_hermes_home_override(str(profile))
        try:
            b_entry = store.get_or_create_session(_profile_source())
            with store._lock:
                store._entries.pop(b_entry.session_key)
            # Live in B's store -> reuse, exactly as the default profile is judged above.
            assert guard(b_entry, "some-other-live-session") == (b_entry.session_id, False)
            store.persistence.sessions.end(b_entry.session_id, "session_reset")  # ended outside the gateway
            assert guard(b_entry, "some-other-live-session") == (b_entry.session_id, True)
        finally:
            reset_hermes_home_override(token)

        # A again: B's scope and B's ended row change nothing for the default profile.
        assert guard(a_entry, "some-other-live-session") == (a_entry.session_id, False)
        assert _session_ids(root / "state.db") == {a_entry.session_id}
    finally:
        set_multiplex_active(previous_multiplex)


def test_default_namespace_keeps_ambient_resolution(multiplex_homes):
    """Guardrail: the legacy ``agent:main`` namespace must not change stores.

    Single-profile installs are the overwhelming majority.  A key without a
    named profile has to resolve exactly where it did before ``_db_for_key``
    existed, or this fix would silently relocate their history.
    """
    root, _profile = multiplex_homes
    store = _make_store(root)  # multiplex off -> agent:main keys

    assert store._profile_home_for_key("agent:main:telegram:dm:1") is None
    assert store._persistence_for_key("agent:main:telegram:dm:1") is store.persistence
    assert store._persistence_for_key(None) is store.persistence


def test_profile_home_is_not_memoized_before_the_profile_exists(multiplex_homes):
    """A profile provisioned after startup must not stay pinned to the root store.

    The enrollment bridge creates ``profiles/<name>/`` at runtime, so a key can
    be seen before its directory exists.  Memoizing that miss would pin the
    profile to the ambient store for the life of the process — the exact bug
    this helper exists to prevent.
    """
    root, _profile = multiplex_homes
    store = _multiplex_store(root)
    key = "agent:latecomer:telegram:dm:9"

    assert store._profile_home_for_key(key) is None

    (root / "profiles" / "latecomer").mkdir(parents=True)
    # A bare dir is still not a profile; the bridge publishes identity files (create_profile).
    assert store._profile_home_for_key(key) is None
    (root / "profiles" / "latecomer" / "config.yaml").write_text("{}\n", encoding="utf-8")

    assert store._profile_home_for_key(key) == root / "profiles" / "latecomer"


def test_named_owner_without_a_home_never_falls_back_to_root(multiplex_homes):
    """A named profile that is not provisioned yet must not land in root.

    The enrollment bridge creates ``profiles/<name>/`` at runtime, so a key
    can arrive before its owner exists.  Resolving that to the ambient store
    would put one qualified session identity in two physical stores — root on
    the first lookup, the profile store on the next — which is exactly the
    split this whole change removes.  Fail closed instead.
    """
    root, _profile = multiplex_homes
    store = _multiplex_store(root)
    key = "agent:latecomer:telegram:dm:9"

    assert store._named_profile_for_key(key) == "latecomer"
    assert store._persistence_for_key(key) is None
    assert _session_ids(root / "state.db") == set()

    # Once the bridge provisions it, the same key owns a real store.
    home = root / "profiles" / "latecomer"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker
    db = store._persistence_for_key(key)
    assert db is not None
    seed_session(db, "20260829_120000_abcdef01", "telegram")

    assert _session_ids(home / "state.db") == {"20260829_120000_abcdef01"}
    assert _session_ids(root / "state.db") == set()


def test_profile_resolution_failure_fails_closed(multiplex_homes, monkeypatch):
    """A resolver error must not degrade into an ambient write either.

    ``_profile_home_for_key`` swallows lookup exceptions, so without the
    ownership check the failure would be indistinguishable from "no named
    owner" and silently route the row to root.
    """
    import hermes_cli.profiles as profiles_mod

    root, _profile = multiplex_homes
    store = _multiplex_store(root)
    key = "agent:fitness:telegram:dm:1"

    # It resolves while the lookup works.
    assert store._persistence_for_key(key) is not None
    store._profile_home_cache.clear()

    def _boom(_name):
        raise OSError("profile lookup failed")

    monkeypatch.setattr(profiles_mod, "profile_exists", _boom)

    assert store._persistence_for_key(key) is None
    assert _session_ids(root / "state.db") == set()


def test_compression_child_write_stays_in_the_parents_profile_store(multiplex_homes):
    """The continuation write must not fall back to root before it is routed.

    ``_append_to_transcript_serialized`` writes the compression child BEFORE
    publishing the reroute and the ``_entries`` update — that ordering is
    load-bearing for backlog order — so at that moment nothing in the routing
    index points at the child id.  Resolving the child by id therefore misses
    and lands on the ambient store, which is a live handle and slips past the
    fail-closed guard.  The parent's owner is already proven, so it is carried
    into the child write instead.

    Physical regression: real stores on disk, no active profile scope.
    """
    root, profile = multiplex_homes
    store = _multiplex_store(root)
    key = "agent:fitness:telegram:dm:777"
    parent_id = "20260830_100000_parent01"
    child_id = "20260830_100500_child001"

    token = set_hermes_home_override(str(profile))
    try:
        db = store.persistence
        seed_session(db, parent_id, "telegram")
        seed_session(db, child_id, "telegram", parent_session_id=parent_id)
        db.sessions.end(parent_id, "compression")
    finally:
        reset_hermes_home_override(token)

    entry = SessionEntry(
        session_key=key,
        session_id=parent_id,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    store._entries[key] = entry

    # Background surface: no profile scope installed anywhere.
    store.append_to_transcript(parent_id, {"role": "user", "content": "after-compaction"})

    # 1. the row landed on the child, in the profile store
    token = set_hermes_home_override(str(profile))
    try:
        rows = transcript_rows(store.persistence, child_id)
    finally:
        reset_hermes_home_override(token)
    assert [r["content"] for r in rows] == ["after-compaction"]

    # 2. the pending queue drained
    assert not store._dirty_transcripts.get(parent_id)

    # 3. routing advanced onto the child
    assert store._transcript_reroutes.get(parent_id) == child_id
    assert store._entries[key].session_id == child_id

    # 4. root was never touched
    assert _session_ids(root / "state.db") == set()


def _restarted_store(root: Path) -> SessionStore:
    """A store that really loads its index — a restart, not a primed fixture."""
    return SessionStore(
        sessions_dir=root / "sessions",
        config=GatewayConfig(multiplex_profiles=True),
    )


def test_crash_marker_from_a_secondary_profile_survives_restart(multiplex_homes):
    """Startup recovery must see turn markers written under any profile.

    ``mark_turn_active`` persists through the routing index's single-entry
    fast path (state.db only, no sessions.json mirror), and
    ``recover_interrupted_turns`` reads that index at startup with no profile
    scope installed.  While the index followed the ambient store, a marker
    written during a secondary profile's turn landed in that profile's
    state.db and the unscoped startup pass never saw it, so the interrupted
    turn was never promoted to ``resume_pending`` — the recovery half of
    #66887, and the one this issue's title names.
    """
    root, profile = multiplex_homes
    store = _multiplex_store(root)

    scope = set_hermes_home_override(str(profile))
    try:
        entry = store.get_or_create_session(_profile_source())
        assert store.mark_turn_active(entry.session_key) is not None
    finally:
        reset_hermes_home_override(scope)

    # Restart: fresh store, fresh index, no profile scope anywhere.
    restarted = _restarted_store(root)
    promoted = restarted.recover_interrupted_turns(max_age_seconds=3600)

    assert promoted == 1
    recovered = restarted._entries[entry.session_key]
    assert recovered.resume_pending is True
    assert recovered.resume_reason == "restart_interrupted"
    assert recovered.active_turn_token is None


def test_default_namespace_rows_stay_in_launch_store_under_secondary_scope(multiplex_homes):
    """``agent:main`` rows belong to the launch home even while a secondary profile's scope is
    active. A scoped background tick (async-delegation drain, cron mirror) that touches a
    default-profile chat used to persist it into the secondary's ``state.db`` — the
    ``profile_name='<A>'`` row inside B's store from #102157."""
    root, profile = multiplex_homes
    store = _multiplex_store(root)

    scope = set_hermes_home_override(str(profile))
    try:
        db = store._persistence_for_key("agent:main:telegram:dm:1")
    finally:
        reset_hermes_home_override(scope)

    assert Path(persistence_assembly.store_location(db.scope)) == root / "state.db"


def test_profile_named_main_keeps_its_own_namespace_and_store(multiplex_homes):
    """``main`` is a valid profile name, but ``agent:main`` is the default profile's namespace: a
    profile literally named ``main`` produced byte-identical keys to the default and, once default
    keys were pinned to the launch store, its scoped sessions were written into the ROOT
    ``state.db``. Its namespace must differ from the default's and resolve back to ``profiles/main``."""
    from gateway.session import parse_session_key as _parse_session_key
    from gateway.session import build_session_key

    root, _profile = multiplex_homes
    main_home = root / "profiles" / "main"
    main_home.mkdir(parents=True)
    (main_home / "config.yaml").write_text("{}\n", encoding="utf-8")  # identity marker
    store = _multiplex_store(root)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="555", user_id="u1", profile="main")

    main_key = build_session_key(source, profile="main")
    default_key = build_session_key(source, profile=None)
    assert main_key != default_key
    assert store._profile_from_session_key(main_key) == "main"
    assert store._profile_from_session_key(default_key) == "default"
    assert _parse_session_key(main_key)["profile"] == "main"
    assert "profile" not in _parse_session_key(default_key)

    scope = set_hermes_home_override(str(main_home))
    try:
        main_db, default_db = store._persistence_for_key(main_key), store._persistence_for_key(default_key)
        assert Path(persistence_assembly.store_location(main_db.scope)) == main_home / "state.db"
        assert Path(persistence_assembly.store_location(default_db.scope)) == root / "state.db"
    finally:
        reset_hermes_home_override(scope)


def test_a_conversation_its_chat_moved_past_keeps_its_profile_history(multiplex_homes):
    """#144840 review F2: a secondary profile's conversation its chat moved past is found by id in
    that profile's store, so its turn loads its history and writes its transcript there."""
    from gateway.session_detached import detached_key
    from gateway.session_identity import replace_source
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    root, profile = multiplex_homes
    store = _multiplex_store(root)
    token = set_hermes_home_override(str(profile))
    try:
        entry = store.get_or_create_session(_profile_source())
        a = entry.session_id
        store.append_to_transcript(a, {'role': 'user', 'content': 'first turn in A'})
        store.reset_session(entry.session_key)  # the chat's /new
        detached = replace_source(_profile_source(), detached_route=detached_key(entry.session_key, a))
        resolved = store.get_or_create_session(detached)
        assert [m.get('content') for m in store.load_transcript(resolved.session_id)] == ['first turn in A']
        by_id, by_route = store._persistence_for_session_id(a), store._persistence_for_key(detached.detached_route)
        assert persistence_assembly.store_location(by_id.scope) == persistence_assembly.store_location(by_route.scope)
    finally:
        reset_hermes_home_override(token)


@pytest.fixture(params=[("agent:fitness:local:dm:shared", "agent:main:local:dm:shared"),
                        ("agent:main:local:dm:shared", "agent:fitness:local:dm:shared")],
                ids=["profile-first", "default-first"])
def shared_id_store(request, multiplex_homes):
    """Two profiles route one stored session id (#160525); each store holds its own transcript."""
    store = _multiplex_store(multiplex_homes[0])
    now = datetime.now(UTC)
    for key in request.param:
        store._entries[key] = SessionEntry(key, "shared", now, now, platform=Platform.LOCAL)
        db = store._persistence_for_key(key)
        seed_session(db, "shared", "local")
        seed_messages(db, "shared", {"role": "user", "content": f"asked in {key}"},
                      {"role": "assistant", "content": "done"})
    return store


@pytest.mark.parametrize("key", ["agent:fitness:local:dm:shared", "agent:main:local:dm:shared"])
def test_a_turn_loads_its_own_profiles_history_for_a_shared_session_id(shared_id_store, key):
    """The turn-setup read (``run_store_setup`` on the pool thread) follows the bound turn, not the
    order of the routing index."""
    from gateway.session import AsyncSessionStore
    from gateway.session_context import clear_session_vars, set_session_vars
    from gateway.turn_setup_io import run_store_setup

    async def turn():
        tokens = set_session_vars(session_key=key, session_id="shared")
        try:
            return await run_store_setup(
                MagicMock(), AsyncSessionStore(shared_id_store).load_transcript, "shared")
        finally:
            clear_session_vars(tokens)

    assert [m["content"] for m in asyncio.run(turn())] == [f"asked in {key}", "done"]


@pytest.mark.parametrize("profile, key", [("fitness", "agent:fitness:local:dm:shared"),
                                          (None, "agent:main:local:dm:shared")])
def test_undo_leaves_a_sibling_profiles_transcript_of_the_same_id_alone(
        shared_id_store, multiplex_homes, profile, key):
    """A slash command binds its profile's scope but no turn: ``/undo`` rewinds that profile's rows."""
    token = set_hermes_home_override(str(multiplex_homes[1] if profile else multiplex_homes[0]))
    try:
        rewound = shared_id_store.rewind_session("shared")
    finally:
        reset_hermes_home_override(token)

    assert rewound["target_text"] == f"asked in {key}"
    for other in shared_id_store._entries:
        rows = shared_id_store._persistence_for_key(other).messages.read_conversation("shared")
        assert bool(rows) is (other != key)


def test_a_queued_write_keeps_its_profile_when_a_siblings_turn_drains_the_queue(shared_id_store, monkeypatch):
    """The retry queue is per session id, so with a shared id the next turn may be the other profile's."""
    from gateway.session_context import clear_session_vars, set_session_vars

    first, second = shared_id_store._entries
    resolve = shared_id_store._persistence_for_key

    def append(key, text):
        tokens = set_session_vars(session_key=key, session_id="shared")
        try:
            shared_id_store.append_to_transcript("shared", {"role": "user", "content": text})
        finally:
            clear_session_vars(tokens)

    for failed, draining in ((first, second), (second, first)):
        with monkeypatch.context() as outage:
            outage.setattr(shared_id_store, "_persistence_for_key", lambda _key: None)
            append(failed, f"late in {failed}")
        append(draining, f"next in {draining}")

    for key in (first, second):
        texts = [m.content for m in resolve(key).messages.read_conversation("shared")]
        assert texts[2:] and all(text.endswith(key) for text in texts if text != "done")
        assert {f"late in {key}", f"next in {key}"} <= set(texts)


def test_the_process_environment_is_not_a_bound_turn(shared_id_store, monkeypatch):
    first, second = shared_id_store._entries
    monkeypatch.setenv("HERMES_SESSION_KEY", second)
    assert shared_id_store._owner_key_for_session_id("shared") == first
