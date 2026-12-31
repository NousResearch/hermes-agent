"""The standalone->gateway room transfer moves each imported room's pre-migration
member rows out of the ``Group: <room_id>`` title namespace, so each member's first
gateway turn can label its session instead of failing UNIQUE(title) after the row
committed (#149682)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import hosted_rooms
from gateway.hosted_rooms_gateway_import import (
    handoff_gateway_id,
    import_standalone_rooms,
    sweep_standalone_member_rows,
)
from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
from gateway.session_persistence import authority_persistence
from persistence.conversation.sessions import NewSession, TitleConflict
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope, store_location

MEMBERS = [
    {"member_id": "a", "profile": "default", "handle": "a"},
    {"member_id": "b", "profile": "default", "handle": "b"},
]


def _seed_row(
    home: Path,
    sid: str,
    title: str,
    hidden: int = 1,
    source: str = "bot_room",
    title_source: str | None = None,
) -> None:
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(session_id=SessionId(sid), source=source))
    db_path = home / "state.db"
    with sqlite3.connect(db_path) as conn:
        if title_source is not None:
            conn.execute(
                "UPDATE sessions SET title=?, hidden=?, title_source=? WHERE id=?",
                (title, hidden, title_source, sid),
            )
        else:
            conn.execute("UPDATE sessions SET title=?, hidden=? WHERE id=?", (title, hidden, sid))


def _get_session(home: Path, sid: str):
    with open_persistence(profile_scope(home=home)) as store:
        return store.sessions.get(SessionId(sid))


def _standalone_room(source: Path, room_id: str) -> None:
    with open_persistence(profile_scope(home=source.parent)) as store:
        hosted_rooms.create_room(
            store, placement="shared", room_id=room_id, name=room_id, members=MEMBERS,
            authority_gateway_id=hosted_rooms.local_authority_gateway_id())
        hosted_rooms.append_event(
            store, placement="shared", room_id=room_id, event_id=f"user:{room_id}", kind="message.user",
            actor={"kind": "user", "id": "desktop"}, payload={"text": "hello"},
            authority_gateway_id=hosted_rooms.local_authority_gateway_id(), authority_epoch=1)


def _profile_room(home: Path, room_id: str, *, authority_gateway_id: str | None = None) -> None:
    with open_persistence(profile_scope(home=home)) as store:
        hosted_rooms.create_room(
            store, placement="profile", room_id=room_id, name=room_id,
            members=[{"member_id": "one", "profile": "default", "handle": "one"}],
            authority_gateway_id=authority_gateway_id or hosted_rooms.local_authority_gateway_id())


def _import_store(tmp_path: Path) -> Path:
    """A real gateway session store at ``state.db`` whose sibling ``shared-state.db``
    is the standalone backend's coordination store."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.get(SessionId("__probe__"))
    target = tmp_path / "state.db"
    assert target.is_file()
    return target


def test_import_moves_standalone_member_rows_out_of_the_title_namespace(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    _seed_row(tmp_path, "20261031_000426_6a3fd4", "Group: room-desk")
    _seed_row(tmp_path, "my-notes", "Group: room-desk (standalone)", hidden=0, source="cli")

    assert import_standalone_rooms(target) == 1

    legacy = _get_session(tmp_path, "20261031_000426_6a3fd4")
    user = _get_session(tmp_path, "my-notes")
    assert legacy.title == "Group: room-desk (standalone 2)"
    assert user.title == "Group: room-desk (standalone)" and not user.hidden

    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession(
            session_id=SessionId("gateway-member"),
            source="bot_room",
            session_key="agent:main:local:dm:gateway-member",
        ))
    with sqlite3.connect(target) as conn:
        conn.execute("UPDATE sessions SET title='Group: room-desk', hidden=1 WHERE id='gateway-member'")
    assert _get_session(tmp_path, "gateway-member").title == "Group: room-desk"

    assert import_standalone_rooms(target) == 0
    assert _get_session(tmp_path, "gateway-member").title == "Group: room-desk"
    assert _get_session(tmp_path, "20261031_000426_6a3fd4").title == "Group: room-desk (standalone 2)"


def test_user_titled_squatter_fails_closed_across_retries_until_renamed(hosted_owner):
    """A user-titled chat holding ``Group: room`` keeps its title; Turn 1 and Turn 2 both
    fail closed with ``TitleConflict`` instead of running untitled, and Turn 3 repairs and
    labels the row once the squatter is renamed."""
    authority, loop, principal, _ = hosted_owner
    store = authority_persistence(authority)
    own_home = store_location(store.scope).parent
    _profile_room(own_home, "room")
    store.sessions.create(NewSession(session_id=SessionId("my-chat"), source="cli"))
    store.sessions.set_title(SessionId("my-chat"), "Group: room")

    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)

    with pytest.raises(TitleConflict) as first:
        rpc.create(profile="default", source="bot_room", title="Group: room")
    assert first.value.holder == "my-chat"
    stranded = store.sessions.get(SessionId(rpc.ref.session_id))
    assert stranded is not None and stranded.title is None and not stranded.hidden

    with pytest.raises(TitleConflict) as second:
        rpc.create(profile="default", source="bot_room", title="Group: room")
    assert second.value.holder == "my-chat"
    still_stranded = store.sessions.get(SessionId(rpc.ref.session_id))
    assert still_stranded is not None and still_stranded.title is None and not still_stranded.hidden

    store.sessions.set_title(SessionId("my-chat"), "My renamed notes")
    result = rpc.create(profile="default", source="bot_room", title="Group: room")
    fixed = store.sessions.get(SessionId(rpc.ref.session_id))
    assert result["session_id"] == rpc.ref.session_id
    assert fixed.title == "Group: room" and fixed.hidden


def test_import_leaves_bare_coordination_stores_alone(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    _seed_row(tmp_path, "member-row", "Group: room-desk")

    import_standalone_rooms(target)
    assert _get_session(tmp_path, "member-row").title == "Group: room-desk (standalone)"

    bare = tmp_path / "coord-only.db"
    with sqlite3.connect(bare) as conn:
        conn.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT)")
    assert import_standalone_rooms(bare) == 0


def test_owner_request_enforces_closed_wire_allowlist_and_folds_arbitrary_errors(monkeypatch, tmp_path):
    """Allowlisted wire codes pass through intact while arbitrary exception text,
    sensitive details, malformed values, and lifecycle errors fold to ``runtime_draining``."""
    import gateway.session_hosted_transport as t

    def canned(raw_response):
        payload = json.dumps(raw_response).encode()
        monkeypatch.setattr(
            "hermes_cli.gateway_runtime.discover_gateway_endpoint",
            lambda home, timeout: SimpleNamespace(
                state="ready", endpoint=SimpleNamespace(profile_id=str(Path(home)))))
        monkeypatch.setattr("hermes_cli.gateway_runtime.control_home_for", lambda home, endpoint: home)

        class _Peer:
            def sendall(self, _):
                pass

            def settimeout(self, _):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr("hermes_cli.gateway_runtime_discovery.connect_private", lambda home, timeout: _Peer())
        monkeypatch.setattr("gateway.control_socket._read_response_line", lambda read, deadline: payload)

    home = str(tmp_path)
    for response, expected in (
        ({"ok": False, "error": "RuntimeStoreError: title_conflict"}, "title_conflict"),
        ({"ok": False, "error": "RuntimeStoreError: storage_unavailable"}, "storage_unavailable"),
        ({"ok": False, "error": "RuntimeStoreError: permission_denied"}, "permission_denied"),
        ({"ok": False, "code": "response_too_large", "error": "response_too_large"}, "response_too_large"),
    ):
        canned(response)
        with pytest.raises(AuthorityRefusal) as exc:
            t.owner_request(home, "hosted-producer", {"operation": "create"})
        assert exc.value.reason == expected, response

    for raw_error in (
        "IntegrityError: Title 'Group: room-desk' is already in use by session my-chat",
        "IntegrityError: UNIQUE constraint failed: sessions.title",
        "FileNotFoundError: [Errno 2] No such file or directory: '/tmp/secret/state.db'",
        "RuntimeError: bad key sk-test-12345\nline2",
        "ValueError: prompt='hi: secret'",
        None,
        "",
        "unknown verb",
        "unknown verb: 'hosted-producer'",
        "Unknown verb: 'x'",
        "RuntimeStoreError: ",
        "response serialization failed",
    ):
        canned({"ok": False, "error": raw_error})
        with pytest.raises(AuthorityRefusal) as exc:
            t.owner_request(home, "hosted-producer", {"operation": "create"})
        assert exc.value.reason == "runtime_draining", raw_error


def test_real_control_server_surfaces_title_conflict_and_preserves_workspace_cap(hosted_owner, tmp_path):
    """End-to-end over real GatewayControlServer sockets: create advertises
    ``supports_room_workspace=True`` when clean, and surfaces fixed wire code
    ``title_conflict`` (never raw exception text or ``runtime_draining``) when
    a user-titled row squats ``Group: room``."""
    import asyncio
    from gateway.control_socket import GatewayControlServer
    from gateway.session_hosted_transport import HostedRoomOwnerRPC, install_hosted_transport

    authority, loop, _, _ = hosted_owner
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir(mode=0o700)
    target.mkdir(mode=0o700)
    authority.profile_id = str(target)

    def _server(home):
        descriptor = {
            "runtime_protocol": 1, "state": "ready", "instance_id": "test",
            "authority_epoch": 1, "served_profiles": [{"home": str(home), "profile_id": str(home)}],
            "capabilities": ["session-authority-v1"], "api_origin": "http://127.0.0.1:1",
            "supervisor": "none",
        }
        return GatewayControlServer(home, verb_handlers={"identify": lambda: descriptor})

    def attest(selector, operation, params):
        return {
            "owner": "room-owner",
            "target_home": authority.profile_id,
            "prompt": "input",
            "attachments": [],
            "workspace": str(tmp_path),
        }

    servers = [_server(source), _server(target)]
    install_hosted_transport(servers[0], SimpleNamespace(profile_id=str(source)), loop, attest=attest)
    install_hosted_transport(servers[1], authority, loop, attest=lambda *a: None)
    for server in servers:
        assert asyncio.run_coroutine_threadsafe(server.start(), loop).result()
    try:
        store = authority_persistence(authority)
        store.sessions.create(NewSession(session_id=SessionId("user-squat"), source="cli"))
        store.sessions.set_title(SessionId("user-squat"), "Group: room")
        _profile_room(source, "room")

        rpc = HostedRoomOwnerRPC(
            home=target, source_home=source, room_id="room", member_id="member",
            profile="default", workspace_for_task=lambda _: str(tmp_path))
        for _attempt in range(2):
            with pytest.raises(AuthorityRefusal) as exc:
                rpc.create(profile="default", source="bot_room", title="Group: room")
            assert exc.value.reason == "title_conflict"
            assert rpc._supports_room_workspace is False

        store.sessions.set_title(SessionId("user-squat"), "Renamed chat")
        created = rpc.create(profile="default", source="bot_room", title="Group: room")
        assert created["session_id"] == rpc.ref.session_id
        assert rpc._supports_room_workspace is True
        repaired = store.sessions.get(SessionId(rpc.ref.session_id))
        assert repaired.title == "Group: room" and repaired.hidden is True
    finally:
        for server in servers:
            asyncio.run_coroutine_threadsafe(server.stop(), loop).result()


def test_a_user_renamed_bot_room_row_keeps_its_title(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    _seed_row(tmp_path, "renamed-by-user", "Group: room-desk", title_source="user")

    import_standalone_rooms(target)
    assert _get_session(tmp_path, "renamed-by-user").title == "Group: room-desk"


def test_upgrade_repair_sweeps_rooms_imported_before_this_fix(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    _seed_row(tmp_path, "straggler", "Group: room-desk")
    assert import_standalone_rooms(target) == 0
    assert _get_session(tmp_path, "straggler").title == "Group: room-desk (standalone)"


def test_named_profile_stores_are_swept_for_claimed_rooms(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    named_home = tmp_path / "profiles" / "ops"
    named_home.mkdir(parents=True)
    _seed_row(named_home, "named-member", "Group: room-desk")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=named_home)) as named_store:
        authorities = [
            SimpleNamespace(persistence=root_store, profile_id=str(tmp_path), epoch=None),
            SimpleNamespace(persistence=named_store, profile_id=str(named_home), epoch=None),
        ]
        moved = sweep_standalone_member_rows(authorities)
        assert moved >= 1

    assert _get_session(named_home, "named-member").title == "Group: room-desk (standalone)"


def test_sweep_skips_rooms_demoted_to_a_peer(tmp_path):
    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    with sqlite3.connect(target) as conn:
        conn.execute(
            "UPDATE hosted_rooms SET authority_gateway_id=? WHERE room_id='room-desk'",
            (handoff_gateway_id(),))
    _seed_row(tmp_path, "late-row", "Group: room-desk")
    assert import_standalone_rooms(target) == 0
    assert _get_session(tmp_path, "late-row").title == "Group: room-desk"


def test_stranded_unlabeled_room_session_is_repaired_on_retry(hosted_owner, monkeypatch):
    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)
    store = authority_persistence(authority)
    own_home = store_location(store.scope).parent
    _profile_room(own_home, "room")

    def crash_on_label(*a, **kw):
        raise RuntimeError("death between commit and label")

    with monkeypatch.context() as patch:
        patch.setattr(store.hosted_rooms, "label_room_session", crash_on_label)
        with pytest.raises(RuntimeError):
            rpc.create(profile="default", source="bot_room", title="Group: room")
    row = store.sessions.get(SessionId(rpc.ref.session_id))
    assert row is not None and row.title is None

    result = rpc.create(profile="default", source="bot_room", title="Group: room")
    fixed = store.sessions.get(SessionId(rpc.ref.session_id))
    assert result["session_id"] == rpc.ref.session_id
    assert fixed.title == "Group: room" and fixed.hidden


def test_repair_never_touches_a_titled_or_user_renamed_row(hosted_owner):
    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)
    store = authority_persistence(authority)
    own_db = store_location(store.scope)
    _profile_room(own_db.parent, "room")
    rpc.create(profile="default", source="bot_room", title="Group: room")
    with sqlite3.connect(own_db) as conn:
        conn.execute("UPDATE sessions SET title='My notes', hidden=0 WHERE id=?", (rpc.ref.session_id,))
    rpc.create(profile="default", source="bot_room", title="Group: room")
    row = store.sessions.get(SessionId(rpc.ref.session_id))
    assert row.title == "My notes" and not row.hidden


def _commit_bound_untitled_session(rpc, store, monkeypatch) -> None:
    def crash_on_label(*a, **kw):
        raise RuntimeError("death between commit and label")

    with monkeypatch.context() as patch:
        patch.setattr(store.hosted_rooms, "label_room_session", crash_on_label)
        with pytest.raises(RuntimeError, match="death between commit and label"):
            rpc.create(profile="default", source="bot_room", title="Group: room")
    stranded = store.sessions.get(SessionId(rpc.ref.session_id))
    assert stranded is not None and stranded.title is None and not stranded.hidden


def test_repair_fails_closed_when_the_room_is_not_locally_claimed(hosted_owner, monkeypatch):
    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)
    store = authority_persistence(authority)
    own_home = store_location(store.scope).parent
    _profile_room(own_home, "room")
    _commit_bound_untitled_session(rpc, store, monkeypatch)
    with sqlite3.connect(own_home / "state.db") as conn:
        conn.execute(
            "UPDATE hosted_rooms SET authority_gateway_id=? WHERE room_id='room'",
            (handoff_gateway_id(),))

    for call in (
        lambda: rpc.create(profile="default", source="bot_room", title="Group: room"),
        lambda: rpc.resume(profile="default", source="bot_room", session_id=rpc.ref.session_id),
    ):
        with pytest.raises(AuthorityRefusal) as exc:
            call()
        assert exc.value.reason == "permission_denied"
        row = store.sessions.get(SessionId(rpc.ref.session_id))
        assert row is not None and row.title is None and not row.hidden


def test_named_profile_and_cross_authority_repair_use_read_only_claim_source(hosted_owner, tmp_path, monkeypatch):
    """A cross-store repair reads the claiming authority's store via ``open_persistence_reader``
    (never creating or mutating it) using the explicit ``claim_source``."""
    authority, loop, principal, _ = hosted_owner
    claimer = tmp_path / "profiles" / "claim"
    claimer.mkdir(parents=True)
    _profile_room(claimer, "room")
    claimer_db = claimer / "state.db"
    claimer_wal = claimer / "state.db-wal"

    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True, claim_source=claimer)
    store = authority_persistence(authority)
    _commit_bound_untitled_session(rpc, store, monkeypatch)

    before_stat = claimer_db.stat()
    before_wal_size = claimer_wal.stat().st_size if claimer_wal.exists() else 0
    with sqlite3.connect(claimer_db) as conn:
        before_version = conn.execute("PRAGMA data_version").fetchone()[0]

    result = rpc.create(profile="default", source="bot_room", title="Group: room")
    assert result == {"session_id": rpc.ref.session_id, "title": "Group: room"}
    fixed = store.sessions.get(SessionId(rpc.ref.session_id))
    assert fixed is not None and fixed.title == "Group: room" and fixed.hidden

    after_stat = claimer_db.stat()
    after_wal_size = claimer_wal.stat().st_size if claimer_wal.exists() else 0
    with sqlite3.connect(claimer_db) as conn:
        after_version = conn.execute("PRAGMA data_version").fetchone()[0]
    assert (after_stat.st_size, after_stat.st_mtime_ns) == (before_stat.st_size, before_stat.st_mtime_ns)
    assert after_version == before_version
    assert after_wal_size == before_wal_size == 0


def test_repair_fails_closed_on_unreadable_claim_source_transient_error_and_converges_on_concurrent_title(
    hosted_owner, tmp_path, monkeypatch
):
    from persistence.core.errors import TransientStoreError

    authority, loop, principal, _ = hosted_owner
    store = authority_persistence(authority)
    own_home = store_location(store.scope).parent
    _profile_room(own_home, "room")

    # Seed one real bound untitled session.
    base_rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)
    _commit_bound_untitled_session(base_rpc, store, monkeypatch)

    # 1. Missing claim_source DB -> storage_unavailable.
    missing_home = tmp_path / "missing-claimer"
    missing_rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True, claim_source=missing_home)
    with pytest.raises(AuthorityRefusal) as exc:
        missing_rpc.resume(profile="default", source="bot_room", session_id=base_rpc.ref.session_id)
    assert exc.value.reason == "storage_unavailable"
    assert not missing_home.exists()
    row = store.sessions.get(SessionId(base_rpc.ref.session_id))
    assert row is not None and row.title is None and not row.hidden

    # 2. Cross-store claim_source DB where room is not locally claimed -> permission_denied.
    other_claimer = tmp_path / "other-claimer"
    other_claimer.mkdir()
    _profile_room(other_claimer, "room", authority_gateway_id=handoff_gateway_id())
    unclaimed_rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True, claim_source=other_claimer)
    with pytest.raises(AuthorityRefusal) as exc:
        unclaimed_rpc.resume(profile="default", source="bot_room", session_id=base_rpc.ref.session_id)
    assert exc.value.reason == "permission_denied"
    row = store.sessions.get(SessionId(base_rpc.ref.session_id))
    assert row is not None and row.title is None and not row.hidden

    # 3. TransientStoreError during repair -> storage_unavailable.
    def fail_transient(*a, **kw):
        raise TransientStoreError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(store.hosted_rooms, "repair_unlabeled_room_session", fail_transient)
        with pytest.raises(AuthorityRefusal) as exc:
            base_rpc.resume(profile="default", source="bot_room", session_id=base_rpc.ref.session_id)
    assert exc.value.reason == "storage_unavailable"
    row = store.sessions.get(SessionId(base_rpc.ref.session_id))
    assert row is not None and row.title is None and not row.hidden

    # 4. Concurrent writer titles the row before repair runs -> returns False, resume converges.
    def concurrent_title(*a, **kw):
        with sqlite3.connect(own_home / "state.db") as conn:
            conn.execute(
                "UPDATE sessions SET title='Group: room', hidden=1 WHERE id=?",
                (base_rpc.ref.session_id,))
        return False

    with monkeypatch.context() as patch:
        patch.setattr(store.hosted_rooms, "repair_unlabeled_room_session", concurrent_title)
        resumed = base_rpc.resume(profile="default", source="bot_room", session_id=base_rpc.ref.session_id)
    assert resumed == {"session_id": base_rpc.ref.session_id, "title": "Group: room"}
    fixed = store.sessions.get(SessionId(base_rpc.ref.session_id))
    assert fixed is not None and fixed.title == "Group: room" and fixed.hidden


@pytest.mark.platforms("posix")  # symlink_to
def test_repair_fails_closed_on_symlink_loop_claim_source(hosted_owner, tmp_path, monkeypatch):
    authority, loop, principal, _ = hosted_owner
    store = authority_persistence(authority)
    own_home = store_location(store.scope).parent
    _profile_room(own_home, "room")
    base_rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True)
    _commit_bound_untitled_session(base_rpc, store, monkeypatch)

    loop_a, loop_b = tmp_path / "loop_a", tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    loop_rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True, claim_source=loop_a)
    with pytest.raises(AuthorityRefusal) as exc:
        loop_rpc.resume(profile="default", source="bot_room", session_id=base_rpc.ref.session_id)
    assert exc.value.reason == "storage_unavailable"
    row = store.sessions.get(SessionId(base_rpc.ref.session_id))
    assert row is not None and row.title is None and not row.hidden


def test_ensure_hosted_service_sweeps_named_profiles_before_starting_services(tmp_path, monkeypatch):
    import asyncio
    from gateway import session_hosted_service as shs
    from gateway import session_hosted_transport as sht

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    named_home = tmp_path / "profiles" / "ops"
    named_home.mkdir(parents=True)
    _seed_row(named_home, "named-member", "Group: room-desk")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=named_home)) as named_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        named_auth = SimpleNamespace(
            persistence=named_store, profile_id=str(named_home),
            epoch=named_store.runtime.begin_epoch(instance_id="ops"), runner=None)
        served = [root_auth, named_auth]
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
        )
        observed_titles = []
        sweep_calls = []

        import gateway.hosted_rooms_gateway_import as hri
        real_sweep = hri._sweep_standalone_member_rows_checked

        def spy_sweep(*args, **kwargs):
            sweep_calls.append(1)
            return real_sweep(*args, **kwargs)

        def spy_start(self):
            observed_titles.append(_get_session(named_home, "named-member").title)

        monkeypatch.setattr(shs, "active_authority", lambda _r: root_auth)
        monkeypatch.setattr(shs, "serving_authorities", lambda _r: served)
        monkeypatch.setattr(sht, "install_hosted_transport", lambda *a, **kw: None)
        monkeypatch.setattr(hri, "_sweep_standalone_member_rows_checked", spy_sweep)
        monkeypatch.setattr(shs.CanonicalHostedRoomService, "start", spy_start)

        asyncio.run(shs.ensure_hosted_service(runner))
        assert observed_titles
        assert all(title == "Group: room-desk (standalone)" for title in observed_titles)
        assert len(sweep_calls) == 1

        asyncio.run(shs.ensure_hosted_service(runner))
        assert len(sweep_calls) == 1


def test_failed_sweep_is_not_marked_complete_and_retries_before_start(tmp_path, monkeypatch):
    import asyncio
    import gateway.hosted_rooms_gateway_import as hri
    from gateway import session_hosted_service as shs
    from gateway import session_hosted_transport as sht

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    named_home = tmp_path / "profiles" / "ops"
    named_home.mkdir(parents=True)
    _seed_row(named_home, "named-member", "Group: room-desk")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=named_home)) as named_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        named_auth = SimpleNamespace(
            persistence=named_store, profile_id=str(named_home),
            epoch=named_store.runtime.begin_epoch(instance_id="ops"), runner=None)
        served = [root_auth, named_auth]
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
        )
        start_calls = []

        monkeypatch.setattr(shs, "active_authority", lambda _r: root_auth)
        monkeypatch.setattr(shs, "serving_authorities", lambda _r: served)
        monkeypatch.setattr(sht, "install_hosted_transport", lambda *a, **kw: None)
        monkeypatch.setattr(shs.CanonicalHostedRoomService, "start", lambda self: start_calls.append(self))

        # 1. Transient claim-source read failure: neither service marked swept; start gated.
        real_claims = root_store.hosted_rooms.locally_claimed_room_ids
        with monkeypatch.context() as patch:
            patch.setattr(
                root_store.hosted_rooms, "locally_claimed_room_ids",
                lambda **_kw: (_ for _ in ()).throw(OSError("disk busy")))
            asyncio.run(shs.ensure_hosted_service(runner))
        assert root_auth.hosted_room_service._standalone_swept is False
        assert named_auth.hosted_room_service._standalone_swept is False
        assert start_calls == []
        assert _get_session(named_home, "named-member").title == "Group: room-desk"

        # 2. Transient target write failure: named service stays unswept; start still gated.
        with monkeypatch.context() as patch:
            patch.setattr(
                named_store.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            asyncio.run(shs.ensure_hosted_service(runner))
        assert named_auth.hosted_room_service._standalone_swept is False
        assert start_calls == []

        # 3. Next pass recovers, sweeps the named row, marks swept, and starts services.
        asyncio.run(shs.ensure_hosted_service(runner))
        assert _get_session(named_home, "named-member").title == "Group: room-desk (standalone)"
        assert root_auth.hosted_room_service._standalone_swept is True
        assert named_auth.hosted_room_service._standalone_swept is True
        assert len(start_calls) == 2

        # 4. Subsequent ensure skips both claim reads and sweep calls.
        fast_reads, fast_sweeps = [], []
        monkeypatch.setattr(
            root_store.hosted_rooms, "locally_claimed_room_ids",
            lambda **kw: (fast_reads.append(1), real_claims(**kw))[1])
        monkeypatch.setattr(
            hri, "_sweep_standalone_member_rows_checked",
            lambda *a, **kw: (fast_sweeps.append(1), (0, set()))[1])
        asyncio.run(shs.ensure_hosted_service(runner))
        assert fast_reads == []
        assert fast_sweeps == []


def test_installed_unswept_service_is_gated_from_start_and_swept_on_ready_ensure(tmp_path, monkeypatch):
    import asyncio
    from gateway import session_hosted_service as shs

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    named_home = tmp_path / "profiles" / "ops"
    named_home.mkdir(parents=True)
    _seed_row(named_home, "named-member", "Group: room-desk")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=named_home)) as named_store:
        start_calls = []
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None,
            hosted_room_service=SimpleNamespace(
                _transport_installed=True, _standalone_swept=True,
                start=lambda: start_calls.append("root")))
        named_auth = SimpleNamespace(
            persistence=named_store, profile_id=str(named_home),
            epoch=named_store.runtime.begin_epoch(instance_id="ops"), runner=None,
            hosted_room_service=SimpleNamespace(
                _transport_installed=True, _standalone_swept=False,
                start=lambda: start_calls.append("named")))
        served = [root_auth, named_auth]
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
        )
        monkeypatch.setattr(shs, "serving_authorities", lambda _r: served)

        shs.start_ready_hosted_services(runner)
        assert start_calls == []

        asyncio.run(shs._ensure_hosted_service(runner, named_auth))
        assert _get_session(named_home, "named-member").title == "Group: room-desk (standalone)"
        assert named_auth.hosted_room_service._standalone_swept is True

        shs.start_ready_hosted_services(runner)
        assert start_calls == ["root", "named"]


def test_import_after_ready_sweeps_named_profiles_before_wakeup_in_single_thread(tmp_path, monkeypatch):
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from persistence.sqlite.gateway.hosted_rooms import SQLiteHostedRoomRepository

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-pre")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1
    _standalone_room(source, "room-late")

    named_homes = [tmp_path / "profiles" / name for name in ("alpha", "beta", "gamma")]
    for home in named_homes:
        home.mkdir(parents=True)
    _seed_row(named_homes[0], "named-late", "Group: room-late")

    woke = threading.Event()
    observed = {}
    ready_threads = []
    real_thread = threading.Thread
    real_import = SQLiteHostedRoomRepository.import_fenced_rooms

    def spy_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") == "hosted-rooms-ready-import":
            ready_threads.append(thread)
        return thread

    def on_wakeup():
        observed["title"] = _get_session(named_homes[0], "named-late").title
        woke.set()

    monkeypatch.setattr(threading, "Thread", spy_thread)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=named_homes[0])) as store_a, \
            open_persistence(profile_scope(home=named_homes[1])) as store_b, \
            open_persistence(profile_scope(home=named_homes[2])) as store_c:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        root_svc.wakeup = on_wakeup
        root_auth.hosted_room_service = root_svc
        authorities = [
            root_auth,
            SimpleNamespace(
                persistence=store_a, profile_id=str(named_homes[0]), epoch=None,
                hosted_room_service=SimpleNamespace(wakeup=lambda: None)),
            SimpleNamespace(
                persistence=store_b, profile_id=str(named_homes[1]), epoch=None,
                hosted_room_service=SimpleNamespace(wakeup=lambda: None)),
            SimpleNamespace(
                persistence=store_c, profile_id=str(named_homes[2]), epoch=None,
                hosted_room_service=SimpleNamespace(wakeup=lambda: None)),
        ]

        # 1. Transient failure inside import_fenced_rooms: no speculative rename, retry flag reset.
        with monkeypatch.context() as patch:
            patch.setattr(
                SQLiteHostedRoomRepository, "import_fenced_rooms",
                lambda self, *a, **kw: (_ for _ in ()).throw(OSError("disk busy")))
            hri.import_after_ready(authorities)
            assert len(ready_threads) == 1
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert _get_session(named_homes[0], "named-late").title == "Group: room-late"
        assert [b.room_id for b in root_svc.bindings()] == ["room-pre"]
        assert not woke.is_set()
        assert root_svc._ready_import_started is False

        # 2. Import commits, named-profile sweep fails: room-late stays hidden from bindings() until retry.
        monkeypatch.setattr(SQLiteHostedRoomRepository, "import_fenced_rooms", real_import)
        with monkeypatch.context() as patch:
            patch.setattr(
                store_a.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            hri.import_after_ready(authorities)
            assert len(ready_threads) == 2
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        committed = sorted(r["room_id"] for r in hosted_rooms.list_rooms(root_store, placement="profile"))
        assert committed == ["room-late", "room-pre"]
        assert [b.room_id for b in root_svc.bindings()] == ["room-pre"]
        assert not woke.is_set()
        assert root_svc._ready_import_started is False

        # 3. Retry sweeps named-profile row, releases hold, and wakes once.
        hri.import_after_ready(authorities)
        assert len(ready_threads) == 3
        assert woke.wait(10)
        ready_threads[-1].join(timeout=10)

        assert _get_session(named_homes[0], "named-late").title == "Group: room-late (standalone)"
        assert observed["title"] == "Group: room-late (standalone)"
        assert sorted(b.room_id for b in root_svc.bindings()) == ["room-late", "room-pre"]
        assert root_svc._held_imported_rooms_snapshot() == frozenset()


def test_hot_serve_and_late_import_serialize_without_missing_named_profile_row(tmp_path, monkeypatch):
    import asyncio
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway import session_hosted_service as shs
    from gateway import session_hosted_transport as sht
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from persistence.sqlite.gateway.hosted_rooms import SQLiteHostedRoomRepository

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-late")
    _import_store(tmp_path)

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-late", "Group: room-late")
    _seed_row(ops_home, "ops-late-2", "Group: room-late-2")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        served = []
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
            session_authorities=SimpleNamespace(serving=lambda: list(served)),
        )
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=runner)
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home),
            epoch=ops_store.runtime.begin_epoch(instance_id="ops"), runner=runner)
        served.append(root_auth)

        root_svc = CanonicalHostedRoomService(root_auth, None)
        woke = threading.Event()
        root_svc.wakeup = woke.set
        root_auth.hosted_room_service = root_svc

        monkeypatch.setattr(sht, "install_hosted_transport", lambda *a, **kw: None)

        # Subcase A: hot-serve arrives concurrently while import_after_ready is inside import_fenced_rooms.
        in_import = threading.Event()
        allow_import = threading.Event()
        hot_starting = threading.Event()
        ready_threads = []
        observed = {}

        real_thread = threading.Thread
        real_import = SQLiteHostedRoomRepository.import_fenced_rooms
        real_sweep_hot = shs._sweep_hot_served
        real_release = root_svc._release_imported_rooms

        def spy_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            if kwargs.get("name") == "hosted-rooms-ready-import":
                ready_threads.append(thread)
            return thread

        def paused_import(self, *args, **kwargs):
            in_import.set()
            assert allow_import.wait(timeout=10)
            return real_import(self, *args, **kwargs)

        def spy_sweep_hot(*args, **kwargs):
            hot_starting.set()
            return real_sweep_hot(*args, **kwargs)

        def spy_release(room_ids):
            if "room-late" in room_ids:
                observed["at_release"] = _get_session(ops_home, "ops-late").title
            real_release(room_ids)

        monkeypatch.setattr(threading, "Thread", spy_thread)
        monkeypatch.setattr(SQLiteHostedRoomRepository, "import_fenced_rooms", paused_import)
        monkeypatch.setattr(shs, "_sweep_hot_served", spy_sweep_hot)
        monkeypatch.setattr(root_svc, "_release_imported_rooms", spy_release)

        hri.import_after_ready([root_auth])
        assert in_import.wait(timeout=10)

        served.append(ops_auth)
        hot_thread = threading.Thread(target=lambda: asyncio.run(shs._ensure_hosted_service(runner, ops_auth)))
        hot_thread.start()
        assert hot_starting.wait(timeout=10)
        assert [b.room_id for b in root_svc.bindings()] == []

        allow_import.set()
        hot_thread.join(timeout=10)
        ready_threads[-1].join(timeout=10)
        assert not hot_thread.is_alive() and not ready_threads[-1].is_alive()
        assert woke.wait(timeout=10)

        assert observed["at_release"] == "Group: room-late (standalone)"
        assert _get_session(ops_home, "ops-late").title == "Group: room-late (standalone)"
        assert ops_auth.hosted_room_service._standalone_swept is True
        assert [b.room_id for b in root_svc.bindings()] == ["room-late"]
        assert root_svc._held_imported_rooms_snapshot() == frozenset()

        # Subcase B: hot-serve already finished before late import runs; import_after_ready still sweeps ops.
        monkeypatch.setattr(SQLiteHostedRoomRepository, "import_fenced_rooms", real_import)
        _standalone_room(source, "room-late-2")
        assert ops_auth.hosted_room_service._standalone_swept is True
        assert _get_session(ops_home, "ops-late-2").title == "Group: room-late-2"
        root_svc._ready_import_started = False
        woke.clear()
        hri.import_after_ready([root_auth])
        ready_threads[-1].join(timeout=10)
        assert woke.wait(timeout=10)
        assert _get_session(ops_home, "ops-late-2").title == "Group: room-late-2 (standalone)"
        assert sorted(b.room_id for b in root_svc.bindings()) == ["room-late", "room-late-2"]
        assert root_svc._held_imported_rooms_snapshot() == frozenset()


def test_late_import_does_not_retitle_remote_owned_or_retired_rooms(tmp_path, monkeypatch):
    import threading
    import time
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService

    source = tmp_path / "shared-state.db"
    for room_id in ("room-remote", "room-retired", "room-legit"):
        _standalone_room(source, room_id)
    _import_store(tmp_path)
    _profile_room(tmp_path, "room-remote", authority_gateway_id="install:remote-gw")
    _profile_room(tmp_path, "room-retired")
    with open_persistence(profile_scope(home=tmp_path)) as root_store:
        hosted_rooms.disband_room(
            root_store, placement="profile", room_id="room-retired",
            expected_gateway_id=hosted_rooms.local_authority_gateway_id(), expected_epoch=1)
        later = time.time() + hosted_rooms.DISBANDED_ROOM_RETENTION_SECONDS + 10
        assert hosted_rooms.prune_disbanded_rooms(root_store, placement="profile", now=later) == 1

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-remote", "Group: room-remote")
    _seed_row(ops_home, "ops-retired", "Group: room-retired")
    _seed_row(ops_home, "ops-legit", "Group: room-legit")

    ready_threads = []
    real_thread = threading.Thread

    def spy_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") == "hosted-rooms-ready-import":
            ready_threads.append(thread)
        return thread

    monkeypatch.setattr(threading, "Thread", spy_thread)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        woke = threading.Event()
        root_svc.wakeup = woke.set
        root_auth.hosted_room_service = root_svc
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home), epoch=None,
            hosted_room_service=SimpleNamespace(wakeup=lambda: None))

        hri.import_after_ready([root_auth, ops_auth])
        assert len(ready_threads) == 1
        ready_threads[-1].join(timeout=10)
        assert woke.wait(timeout=10)

        assert _get_session(ops_home, "ops-legit").title == "Group: room-legit (standalone)"
        assert _get_session(ops_home, "ops-remote").title == "Group: room-remote"
        assert _get_session(ops_home, "ops-retired").title == "Group: room-retired"
        assert root_svc._held_imported_rooms_snapshot() == frozenset()


def test_held_room_retry_succeeds_even_when_standalone_source_is_removed(tmp_path, monkeypatch):
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-late")
    _import_store(tmp_path)

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-late", "Group: room-late")

    ready_threads = []
    real_thread = threading.Thread

    def spy_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") == "hosted-rooms-ready-import":
            ready_threads.append(thread)
        return thread

    monkeypatch.setattr(threading, "Thread", spy_thread)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        woke = threading.Event()
        root_svc.wakeup = woke.set
        root_auth.hosted_room_service = root_svc
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home), epoch=None,
            hosted_room_service=SimpleNamespace(wakeup=lambda: None))
        authorities = [root_auth, ops_auth]

        # 1. Sweep failure leaves room-late held out of bindings().
        with monkeypatch.context() as patch:
            patch.setattr(
                ops_store.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            hri.import_after_ready(authorities)
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert root_svc._held_imported_rooms_snapshot() == frozenset({"room-late"})
        assert root_svc.bindings() == ()
        assert root_svc._ready_import_started is False

        # Remove shared-state.db (plus WAL/SHM sidecars if present).
        for suffix in ("", "-wal", "-shm"):
            sidecar = source.with_name(source.name + suffix)
            if sidecar.exists():
                sidecar.unlink()
        assert not source.exists()

        # 2a. Unreadable live claims while source is absent keep room-late held.
        with monkeypatch.context() as patch:
            patch.setattr(
                root_store.hosted_rooms, "locally_claimed_room_ids",
                lambda **_kw: (_ for _ in ()).throw(OSError("busy")))
            hri.import_after_ready(authorities)
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert root_svc._held_imported_rooms_snapshot() == frozenset({"room-late"})
        assert root_svc.bindings() == ()
        assert _get_session(ops_home, "ops-late").title == "Group: room-late"
        assert root_svc._ready_import_started is False

        # 2b. Clean retry with source still missing checks target store, sweeps ops, releases hold, and wakes.
        hri.import_after_ready(authorities)
        ready_threads[-1].join(timeout=10)
        assert woke.wait(timeout=10)
        assert _get_session(ops_home, "ops-late").title == "Group: room-late (standalone)"
        assert root_svc._held_imported_rooms_snapshot() == frozenset()
        assert [b.room_id for b in root_svc.bindings()] == ["room-late"]


@pytest.mark.platforms("posix")  # renames an open state.db
def test_missing_target_state_db_keeps_held_room_out_of_bindings(tmp_path, monkeypatch):
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-late")
    _import_store(tmp_path)

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-late", "Group: room-late")

    ready_threads = []
    real_thread = threading.Thread

    def spy_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") == "hosted-rooms-ready-import":
            ready_threads.append(thread)
        return thread

    monkeypatch.setattr(threading, "Thread", spy_thread)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        woke = threading.Event()
        root_svc.wakeup = woke.set
        root_auth.hosted_room_service = root_svc
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home), epoch=None,
            hosted_room_service=SimpleNamespace(wakeup=lambda: None))
        authorities = [root_auth, ops_auth]

        # 1. Sweep failure leaves room-late held out of bindings().
        with monkeypatch.context() as patch:
            patch.setattr(
                ops_store.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            hri.import_after_ready(authorities)
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert root_svc._held_imported_rooms_snapshot() == frozenset({"room-late"})

        # Remove shared-state.db (plus WAL/SHM sidecars if present).
        for suffix in ("", "-wal", "-shm"):
            sidecar = source.with_name(source.name + suffix)
            if sidecar.exists():
                sidecar.unlink()
        assert not source.exists()

        # 2. Missing target state.db while source is absent also keeps room-late held.
        root_db = tmp_path / "state.db"
        moved_db: list[tuple[Path, Path]] = []
        try:
            for suffix in ("", "-wal", "-shm"):
                db_file = root_db.with_name(root_db.name + suffix)
                if db_file.exists():
                    backup = db_file.with_name(db_file.name + ".bak")
                    db_file.rename(backup)
                    moved_db.append((db_file, backup))
            assert not root_db.exists()
            hri.import_after_ready(authorities)
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
            assert root_svc._held_imported_rooms_snapshot() == frozenset({"room-late"})
            assert root_svc.bindings() == ()
            assert _get_session(ops_home, "ops-late").title == "Group: room-late"
            assert root_svc._ready_import_started is False
        finally:
            for db_file, backup in moved_db:
                backup.rename(db_file)

        # 3. Restored target store: the retry sweeps ops, releases the hold, and wakes.
        hri.import_after_ready(authorities)
        ready_threads[-1].join(timeout=10)
        assert woke.wait(timeout=10)
        assert _get_session(ops_home, "ops-late").title == "Group: room-late (standalone)"
        assert root_svc._held_imported_rooms_snapshot() == frozenset()
        assert [b.room_id for b in root_svc.bindings()] == ["room-late"]


def test_late_import_sweep_skips_room_disbanded_before_target_write(tmp_path, monkeypatch):
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from persistence.sqlite.gateway.hosted_rooms import SQLiteHostedRoomRepository
    from tui_gateway.hosted_room_service import disband_fence

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-late")
    _import_store(tmp_path)

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-late", "Group: room-late")
    _seed_row(ops_home, "ops-disbanding", "Group: room-disbanding")

    ready_threads = []
    real_thread = threading.Thread
    real_import = SQLiteHostedRoomRepository.import_fenced_rooms

    def spy_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        if kwargs.get("name") == "hosted-rooms-ready-import":
            ready_threads.append(thread)
        return thread

    monkeypatch.setattr(threading, "Thread", spy_thread)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        root_svc.wakeup = lambda: None
        root_auth.hosted_room_service = root_svc
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home), epoch=None,
            hosted_room_service=SimpleNamespace(wakeup=lambda: None))

        # Subcase A: disbanded immediately after import_fenced_rooms commits, before target write.
        def import_then_disband(self, *args, **kwargs):
            copied = real_import(self, *args, **kwargs)
            state = hosted_rooms.room_state(root_store, placement="profile", room_id="room-late")
            hosted_rooms.disband_room(
                root_store, placement="profile", room_id="room-late",
                expected_gateway_id=state["authority_gateway_id"],
                expected_epoch=state["authority_epoch"])
            return copied

        with monkeypatch.context() as patch:
            patch.setattr(SQLiteHostedRoomRepository, "import_fenced_rooms", import_then_disband)
            hri.import_after_ready([root_auth, ops_auth])
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert _get_session(ops_home, "ops-late").title == "Group: room-late"
        assert root_svc._held_imported_rooms_snapshot() == frozenset()
        assert root_svc.bindings() == ()

        # Subcase B: room inside active disband_fence is deferred; aborted disband sweeps on retry.
        root_svc.insert_room(
            room_id="room-disbanding", name="room-disbanding",
            members=[{"member_id": "one", "profile": "default", "handle": "one"}],
            owner="alice")
        root_svc._hold_imported_rooms({"room-disbanding"})
        root_svc._ready_import_started = False
        with disband_fence(root_svc, "room-disbanding"):
            hri.import_after_ready([root_auth, ops_auth])
            ready_threads[-1].join(timeout=10)
            assert not ready_threads[-1].is_alive()
        assert _get_session(ops_home, "ops-disbanding").title == "Group: room-disbanding"
        assert root_svc._held_imported_rooms_snapshot() == frozenset({"room-disbanding"})
        assert root_svc.bindings() == ()
        assert root_svc._ready_import_started is False

        hri.import_after_ready([root_auth, ops_auth])
        ready_threads[-1].join(timeout=10)
        assert not ready_threads[-1].is_alive()
        assert _get_session(ops_home, "ops-disbanding").title == "Group: room-disbanding (standalone)"
        assert root_svc._held_imported_rooms_snapshot() == frozenset()
        assert [b.room_id for b in root_svc.bindings()] == ["room-disbanding"]


def test_hot_serve_sweep_serializes_with_disband_via_peer_route_lock(tmp_path, monkeypatch):
    import threading
    import gateway.hosted_rooms_gateway_import as hri
    from gateway.session_hosted_service import CanonicalHostedRoomService
    from tui_gateway.hosted_room_service import disband_fence

    _profile_room(tmp_path, "room-desk")

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-member", "Group: room-desk")

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        root_svc = CanonicalHostedRoomService(root_auth, None)
        root_auth.hosted_room_service = root_svc
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home), epoch=None,
            hosted_room_service=SimpleNamespace(wakeup=lambda: None))

        # 1. Active disband_fence defers sweep and reports target as failed for retry.
        with disband_fence(root_svc, "room-desk"):
            moved, failed = hri._sweep_standalone_member_rows_checked([root_auth], targets=[ops_auth])
        assert moved == 0
        assert failed == {id(ops_auth)}
        assert _get_session(ops_home, "ops-member").title == "Group: room-desk"

        # 2. Disband committing while peer_route_lock is held stops the waiting sweep from renaming.
        locks_gathered = threading.Event()
        real_claim_locks = hri._claim_locks

        def spy_claim_locks(claim_sources):
            locks = real_claim_locks(claim_sources)
            locks_gathered.set()
            return locks

        monkeypatch.setattr(hri, "_claim_locks", spy_claim_locks)
        result: dict[str, object] = {}

        def run_sweep():
            result["out"] = hri._sweep_standalone_member_rows_checked([root_auth], targets=[ops_auth])

        with root_svc.peer_route_lock:
            worker = threading.Thread(target=run_sweep)
            worker.start()
            assert locks_gathered.wait(timeout=10)
            state = hosted_rooms.room_state(root_store, placement="profile", room_id="room-desk")
            hosted_rooms.disband_room(
                root_store, placement="profile", room_id="room-desk",
                expected_gateway_id=state["authority_gateway_id"],
                expected_epoch=state["authority_epoch"])

        worker.join(timeout=10)
        assert not worker.is_alive()
        assert result["out"] == (0, set())
        assert _get_session(ops_home, "ops-member").title == "Group: room-desk"


@pytest.mark.platforms("posix")  # renames an open state.db
def test_boot_and_hot_serve_sweep_retries_after_established_claim_store_outage(tmp_path, monkeypatch):
    import asyncio
    import gateway.hosted_rooms_gateway_import as hri
    from gateway import session_hosted_service as shs
    from gateway import session_hosted_transport as sht
    from gateway.session_hosted_service import CanonicalHostedRoomService

    source = tmp_path / "shared-state.db"
    _standalone_room(source, "room-desk")
    target = _import_store(tmp_path)
    assert import_standalone_rooms(target) == 1

    ops_home = tmp_path / "profiles" / "ops"
    ops_home.mkdir(parents=True)
    _seed_row(ops_home, "ops-member", "Group: room-desk")

    fresh_home = tmp_path / "profiles" / "fresh"
    fresh_home.mkdir(parents=True)

    with open_persistence(profile_scope(home=tmp_path)) as root_store, \
            open_persistence(profile_scope(home=ops_home)) as ops_store, \
            open_persistence(profile_scope(home=fresh_home)) as fresh_store:
        root_auth = SimpleNamespace(
            persistence=root_store, profile_id=str(tmp_path),
            epoch=root_store.runtime.begin_epoch(instance_id="root"), runner=None)
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home),
            epoch=ops_store.runtime.begin_epoch(instance_id="ops"), runner=None)
        fresh_auth = SimpleNamespace(persistence=fresh_store, profile_id=str(fresh_home), epoch=None)
        root_no_epoch_auth = SimpleNamespace(persistence=root_store, profile_id=str(tmp_path), epoch=None)

        root_svc = CanonicalHostedRoomService(root_auth, None)
        ops_svc = CanonicalHostedRoomService(ops_auth, None)
        root_svc._transport_installed = True
        ops_svc._transport_installed = True
        root_svc._standalone_swept = False
        ops_svc._standalone_swept = False
        root_auth.hosted_room_service = root_svc
        ops_auth.hosted_room_service = ops_svc

        served = [root_auth, ops_auth]
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
        )
        start_calls = []

        monkeypatch.setattr(shs, "active_authority", lambda _r: root_auth)
        monkeypatch.setattr(shs, "serving_authorities", lambda _r: served)
        monkeypatch.setattr(sht, "install_hosted_transport", lambda *a, **kw: None)
        monkeypatch.setattr(shs.CanonicalHostedRoomService, "start", lambda self: start_calls.append(self))

        root_db = tmp_path / "state.db"
        moved: list[tuple[Path, Path]] = []
        try:
            for suffix in ("", "-wal", "-shm"):
                db_file = root_db.with_name(root_db.name + suffix)
                if db_file.exists():
                    backup = db_file.with_name(db_file.name + ".bak")
                    db_file.rename(backup)
                    moved.append((db_file, backup))
            assert not root_db.exists()

            # 1. Brand-new uninitialized profile stays empty without creating state.db.
            assert hri._sweep_standalone_member_rows_checked([fresh_auth]) == (0, set())
            assert not (fresh_home / "state.db").exists()

            # 2. Boot/ensure sweep fails closed instead of marking unswept services clean.
            asyncio.run(shs.ensure_hosted_service(runner))
            assert root_svc._standalone_swept is False
            assert ops_svc._standalone_swept is False
            assert start_calls == []
            assert _get_session(ops_home, "ops-member").title == "Group: room-desk"
            assert not root_db.exists()

            # 3. Hot-serve sweep also refuses to mark either service clean during the outage.
            assert shs._sweep_hot_served(runner, ops_auth) is False
            assert shs._sweep_hot_served(runner, root_auth) is False
            assert root_svc._standalone_swept is False
            assert ops_svc._standalone_swept is False
            assert not root_db.exists()

            # 4. Established store with epoch=None still reports failure via its opened holder.
            assert hri._sweep_standalone_member_rows_checked([root_no_epoch_auth, ops_auth]) == (
                0, {id(root_no_epoch_auth), id(ops_auth)})
        finally:
            for db_file, backup in moved:
                backup.rename(db_file)

        # 5. Once restored, retry sweeps ops, marks both services swept, and starts both.
        asyncio.run(shs.ensure_hosted_service(runner))
        assert _get_session(ops_home, "ops-member").title == "Group: room-desk (standalone)"
        assert root_svc._standalone_swept is True
        assert ops_svc._standalone_swept is True
        assert len(start_calls) == 2


@pytest.mark.platforms("posix")  # renames an open state.db
def test_replaced_claim_database_refuses_cross_profile_sweep(tmp_path, monkeypatch):
    import gateway.hosted_rooms_gateway_import as hri

    def replace_with_empty_db(db_path: Path) -> None:
        for suffix in ("", "-wal", "-shm"):
            db_file = db_path.with_name(db_path.name + suffix)
            if db_file.exists():
                db_file.rename(db_file.with_name(db_file.name + ".old"))
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE marker (id INTEGER)")

    # Subcase A: claim database replaced before initial snapshot.
    root_a = tmp_path / "root-a"
    ops_a = tmp_path / "ops-a"
    root_a.mkdir()
    ops_a.mkdir()
    _profile_room(root_a, "desk")
    _seed_row(ops_a, "ops-a", "Group: desk")
    local_id = hosted_rooms.local_authority_gateway_id()

    with open_persistence(profile_scope(home=root_a)) as root_a_store, \
            open_persistence(profile_scope(home=ops_a)) as ops_a_store:
        root_a_auth = SimpleNamespace(
            persistence=root_a_store, profile_id=str(root_a),
            epoch=root_a_store.runtime.begin_epoch(instance_id="root-a"), runner=None)
        ops_a_auth = SimpleNamespace(persistence=ops_a_store, profile_id=str(ops_a), epoch=None)
        assert root_a_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id) == frozenset({"desk"})

        replace_with_empty_db(root_a / "state.db")
        moved, failed = hri._sweep_standalone_member_rows_checked([root_a_auth, ops_a_auth])
        assert moved == 0
        assert failed == {id(root_a_auth), id(ops_a_auth)}
        assert _get_session(ops_a, "ops-a").title == "Group: desk"

    # Subcase B: claim database replaced between initial snapshot and fresh_claims().
    root_b = tmp_path / "root-b"
    ops_b = tmp_path / "ops-b"
    root_b.mkdir()
    ops_b.mkdir()
    _profile_room(root_b, "desk")
    _seed_row(ops_b, "ops-b", "Group: desk")

    with open_persistence(profile_scope(home=root_b)) as root_b_store, \
            open_persistence(profile_scope(home=ops_b)) as ops_b_store:
        root_b_auth = SimpleNamespace(
            persistence=root_b_store, profile_id=str(root_b),
            epoch=root_b_store.runtime.begin_epoch(instance_id="root-b"), runner=None)
        ops_b_auth = SimpleNamespace(persistence=ops_b_store, profile_id=str(ops_b), epoch=None)
        assert root_b_store.hosted_rooms.locally_claimed_room_ids(local_gateway_id=local_id) == frozenset({"desk"})

        real_claim_locks = hri._claim_locks
        swapped = False

        def swap_then_locks(claim_sources):
            nonlocal swapped
            if not swapped:
                swapped = True
                replace_with_empty_db(root_b / "state.db")
            return real_claim_locks(claim_sources)

        monkeypatch.setattr(hri, "_claim_locks", swap_then_locks)
        moved, failed = hri._sweep_standalone_member_rows_checked([root_b_auth], targets=[ops_b_auth])
        assert swapped is True
        assert moved == 0
        assert failed == {id(ops_b_auth)}
        assert _get_session(ops_b, "ops-b").title == "Group: desk"


def test_disappearing_read_only_claim_store_after_exists_check_returns_storage_unavailable(
    hosted_owner, tmp_path, monkeypatch
):
    import persistence_assembly

    authority, loop, principal, _ = hosted_owner
    source_home = tmp_path / "claim-source"
    source_home.mkdir()
    _profile_room(source_home, "room")

    rpc = HostedRoomAuthorityRPC(
        authority, loop, room_id="room", member_id="one", profile="default",
        principal=principal, authorize=lambda *a: True, claim_source=source_home)
    store = authority_persistence(authority)
    _commit_bound_untitled_session(rpc, store, monkeypatch)

    real_open_reader = persistence_assembly.open_persistence_reader

    def unlink_then_open(target, *args, **kwargs):
        if Path(target) == source_home:
            source_db = source_home / "state.db"
            for suffix in ("", "-wal", "-shm"):
                sidecar = source_db.with_name(source_db.name + suffix)
                if sidecar.exists():
                    sidecar.unlink()
        return real_open_reader(target, *args, **kwargs)

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", unlink_then_open)
    with pytest.raises(AuthorityRefusal) as exc:
        rpc.create(profile="default", source="bot_room", title="Group: room")
    assert exc.value.reason == "storage_unavailable"
    assert not (source_home / "state.db").exists()
    row = store.sessions.get(SessionId(rpc.ref.session_id))
    assert row is not None and row.title is None and not row.hidden


def test_hot_serve_claim_source_stays_gated_when_already_swept_target_fails(tmp_path, monkeypatch):
    import asyncio
    import gateway.hosted_rooms_gateway_import as hri
    from gateway import session_hosted_service as shs
    from gateway import session_hosted_transport as sht
    from gateway.session_hosted_service import CanonicalHostedRoomService

    ops_home = tmp_path / "profiles" / "ops"
    claim_home = tmp_path / "profiles" / "claim"
    claim2_home = tmp_path / "profiles" / "claim2"
    for home in (ops_home, claim_home, claim2_home):
        home.mkdir(parents=True)
    _seed_row(ops_home, "ops-desk", "Group: desk")
    _seed_row(ops_home, "ops-desk-2", "Group: desk-2")
    _profile_room(claim_home, "desk")
    _profile_room(claim2_home, "desk-2")

    with open_persistence(profile_scope(home=ops_home)) as ops_store, \
            open_persistence(profile_scope(home=claim_home)) as claim_store, \
            open_persistence(profile_scope(home=claim2_home)) as claim2_store:
        ops_auth = SimpleNamespace(
            persistence=ops_store, profile_id=str(ops_home),
            epoch=ops_store.runtime.begin_epoch(instance_id="ops"), runner=None)
        claim_auth = SimpleNamespace(
            persistence=claim_store, profile_id=str(claim_home),
            epoch=claim_store.runtime.begin_epoch(instance_id="claim"), runner=None)
        claim2_auth = SimpleNamespace(
            persistence=claim2_store, profile_id=str(claim2_home),
            epoch=claim2_store.runtime.begin_epoch(instance_id="claim2"), runner=None)

        ops_svc = CanonicalHostedRoomService(ops_auth, None)
        claim_svc = CanonicalHostedRoomService(claim_auth, None)
        claim2_svc = CanonicalHostedRoomService(claim2_auth, None)
        ops_svc._transport_installed = True
        ops_svc._standalone_swept = True
        claim_svc._transport_installed = True
        claim_svc._standalone_swept = False
        claim2_svc._transport_installed = True
        claim2_svc._standalone_swept = False
        ops_auth.hosted_room_service = ops_svc
        claim_auth.hosted_room_service = claim_svc
        claim2_auth.hosted_room_service = claim2_svc

        served = [ops_auth, claim_auth]
        runner = SimpleNamespace(
            session_control_server=None,
            session_runtime_descriptor={"state": "ready"},
            _draining=False,
        )
        start_calls = []

        monkeypatch.setattr(shs, "active_authority", lambda _r: ops_auth)
        monkeypatch.setattr(shs, "serving_authorities", lambda _r: served)
        monkeypatch.setattr(sht, "install_hosted_transport", lambda *a, **kw: None)
        monkeypatch.setattr(shs.CanonicalHostedRoomService, "start", lambda self: start_calls.append(self))
        monkeypatch.setattr(hri, "import_after_ready", lambda _auths: None)

        # Part A: _ensure_hosted_service / _sweep_hot_served keeps both claim source and failed target gated.
        with monkeypatch.context() as patch:
            patch.setattr(
                ops_store.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            asyncio.run(shs._ensure_hosted_service(runner, claim_auth))
            shs.start_ready_hosted_services(runner)
        assert claim_svc._standalone_swept is False
        assert ops_svc._standalone_swept is False
        assert start_calls == []
        assert _get_session(ops_home, "ops-desk").title == "Group: desk"

        asyncio.run(shs._ensure_hosted_service(runner, claim_auth))
        shs.start_ready_hosted_services(runner)
        assert _get_session(ops_home, "ops-desk").title == "Group: desk (standalone)"
        assert claim_svc._standalone_swept is True
        assert ops_svc._standalone_swept is True
        assert len(start_calls) == 2

        ops_store.sessions.create(NewSession(session_id=SessionId("fresh-desk"), source="bot_room"))
        ops_store.hosted_rooms.label_room_session(
            epoch=ops_auth.epoch, session_id=SessionId("fresh-desk"), title="Group: desk")
        fresh = ops_store.sessions.get(SessionId("fresh-desk"))
        assert fresh is not None and fresh.title == "Group: desk"

        # Part B: ensure_hosted_service keeps both a new claim source and already-swept target gated on failure.
        served.append(claim2_auth)
        start_calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(
                ops_store.hosted_rooms, "move_aside_standalone_member_rows",
                lambda **_kw: (_ for _ in ()).throw(OSError("locked")))
            asyncio.run(shs.ensure_hosted_service(runner))
        assert claim2_svc._standalone_swept is False
        assert ops_svc._standalone_swept is False
        assert start_calls == []
        assert _get_session(ops_home, "ops-desk-2").title == "Group: desk-2"

        asyncio.run(shs.ensure_hosted_service(runner))
        assert _get_session(ops_home, "ops-desk-2").title == "Group: desk-2 (standalone)"
        assert claim2_svc._standalone_swept is True
        assert ops_svc._standalone_swept is True
        assert len(start_calls) == 3
