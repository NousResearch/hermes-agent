from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hermes_cli.active_sessions import (
    SESSION_NOT_OWNED,
    active_session_liveness_guard,
    active_session_registry_snapshot,
    try_acquire_active_session,
)
from persistence.conversation.sessions import SessionRecord
from tui_gateway import server


def _fake_persistence(source: str, ended: list):
    """A ``server._persistence_for`` stand-in whose handle reads every row as ``source`` and records each end."""
    record = SessionRecord(**{f.name: None for f in dataclasses.fields(SessionRecord)} | {"source": source})

    class _Sessions:
        def get(self, target):
            return record

    class _Runtime:
        def end_unless_ledger_busy(self, target, *, session_key, end_reason):
            ended.append((target, end_reason))
            return True

    class _Handle:
        sessions = _Sessions()
        runtime = _Runtime()

    return lambda _db: contextlib.nullcontext(_Handle())


_LEASE_HOLDER_SCRIPT = """
import os
import time
from pathlib import Path

from hermes_cli import active_sessions
from hermes_cli.active_sessions import try_acquire_active_session

boundary_file = os.environ.get("BOUNDARY_FILE")
if boundary_file:
    original_enter = active_sessions._FileLock.__enter__
    def instrumented_enter(self):
        Path(boundary_file).write_text("boundary", encoding="utf-8")
        return original_enter(self)
    active_sessions._FileLock.__enter__ = instrumented_enter

go_file = os.environ.get("GO_FILE")
if go_file:
    Path(os.environ["WAITING_FILE"]).write_text("waiting", encoding="utf-8")
    deadline = time.monotonic() + 120
    while not Path(go_file).exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for acquisition signal")
        time.sleep(0.02)
lease, message = try_acquire_active_session(
    session_id=os.environ["SESSION_ID"],
    surface="desktop",
    config={},
    track_liveness=True,
)
assert lease is not None and message is None, message
Path(os.environ["READY_FILE"]).write_text("ready", encoding="utf-8")
try:
    deadline = time.monotonic() + 120
    release_file = Path(os.environ["RELEASE_FILE"])
    while not release_file.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("timed out waiting for release signal")
        time.sleep(0.02)
finally:
    lease.release()
"""


def _spawn_lease_holder(
    *,
    home: Path,
    session_id: str,
    ready_file: Path,
    release_file: Path,
    boundary_file: Path | None = None,
    go_file: Path | None = None,
    waiting_file: Path | None = None,
) -> subprocess.Popen[str]:
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    for key in list(env):
        if key.endswith("_API_KEY") or key.endswith("_TOKEN"):
            env.pop(key)
    env.update({
        "HERMES_HOME": str(home),
        "PYTHONPATH": os.pathsep.join(
            part for part in (str(repo_root), env.get("PYTHONPATH", "")) if part
        ),
        "READY_FILE": str(ready_file),
        "RELEASE_FILE": str(release_file),
        "SESSION_ID": session_id,
    })
    if boundary_file is not None:
        env["BOUNDARY_FILE"] = str(boundary_file)
    if go_file is not None and waiting_file is not None:
        env["GO_FILE"] = str(go_file)
        env["WAITING_FILE"] = str(waiting_file)
    return subprocess.Popen(
        [sys.executable, "-c", _LEASE_HOLDER_SCRIPT],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_child_file(
    child: subprocess.Popen[str],
    path: Path,
    *,
    label: str,
    timeout: float = 60.0,
) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if child.poll() is not None:
            stdout, stderr = child.communicate()
            pytest.fail(
                f"{label} process exited before signalling readiness\n"
                f"stdout: {stdout}\nstderr: {stderr}"
            )
        if time.monotonic() >= deadline:
            pytest.fail(f"timed out waiting for {label} process")
        time.sleep(0.02)


def _stop_child(child: subprocess.Popen[str], release_file: Path) -> None:
    release_file.touch()
    if child.poll() is None:
        child.kill()
    child.communicate()


def test_unlimited_session_lease_is_real_even_without_a_cap(
    tmp_path: Path,
) -> None:
    """No cap configured must still fence the session (#94595).

    The old contract returned a disabled no-op lease here, which meant two
    processes could run one stored session concurrently by default.
    """
    home = tmp_path / "untracked-home"

    lease, message = try_acquire_active_session(
        session_id="untracked-session",
        surface="tui",
        config={},
        registry_home=home,
    )

    assert lease is not None and message is None
    assert lease.enabled is True
    entries = active_session_registry_snapshot(registry_home=home)
    assert [entry["session_id"] for entry in entries] == ["untracked-session"]
    lease.release()
    assert active_session_registry_snapshot(registry_home=home) == []


def test_orphan_guard_fails_closed_when_registry_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import active_sessions

    def _unavailable(*_args, **_kwargs):
        raise OSError("registry unavailable")

    monkeypatch.setattr(
        active_sessions,
        "active_session_liveness_guard",
        _unavailable,
    )

    with server._other_runtime_lease_guard(
        "preserved-session",
        {"profile_home": None},
    ) as sibling_active:
        assert sibling_active is True


def test_desktop_claim_fails_closed_when_registry_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: (_ for _ in ()).throw(OSError("config unavailable")),
    )

    desktop_lease, desktop_message = server._claim_active_session_slot(
        "desktop-session",
        live_session_id="desktop-runtime",
        surface="desktop",
    )
    tui_lease, tui_message = server._claim_active_session_slot(
        "tui-session",
        live_session_id="tui-runtime",
        surface="tui",
    )

    assert desktop_lease is None
    assert desktop_message == server._SESSION_OWNERSHIP_UNAVAILABLE
    # Every surface fails closed now (#94595): a claim that errored has not
    # proven the session is unowned, and proceeding leaseless reopens the
    # double-writer hole.
    assert tui_lease is None
    assert tui_message == server._SESSION_OWNERSHIP_UNAVAILABLE


def test_server_release_retries_liveness_lease_before_dropping_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Lease:
        enabled = True
        released = False
        track_liveness = True
        calls = 0

        def release(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError("replace failed once")
            self.released = True

    lease = _Lease()
    session = {"active_session_lease": lease}
    monkeypatch.setattr(server.time, "sleep", lambda *_args: None)

    assert server._release_active_session_slot(session) is True
    assert lease.calls == 2
    assert "active_session_lease" not in session


def test_automatic_cleanup_preserves_corrupt_registry_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_home = tmp_path / "profile-home"
    state_path = profile_home / "runtime" / "active_sessions.json"
    state_path.parent.mkdir(parents=True)
    corrupt = "{not-json"
    state_path.write_text(corrupt, encoding="utf-8")
    ended: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def _profile_db(_session: dict):
        yield object()

    monkeypatch.setattr(server, "_persistence_for", _fake_persistence("desktop", ended))

    monkeypatch.setattr(server, "_session_db", _profile_db)
    monkeypatch.setattr(
        server, "_notify_session_boundary", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "agent.subagents.background.interrupt_for_session", lambda *args, **kwargs: None
    )
    session = {
        "agent": None,
        "history": [],
        "history_lock": threading.Lock(),
        "profile_home": str(profile_home),
        "session_key": "preserved-session",
        "slash_worker": None,
        "source": "desktop",
    }

    server._finalize_session(session, end_reason="idle_timeout")

    assert ended == []
    assert state_path.read_text(encoding="utf-8") == corrupt


def test_own_live_lease_ids_reports_live_owners_and_skips_the_excluded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Lease:
        def __init__(self, lease_id: str) -> None:
            self.lease_id = lease_id

    first = _Lease("first")
    second = _Lease("second")
    monkeypatch.setattr(
        server,
        "_sessions",
        {
            "one": {"active_session_lease": first},
            "two": {"active_session_lease": second},
            "three": {"active_session_lease": None},
        },
    )

    assert server._own_live_lease_ids() == {"first", "second"}
    assert server._own_live_lease_ids(exclude=first) == {"second"}


def test_automatic_cleanup_reclaims_own_orphan_lease_not_treated_as_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_home = tmp_path / "profile-home"
    session_id = "own-orphan-session"
    owner_lease, message = server._claim_active_session_slot(
        session_id,
        live_session_id="vanished-runtime",
        surface="desktop",
        profile_home=profile_home,
    )
    assert owner_lease is not None and message is None
    # The owner vanished minutes ago; a lease written seconds ago is still
    # inside the self-orphan grace window and must be left alone.
    monkeypatch.setattr(
        "hermes_cli.active_sessions._SELF_ORPHAN_GRACE_SECONDS", 0.0
    )
    ended: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def _profile_db(_session: dict):
        yield object()

    monkeypatch.setattr(server, "_persistence_for", _fake_persistence("desktop", ended))

    monkeypatch.setattr(server, "_sessions", {})
    monkeypatch.setattr(server, "_session_db", _profile_db)
    monkeypatch.setattr(
        server, "_notify_session_boundary", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "agent.subagents.background.interrupt_for_session", lambda *args, **kwargs: None
    )
    session = {
        "active_session_lease": None,
        "agent": None,
        "history": [],
        "history_lock": threading.Lock(),
        "profile_home": str(profile_home),
        "session_key": session_id,
        "slash_worker": None,
        "source": "desktop",
    }

    server._finalize_session(session, end_reason="ws_orphan_reap")

    # Automatic Desktop cleanup must NOT end the durable row (#105588).
    assert ended == []
    assert active_session_registry_snapshot(registry_home=profile_home) == []


def test_liveness_guard_serializes_cross_process_acquire(tmp_path: Path) -> None:
    home = tmp_path / "guard-home"
    waiting_file = tmp_path / "child-waiting"
    boundary_file = tmp_path / "child-lock-boundary"
    go_file = tmp_path / "child-go"
    acquired_file = tmp_path / "child-acquired"
    release_file = tmp_path / "child-release"
    session_id = "guarded-session"
    child: subprocess.Popen[str] | None = None

    try:
        child = _spawn_lease_holder(
            home=home,
            session_id=session_id,
            ready_file=acquired_file,
            release_file=release_file,
            boundary_file=boundary_file,
            go_file=go_file,
            waiting_file=waiting_file,
        )
        _wait_for_child_file(child, waiting_file, label="lease contender bootstrap")

        with active_session_liveness_guard(
            session_id,
            registry_home=home,
        ) as active:
            assert active is False
            go_file.write_text("go", encoding="utf-8")
            _wait_for_child_file(child, boundary_file, label="lease lock boundary")
            time.sleep(0.25)
            assert not acquired_file.exists()
            assert child.poll() is None

        assert child is not None
        _wait_for_child_file(child, acquired_file, label="lease contender")
        release_file.write_text("release", encoding="utf-8")
        stdout, stderr = child.communicate(timeout=30)
        assert child.returncode == 0, f"stdout: {stdout}\nstderr: {stderr}"
        assert active_session_registry_snapshot(registry_home=home) == []
    finally:
        if child is not None:
            _stop_child(child, release_file)


def test_automatic_desktop_cleanup_preserves_sibling_and_releases_sole_owner_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every automatic cleanup reason must preserve another Desktop backend."""
    profile_home = tmp_path / "profile-home"
    ready_file = tmp_path / "child-ready"
    release_file = tmp_path / "child-release"
    session_id = "shared-profile-session"
    child = _spawn_lease_holder(
        home=profile_home,
        session_id=session_id,
        ready_file=ready_file,
        release_file=release_file,
    )
    ended: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def _profile_db(_session: dict):
        yield object()

    monkeypatch.setattr(server, "_persistence_for", _fake_persistence("desktop", ended))

    monkeypatch.setattr(server, "_load_cfg", dict)
    monkeypatch.setattr(server, "_get_db", lambda: None)
    monkeypatch.setattr(server, "_session_db", _profile_db)
    monkeypatch.setattr(
        server, "_notify_session_boundary", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "agent.subagents.background.interrupt_for_session", lambda *args, **kwargs: None
    )

    def _session(lease) -> dict:
        return {
            "active_session_lease": lease,
            "agent": None,
            "history": [],
            "history_lock": threading.Lock(),
            "profile_home": str(profile_home),
            "session_key": session_id,
            "slash_worker": None,
            "source": "desktop",
        }

    try:
        _wait_for_child_file(child, ready_file, label="lease holder")

        reasons = (
            "ws_orphan_reap",
            "ws_disconnect",
            "idle_timeout",
            "lru_evict",
            "tui_shutdown",
        )
        assert set(reasons) == server._AUTOMATIC_SESSION_END_REASONS

        # With the per-session fence (#94595) this backend can no longer claim
        # a second lease on a session another backend owns — the exact
        # double-writer state the fence exists to prevent.
        refused_lease, refusal = server._claim_active_session_slot(
            session_id,
            live_session_id="local-runtime",
            surface="desktop",
            profile_home=profile_home,
        )
        assert refused_lease is None
        assert getattr(refusal, "reason", None) == SESSION_NOT_OWNED
        assert (
            len(active_session_registry_snapshot(registry_home=profile_home)) == 1
        )

        # A LEASELESS local record of that session (a viewer / never-ran-a-turn
        # tab) must still preserve the sibling's session on every automatic
        # cleanup reason: the lifecycle guard consults the registry directly.
        for reason in reasons:
            server._finalize_session(_session(None), end_reason=reason)

            assert ended == []
            remaining = active_session_registry_snapshot(registry_home=profile_home)
            assert len(remaining) == 1
            assert remaining[0]["session_id"] == session_id

        # Explicit user close retains force/end semantics even with a sibling.
        server._finalize_session(_session(None), end_reason="tui_close")
        assert ended == [(session_id, "tui_close")]
        ended.clear()

        release_file.write_text("release", encoding="utf-8")
        stdout, stderr = child.communicate(timeout=30)
        assert child.returncode == 0, f"stdout: {stdout}\nstderr: {stderr}"
        assert active_session_registry_snapshot(registry_home=profile_home) == []

        for index, reason in enumerate(reasons):
            sole_lease, message = server._claim_active_session_slot(
                session_id,
                live_session_id=f"sole-runtime-{index}",
                surface="desktop",
                profile_home=profile_home,
            )
            assert sole_lease is not None and message is None

            server._finalize_session(_session(sole_lease), end_reason=reason)
            assert active_session_registry_snapshot(registry_home=profile_home) == []

        # Automatic Desktop cleanup must NOT end the durable row, even for
        # sole owners — the conversation stays open until the user explicitly
        # closes or archives it.  (#105588)
        assert ended == []
    finally:
        _stop_child(child, release_file)


# ── #104691: a reconnecting client under a NEW runtime owns its own chat ──

def _runtime_record(session_key: str, transport, *, running: bool) -> dict:
    class _Agent:
        interrupted = False

        def request_interrupt(self, *args, **kwargs) -> None:
            self.interrupted = True

        def interrupt(self, *args, **kwargs) -> None:
            self.interrupted = True

        def clear_interrupt(self) -> None:
            pass

    return {
        "agent": _Agent(), "agent_ready": None, "transport": transport, "running": running,
        "last_active": time.time(), "created_at": time.time(), "source": "desktop",
        "session_key": session_key, "history": [], "history_lock": threading.Lock(),
        "active_session_lease": None, "profile_home": None,
    }


def test_new_runtime_takes_over_detached_sibling_lease_in_same_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desktop restores a chat under a new runtime while the old, client-less runtime (wedged turn) still holds
    the lease: the new runtime gets the lease, the old turn is interrupted, the registry follows."""
    key = "restored-chat"
    old = _runtime_record(key, server._detached_ws_transport, running=True)
    new = _runtime_record(key, object(), running=False)
    monkeypatch.setattr(server, "_sessions", {"old": old, "new": new})
    assert server._ensure_active_session_slot("old", old) is None
    lease = old["active_session_lease"]

    assert server._ensure_active_session_slot("new", new) is None

    assert new["active_session_lease"] is lease and "active_session_lease" not in old
    assert old["agent"].interrupted and old["_turn_cancel_requested"] is True
    (entry,) = active_session_registry_snapshot()
    assert entry["lease_id"] == lease.lease_id and entry["metadata"]["live_session_id"] == "new"

    # The mark is not sticky: when the roles flip (new client gone, old runtime submits again) the old record
    # owns the lease again and must finalize like any owner.
    new["transport"] = server._detached_ws_transport
    assert server._ensure_active_session_slot("old", old) is None
    assert old["active_session_lease"] is lease and "_lease_taken_over" not in old
    assert new.get("_lease_taken_over") is True and "active_session_lease" not in new
    lease.release()


@pytest.mark.live_system_guard_bypass
def test_a_live_foreign_lease_is_taken_over_only_when_provably_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-client handoff replaces "never touch a live foreign lease" (2026-10-16).

    What still holds: a chat whose turn is still producing progress is never taken over, whoever
    holds its lease. What changed: an INTERACTIVE lease that is idle is taken over even while its
    holder still has a client attached - "I walked away from this chat on one computer and want to
    continue it on another".
    """
    hermes_home = Path(os.environ["HERMES_HOME"])
    ready_file, release_file = tmp_path / "ready", tmp_path / "release"
    child = _spawn_lease_holder(home=hermes_home, session_id="foreign-chat", ready_file=ready_file,
                                release_file=release_file)
    try:
        _wait_for_child_file(child, ready_file, label="foreign lease holder")
        foreign = _runtime_record("foreign-chat", object(), running=False)
        monkeypatch.setattr(server, "_sessions", {"f": foreign})

        marker = hermes_home / "desktop" / "interrupted_turns.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.time()
        marker.write_text(json.dumps({"foreign-chat": {
            "attempts": 0, "prompt": "busy", "started_at": stamp, "progress_at": stamp,
            "auto_continue": False, "writer_pid": child.pid,
        }}), encoding="utf-8")

        refusal = server._ensure_active_session_slot("f", foreign)
        assert getattr(refusal, "reason", None) == SESSION_NOT_OWNED
        assert foreign.get("active_session_lease") is None

        marker.unlink()
        assert server._ensure_active_session_slot("f", foreign) is None
        assert foreign["active_session_lease"] is not None
        foreign["active_session_lease"].release()
    finally:
        _stop_child(child, release_file)

def test_takeover_stays_within_the_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Timestamp ids collide across profiles' stores (#100029): profile B's refusal must not lift profile A's
    detached runtime's lease — the entry that refused lives in B's registry, not A's."""
    home_a, home_b = tmp_path / "A", tmp_path / "B"
    key = "20260916_175430_a9e77f"
    sibling = {**_runtime_record(key, server._detached_ws_transport, running=True), "profile_home": str(home_a)}
    new = {**_runtime_record(key, object(), running=False), "profile_home": str(home_b)}
    monkeypatch.setattr(server, "_sessions", {"a": sibling, "b": new})
    assert server._ensure_active_session_slot("a", sibling) is None
    holder_b, message = try_acquire_active_session(
        session_id=key, surface="desktop", config={}, metadata={"live_session_id": "other-window"},
        track_liveness=True, registry_home=home_b)
    assert holder_b is not None and message is None
    try:
        refusal = server._ensure_active_session_slot("b", new)
        assert getattr(refusal, "reason", None) == SESSION_NOT_OWNED
        assert new.get("active_session_lease") is None
        assert sibling["active_session_lease"] is not None and not sibling["agent"].interrupted
    finally:
        holder_b.release()
        sibling["active_session_lease"].release()


def test_taken_over_runtime_finalize_spares_the_new_owners_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a takeover the old record's automatic reap must not end the durable row, interrupt the key's
    delegations or unregister the approval callback — the new runtime is driving all three now."""
    key = "restored-tui-chat"
    old = {**_runtime_record(key, server._detached_ws_transport, running=True), "source": "tui", "slash_worker": None}
    new = {**_runtime_record(key, object(), running=False), "source": "tui"}
    monkeypatch.setattr(server, "_sessions", {"old": old, "new": new})
    assert server._ensure_active_session_slot("old", old) is None
    assert server._ensure_active_session_slot("new", new) is None
    lease = new["active_session_lease"]

    ended: list = []
    key_interrupts: list = []
    unregistered: list = []

    @contextlib.contextmanager
    def _db(_session):
        yield object()

    monkeypatch.setattr(server, "_persistence_for", _fake_persistence("tui", ended))

    monkeypatch.setattr(server, "_session_db", _db)
    monkeypatch.setattr(server, "_notify_session_boundary", lambda *a, **k: None)
    monkeypatch.setattr("agent.subagents.background.interrupt_for_session",
                        lambda *a, **k: key_interrupts.append(k.get("session_key")))
    monkeypatch.setattr("approval.gate.unregister_gateway_notify", lambda k: unregistered.append(k))
    try:
        server._teardown_session(old, end_reason="ws_orphan_reap")
        assert ended == [] and key_interrupts == [""] and unregistered == []
        assert lease.released is False and new["active_session_lease"] is lease
    finally:
        lease.release()
