"""RPC dispatch enters its owner's profile scope without reading profile files on the event loop.

Every client RPC (and the classic CLI / Ink / Desktop poll ``subagent.list`` and ``process.list``
every 1-5 s per open session) runs under ``owner_scope``. On a multiplexed gateway that scope reads
the profile's ``.env``, ``config.yaml`` and terminal policy; on the loop it was the largest single
cost of dispatch with many sessions open (gateway disconnects under load).
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest


def _authority(home, multiplex=True):
    return SimpleNamespace(profile_id=str(home),
                           runner=SimpleNamespace(config=SimpleNamespace(multiplex_profiles=multiplex)))


def _bound():
    from agent.secret_scope import current_secret_scope, current_secret_scope_home
    from hermes_constants import get_hermes_home_override
    from terminal_backends.terminal_scope import get_terminal_scope
    secrets = current_secret_scope()
    terminal = get_terminal_scope()
    return {"home": get_hermes_home_override(),
            "secrets": dict(secrets) if secrets is not None else None,
            "secret_home": current_secret_scope_home(),
            "terminal": dict(terminal) if terminal is not None else None,
            "terminal_type": type(terminal).__name__}


@pytest.fixture
def profile(tmp_path):
    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True)
    (home / ".env").write_text("LOOPSTALL_PROBE_KEY=from-profile\nTERMINAL_TIMEOUT=77\n", encoding="utf-8")
    (home / "config.yaml").write_text("terminal:\n  backend: local\n  cwd: /srv/work\n", encoding="utf-8")
    return home


@pytest.mark.asyncio
async def test_async_owner_scope_binds_what_owner_scope_binds_with_the_reads_off_the_loop(profile, monkeypatch):
    from gateway import session_authorities
    from terminal_backends import terminal_scope

    authority = _authority(profile)
    with session_authorities.owner_scope(authority):
        expected = _bound()
    assert expected["home"] == str(profile) and expected["secrets"]["LOOPSTALL_PROBE_KEY"] == "from-profile"
    assert expected["terminal"]["TERMINAL_TIMEOUT"] == "77"

    loop_thread = threading.get_ident()
    build_threads = []
    real_build = terminal_scope.build_profile_terminal_scope

    def build(*args, **kwargs):
        build_threads.append(threading.get_ident())
        return real_build(*args, **kwargs)

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", build)
    before = _bound()
    async with session_authorities.async_owner_scope(authority):
        got = _bound()
        await asyncio.sleep(0)  # the scope spans awaits, as a dispatched handler's does
        assert _bound() == got
    assert got == expected
    assert build_threads and loop_thread not in build_threads, "the terminal policy was built on the event loop"
    assert _bound() == before, "the scope leaked past the async with"


@pytest.mark.asyncio
async def test_async_owner_scope_keeps_owner_scope_for_unrouted_owners(tmp_path):
    """A single-profile gateway, a symbolic test owner and a vanished home bind exactly what
    ``owner_scope`` binds (nothing, or the launch scope), without a worker hop."""
    from gateway.session_authorities import async_owner_scope, owner_scope

    for authority in (_authority(tmp_path, multiplex=False), _authority("fixture"),
                      _authority(tmp_path / "gone")):
        with owner_scope(authority):
            expected = _bound()
        async with async_owner_scope(authority):
            assert _bound() == expected


class _RecordingLock:
    """``event_stream.lock`` stand-in: records the thread that takes it, optionally runs a hook first."""

    def __init__(self, on_enter=None):
        self.threads = []
        self._on_enter = on_enter

    def __enter__(self):
        self.threads.append(threading.get_ident())
        if self._on_enter:
            self._on_enter()
        return self

    def __exit__(self, *exc):
        return False


def _ancillary_fixture(monkeypatch, *, on_enter=None, snapshot=None):
    from gateway import session_ancillary
    lock = _RecordingLock(on_enter)
    live = SimpleNamespace(event_stream=SimpleNamespace(lock=lock), source=None)
    authority = SimpleNamespace(sessions={"s1": live}, persistence=None)
    monkeypatch.setattr(session_ancillary, "authorize", lambda *a, **k: None)
    monkeypatch.setattr(session_ancillary, "control_snapshot", snapshot or (lambda authority, ref: {"revision": "r1"}))
    ref = SimpleNamespace(session_id="s1", profile_id="fixture")
    return session_ancillary, SimpleNamespace(authority=authority), ref, lock


@pytest.mark.asyncio
async def test_ancillary_polls_take_the_event_lock_off_the_loop(monkeypatch):
    """Persisted control polls read state.db in a worker without taking the event lock at all; live
    projections take the session's event lock in a worker, not on the event loop."""
    threads = []
    session_ancillary, connection, ref, lock = _ancillary_fixture(
        monkeypatch, snapshot=lambda authority, ref: (threads.append(threading.get_ident()), {"revision": "r1"})[1])
    result = await session_ancillary.read(connection, ref, {"session_id": "s1"}, kind="control")
    assert result == {"control": {"revision": "r1"}}
    assert threads and threading.get_ident() not in threads, "control_snapshot ran on the event loop"
    assert not lock.threads, "control_snapshot reads storage and must not hold event_stream.lock"


@pytest.mark.asyncio
async def test_ancillary_poll_of_a_session_retired_mid_read_is_not_found(monkeypatch):
    """A chat deleted or pruned while its poll waits in the worker answers not_found (what the loop-side
    check answers), not an internal error from the projection re-indexing ``authority.sessions``."""
    from persistence.core.errors import AuthorityRefusal

    def retire_then_index(authority, ref):
        authority.sessions.pop("s1")
        return authority.sessions["s1"]  # physical_target / _require_current_route re-index like this

    session_ancillary, connection, ref, _lock = _ancillary_fixture(monkeypatch, snapshot=retire_then_index)
    with pytest.raises(AuthorityRefusal) as exc:
        await session_ancillary.read(connection, ref, {"session_id": "s1"}, kind="control")
    assert str(exc.value) == "not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, params", [("subagents", {}), ("processes", {}), ("tail", {"subagent_id": "sa-1"})])
async def test_real_projection_paused_while_the_session_is_retired_is_not_found(monkeypatch, kind, params):
    """The real projection (no stubs past the lock) paused on the event lock while delete/prune retires the
    session: ``retire_live_sessions`` pops ``authority.sessions`` on the loop without that lock, and the
    projection's own re-index (``_require_current_route``) must answer not_found, not a dispatch crash."""
    from persistence.core.errors import AuthorityRefusal

    holder = {}
    session_ancillary, connection, ref, lock = _ancillary_fixture(
        monkeypatch, on_enter=lambda: holder["authority"].sessions.pop("s1"))
    holder["authority"] = connection.authority
    with pytest.raises(AuthorityRefusal) as exc:
        await session_ancillary.read(connection, ref, {"session_id": "s1", **params}, kind=kind)
    assert str(exc.value) == "not_found"
    assert lock.threads and threading.get_ident() not in lock.threads


@pytest.mark.asyncio
async def test_ancillary_projection_keyerror_of_a_live_session_still_raises(monkeypatch):
    """Only a retired session maps to not_found: a KeyError from a bug in a live session's projection
    still surfaces."""
    def broken(authority, ref):
        return {}["missing"]

    session_ancillary, connection, ref, _lock = _ancillary_fixture(monkeypatch, snapshot=broken)
    with pytest.raises(KeyError):
        await session_ancillary.read(connection, ref, {"session_id": "s1"}, kind="control")


@pytest.mark.asyncio
async def test_subagent_tail_reads_transcript_outside_event_stream_lock(monkeypatch, tmp_path):
    """F2: ``subagent.tail`` resolves the path under ``event_stream.lock`` and performs disk I/O
    after releasing the lock so streaming tokens never stall on filesystem reads."""
    import builtins

    transcript = tmp_path / "child.log"
    transcript.write_text("hello tail", encoding="utf-8")

    held = {"count": 0}
    reads_under_lock = []

    class _TrackingLock:
        def __enter__(self):
            held["count"] += 1
            return self

        def __exit__(self, *exc):
            held["count"] -= 1
            return False

    from gateway import session_ancillary
    lock = _TrackingLock()
    live = SimpleNamespace(event_stream=SimpleNamespace(lock=lock), source=None)
    authority = SimpleNamespace(sessions={"s1": live}, persistence=None)
    ref = SimpleNamespace(session_id="s1", profile_id="fixture")
    connection = SimpleNamespace(authority=authority)

    monkeypatch.setattr(session_ancillary, "authorize", lambda *a, **k: None)
    monkeypatch.setattr(session_ancillary, "_require_current_route", lambda *a, **k: None)
    monkeypatch.setattr(
        session_ancillary,
        "_owner_objects",
        lambda *a, **k: (None, [{"subagent_id": "sa-1", "agent": SimpleNamespace(_live_transcript_path=str(transcript))}]),
    )

    real_open = builtins.open

    def tracking_open(file, *args, **kwargs):
        if str(file) == str(transcript):
            reads_under_lock.append(held["count"])
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)

    result = await session_ancillary.read(connection, ref, {"session_id": "s1", "subagent_id": "sa-1"}, kind="tail")
    assert result == {"subagent_id": "sa-1", "available": True, "text": "hello tail", "truncated": False}
    assert reads_under_lock == [0], f"disk I/O ran under event_stream.lock: {reads_under_lock}"


@pytest.mark.asyncio
async def test_subagent_control_offloads_storage_and_locks_off_the_loop(monkeypatch):
    """``subagent.interrupt`` and ``subagent.steer`` run ``physical_target``,
    ``event_stream.lock``, ``interrupt_child``, and ``_active_subagents_lock`` in a worker thread."""
    from agent.subagents import registry
    from gateway import session_ancillary

    loop_thread = threading.get_ident()
    target_threads = []
    interrupt_threads = []
    steer_threads = []

    class _Child:
        def steer(self, text):
            steer_threads.append((threading.get_ident(), text))
            return True

    child = _Child()
    lock = _RecordingLock()
    live = SimpleNamespace(event_stream=SimpleNamespace(lock=lock), source=None)
    authority = SimpleNamespace(sessions={"s1": live}, persistence=None)
    ref = SimpleNamespace(session_id="s1", profile_id="fixture")
    connection = SimpleNamespace(authority=authority)

    monkeypatch.setattr(session_ancillary, "authorize", lambda *a, **k: None)
    monkeypatch.setattr(
        session_ancillary,
        "physical_target",
        lambda *a, **k: (target_threads.append(threading.get_ident()), "s1")[1],
    )
    monkeypatch.setattr(session_ancillary, "_require_current_route", lambda *a, **k: None)
    monkeypatch.setattr(
        session_ancillary,
        "_owner_objects",
        lambda *a, **k: (None, [{"subagent_id": "sa-1", "agent": child}]),
    )
    monkeypatch.setattr(
        registry,
        "interrupt_child",
        lambda *a, **k: (interrupt_threads.append(threading.get_ident()), True)[1],
    )
    monkeypatch.setitem(registry._active_subagents, "sa-1", {"agent": child, "accepting_steer": True})

    stop_result = await session_ancillary.subagent_control(
        connection, ref, {"session_id": "s1", "subagent_id": "sa-1"}, steer=False
    )
    assert stop_result == {"found": True, "subagent_id": "sa-1"}

    steer_result = await session_ancillary.subagent_control(
        connection, ref, {"session_id": "s1", "subagent_id": "sa-1", "text": "pivot"}, steer=True
    )
    assert steer_result == {"status": "queued", "subagent_id": "sa-1", "text": "pivot"}

    assert target_threads and loop_thread not in target_threads
    assert lock.threads and loop_thread not in lock.threads
    assert interrupt_threads and loop_thread not in interrupt_threads
    assert steer_threads == [(steer_threads[0][0], "pivot")] and steer_threads[0][0] != loop_thread


@pytest.mark.asyncio
async def test_subagent_control_retired_session_mid_dispatch_is_not_found(monkeypatch):
    """Retiring the session while ``subagent_control`` awaits the event lock returns ``not_found``."""
    from gateway import session_ancillary
    from persistence.core.errors import AuthorityRefusal

    holder = {}
    lock = _RecordingLock(on_enter=lambda: holder["authority"].sessions.pop("s1"))
    live = SimpleNamespace(event_stream=SimpleNamespace(lock=lock), source=None)
    authority = SimpleNamespace(sessions={"s1": live}, persistence=None)
    holder["authority"] = authority
    ref = SimpleNamespace(session_id="s1", profile_id="fixture")
    connection = SimpleNamespace(authority=authority)

    monkeypatch.setattr(session_ancillary, "authorize", lambda *a, **k: None)
    monkeypatch.setattr(session_ancillary, "physical_target", lambda *a, **k: "s1")

    with pytest.raises(AuthorityRefusal) as exc:
        await session_ancillary.subagent_control(
            connection, ref, {"session_id": "s1", "subagent_id": "sa-1"}, steer=False
        )
    assert str(exc.value) == "not_found"
    assert lock.threads and threading.get_ident() not in lock.threads


@pytest.mark.asyncio
async def test_approvals_pending_and_received_run_off_the_loop(monkeypatch):
    """``approval.pending`` and ``approval.received`` acquire ``event_stream.lock`` and call
    ``ack_gateway_approval`` in a worker thread instead of blocking the event loop."""
    from approval import gate
    from gateway import session_ancillary
    from persistence.core.errors import AuthorityRefusal

    loop_thread = threading.get_ident()
    ack_threads = []
    prompt = {
        "kind": "approval",
        "prompt_id": "req-1",
        "command": "rm -rf build",
        "description": "clean build",
        "choices": ["once", "always"],
    }
    lock = _RecordingLock()
    live = SimpleNamespace(
        event_stream=SimpleNamespace(lock=lock),
        controls=SimpleNamespace(pending={"k": ("route-1", prompt)}),
    )
    authority = SimpleNamespace(sessions={"s1": live}, persistence=None)
    ref = SimpleNamespace(session_id="s1", profile_id="fixture")
    connection = SimpleNamespace(authority=authority)

    monkeypatch.setattr(session_ancillary, "authorize", lambda *a, **k: None)
    monkeypatch.setattr(
        gate,
        "ack_gateway_approval",
        lambda route, req_id: (ack_threads.append((threading.get_ident(), route, req_id)), True)[1],
    )

    pending_res = await session_ancillary.approvals(connection, ref, {"session_id": "s1"}, ack=False)
    assert pending_res == {
        "approvals": [{
            "request_id": "req-1",
            "command": "rm -rf build",
            "description": "clean build",
            "choices": ["once", "always"],
            "allow_permanent": True,
        }]
    }
    ack_res = await session_ancillary.approvals(
        connection, ref, {"session_id": "s1", "request_id": "req-1"}, ack=True
    )
    assert ack_res == {"acknowledged": True}
    assert len(lock.threads) == 2 and loop_thread not in lock.threads
    assert ack_threads == [(ack_threads[0][0], "route-1", "req-1")] and ack_threads[0][0] != loop_thread

    # Session retired before worker enters event_stream.lock -> not_found
    retire_lock = _RecordingLock(on_enter=lambda: authority.sessions.pop("s1"))
    live.event_stream.lock = retire_lock
    with pytest.raises(AuthorityRefusal) as exc:
        await session_ancillary.approvals(connection, ref, {"session_id": "s1"}, ack=False)
    assert str(exc.value) == "not_found"
    assert retire_lock.threads and loop_thread not in retire_lock.threads
