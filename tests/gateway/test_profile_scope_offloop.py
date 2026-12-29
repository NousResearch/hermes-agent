"""Routed-profile scopes must resolve their files off the event loop too.

``_async_profile_runtime_scope`` already offloaded the *secret* hydration; the terminal policy
behind it (``.env`` + ``config.yaml``) was still built on the loop, on every routed turn and on
every handoff-watcher tick that enters a profile scope. Same blocking read, same failure mode as
the launch seam: a stalled disk read holds the loop past the liveness probe and
``gateway.shutdown_watchdog`` exits the gateway with 75.

These tests pin that: the terminal policy is built in a worker thread, and the scope a body sees is
identical to the synchronous seam's.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from terminal_backends import terminal_scope
from terminal_backends.terminal_scope import (
    TerminalPolicyRefusal,
    TerminalPolicyUnavailable,
    get_terminal_scope,
)


@pytest.fixture
def profile_home(tmp_path):
    home = tmp_path / "profiles" / "beta"
    home.mkdir(parents=True)
    (home / ".env").write_text("ROUTED_TOKEN=from-dotenv\n", encoding="utf-8")
    (home / "config.yaml").write_text("terminal:\n  env: local\n", encoding="utf-8")
    return home


@pytest.fixture
def gateway_run():
    from gateway import run as gateway_run
    return gateway_run


def test_loop_keeps_running_while_the_terminal_policy_stalls(gateway_run, profile_home, monkeypatch):
    real_build = terminal_scope.build_profile_terminal_scope
    build_started = threading.Event()
    release = threading.Event()

    def stalled_build(*args, **kwargs):
        # Held until the loop ticks after the build began: on the loop thread nothing ticks.
        build_started.set()
        if not release.wait(2.0):
            raise AssertionError("event loop did not keep running while the build was in flight")
        return real_build(*args, **kwargs)

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", stalled_build)

    async def body():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while not release.is_set():
                await asyncio.sleep(0)
                if build_started.is_set():
                    ticks += 1
                    if ticks >= 5:
                        release.set()

        task = asyncio.create_task(ticker())
        try:
            async with gateway_run._async_profile_runtime_scope(profile_home):
                pass
        finally:
            task.cancel()
        return ticks

    assert asyncio.run(body()) >= 5, "event loop was blocked for the whole build"


def test_routed_scope_matches_the_synchronous_seam(gateway_run, profile_home):
    with gateway_run._profile_runtime_scope(profile_home):
        sync_scope = dict(get_terminal_scope() or {})

    async def body():
        async with gateway_run._async_profile_runtime_scope(profile_home):
            return dict(get_terminal_scope() or {})

    assert asyncio.run(body()) == sync_scope


def test_unreadable_policy_still_installs_the_refusal_scope(gateway_run, profile_home, monkeypatch):
    def broken_build(*_args, **_kwargs):
        raise TerminalPolicyUnavailable("cannot read config.yaml")

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", broken_build)

    async def body():
        async with gateway_run._async_profile_runtime_scope(profile_home):
            return get_terminal_scope()

    installed = asyncio.run(body())

    assert isinstance(installed, TerminalPolicyRefusal)
    assert "cannot read config.yaml" in installed.reason


def test_prepared_policy_is_not_rebuilt(gateway_run, profile_home, monkeypatch):
    """An explicit ``prepared_terminal_scope`` is installed as-is (no second read)."""
    calls: list[int] = []

    def counting_build(*_args, **_kwargs):
        calls.append(1)
        return {"TERMINAL_ENV": "docker"}

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", counting_build)

    prepared = {"TERMINAL_ENV": "ssh"}
    with gateway_run._profile_runtime_scope(profile_home, prepared_terminal_scope=prepared):
        assert get_terminal_scope() == {"TERMINAL_ENV": "ssh"}

    assert calls == []


def test_async_routed_scope_survives_concurrent_config_write(profile_home, tmp_path, monkeypatch):
    from gateway import run, run_profile_scope
    from gateway.profile_scope_prefetch import prepared_for
    from hermes_cli.config_backend import write_config_key

    other = tmp_path / "profiles" / "other"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    real_prepare = run_profile_scope.prepare_profile_runtime_scope
    writes = 0

    def prepare_with_concurrent_write(*args, **kwargs):
        nonlocal writes
        writes += 1
        write_config_key(other / "config.yaml", "display.skin", f"skin-{writes}")
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", prepare_with_concurrent_write)

    with run._profile_runtime_scope(profile_home):
        sync_scope = dict(get_terminal_scope() or {})

    async def body():
        async with run._async_profile_runtime_scope(profile_home):
            return prepared_for(profile_home), dict(get_terminal_scope() or {})

    prepared, terminal = asyncio.run(body())

    assert writes >= 2
    assert prepared is None
    assert terminal == sync_scope


def test_websocket_close_prepares_profile_policy_off_loop(profile_home, monkeypatch):
    """Regression for #144883: WebSocket teardown must not stall gateway liveness."""
    from types import SimpleNamespace

    from gateway.session_controls import AuthorityConnection

    real_build = terminal_scope.build_profile_terminal_scope
    read_started = threading.Event()
    release = threading.Event()

    def stalled_build(*args, **kwargs):
        read_started.set()
        assert release.wait(2.0), "WebSocket close blocked the event loop during profile policy read"
        return real_build(*args, **kwargs)

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", stalled_build)

    # Keep transport teardown real while avoiding an unrelated SessionDB fixture.
    authority = SimpleNamespace(
        profile_id=str(profile_home),
        runner=SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True)),
        sessions={},
        events={},
    )
    connection = object.__new__(AuthorityConnection)
    connection.authority = authority
    connection.actor = SimpleNamespace(transport_id="teardown-test")
    connection._siblings = {}
    connection.subscriptions = {"evicted-session": object()}  # its session is gone: no detach call
    connection.handed_back = set()

    async def drive_close():
        async def keep_loop_alive():
            while not read_started.is_set():
                await asyncio.sleep(0)
            release.set()

        ticker = asyncio.create_task(keep_loop_alive())
        try:
            await connection.close()
        finally:
            release.set()
            ticker.cancel()
            await asyncio.gather(ticker, return_exceptions=True)

    asyncio.run(drive_close())
    assert read_started.is_set(), "test did not enter the profile policy reader"


def test_handoff_watcher_reads_the_launch_scope_off_the_loop(monkeypatch):
    """The reported stack (#144883): every ``_handoff_watcher`` tick enters the launch profile's scope
    once multiplexing is on, and building it reads the launch ``.env``. That read must run in a worker
    while the loop keeps serving callbacks; the body still sees the launch profile's terminal policy."""
    import types

    from hermes_cli import profile_env
    from gateway import run
    from hermes_constants import get_process_hermes_home
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting

    launch_env = get_process_hermes_home() / ".env"
    launch_env.parent.mkdir(parents=True, exist_ok=True)
    launch_env.write_text("LAUNCH_TOKEN=x\n", encoding="utf-8")
    (launch_env.parent / "config.yaml").write_text("terminal:\n  timeout: 77\n", encoding="utf-8")
    activate_multi_profile_hosting()
    real_load = profile_env.load_env_file
    reads: list[tuple[bool, bool]] = []
    seen: list[object] = []
    loop_holder: dict[str, asyncio.AbstractEventLoop] = {}

    def stalled_load(path, *args, **kwargs):
        if path == launch_env:
            ran = threading.Event()
            loop_holder["loop"].call_soon_threadsafe(ran.set)  # runs only if the loop is free
            reads.append((threading.current_thread() is threading.main_thread(), ran.wait(2.0)))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(profile_env, "load_env_file", stalled_load)
    monkeypatch.setattr(run, "_handoff_watch_scopes", lambda _runner: [(None, None)])

    real_sleep = asyncio.sleep

    async def no_sleep(_seconds):  # the watcher's fixed 5 s startup wait; still yields
        await real_sleep(0)

    class _Coordination:
        async def list_pending_handoffs(self):
            seen.append((get_terminal_scope() or {}).get("TERMINAL_TIMEOUT"))
            return []

    states = iter([True, False])
    runner = types.SimpleNamespace(
        persistence=types.SimpleNamespace(aio=types.SimpleNamespace(coordination=_Coordination())),
        _run_in_executor_with_context=asyncio.to_thread,
    )

    class _Running:
        def __bool__(self):
            return next(states, False)

    runner._running = _Running()

    async def process_handoff(row, profile_name=None):
        return None

    runner._process_handoff = process_handoff

    async def drive():
        loop_holder["loop"] = asyncio.get_running_loop()
        monkeypatch.setattr(run.asyncio, "sleep", no_sleep)
        await asyncio.wait_for(run.GatewayRunner._handoff_watcher(runner, interval=0.0), timeout=10)

    asyncio.run(drive())

    assert reads, "the watcher never built the launch scope"
    assert all(not on_loop and loop_ran for on_loop, loop_ran in reads), (
        f"launch .env was read on the event loop thread (on_loop, loop_ran) = {reads}")
    assert seen == ["77"], "the tick did not see the launch profile's terminal policy"


def test_async_routed_scope_builds_the_policy_under_the_routed_profile(profile_home, tmp_path, monkeypatch):
    """Moving the build off the loop must keep ``bind_state``'s rule: the terminal policy is built
    under the TARGET profile's home and secrets, so a managed ``${VAR}`` in ``terminal:`` resolves
    against the routed profile, never the caller's environment."""
    from gateway import run
    from hermes_cli import managed_scope

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("terminal:\n  ssh_host: ${SSH_TARGET}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("SSH_TARGET", "launch-host")
    managed_scope.invalidate_managed_cache()
    with (profile_home / ".env").open("a", encoding="utf-8") as f:
        f.write("SSH_TARGET=routed-host\n")

    async def body():
        async with run._async_profile_runtime_scope(profile_home):
            return (get_terminal_scope() or {}).get("TERMINAL_SSH_HOST")

    try:
        assert asyncio.run(body()) == "routed-host"
    finally:
        managed_scope.invalidate_managed_cache()


def test_websocket_close_finishes_teardown_when_cancelled_during_scope_preparation(profile_home, monkeypatch):
    """Cancelling close() while the owner scope is prepared in its worker must not abandon teardown:
    the live session still loses this subscriber, and the transport and event registration go.
    Its one-shot replies are cancelled before that first await, as before the hop existed."""
    from types import SimpleNamespace

    from gateway import session_local_migration
    from gateway.session_controls import AuthorityConnection

    read_started = threading.Event()
    release = threading.Event()
    released: list[bool] = []
    real_build = terminal_scope.build_profile_terminal_scope

    forgotten: list[object] = []
    forgotten_before_prep: list[bool] = []

    def stalled_build(*args, **kwargs):
        forgotten_before_prep.append(bool(forgotten))
        read_started.set()
        released.append(release.wait(5.0))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(terminal_scope, "build_profile_terminal_scope", stalled_build)
    from gateway import session_llm_oneshot
    monkeypatch.setattr(session_llm_oneshot, "forget", forgotten.append)
    unbound: list[str] = []
    monkeypatch.setattr(session_local_migration, "unbind_native_transport",
                        lambda _authority, actor: unbound.append(actor.transport_id))

    subscription = object()
    live = SimpleNamespace(subscribers={subscription})

    async def detach(_actor, sub, *, orphaned):
        live.subscribers.discard(sub)

    authority = SimpleNamespace(
        profile_id=str(profile_home),
        runner=SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True)),
        sessions={"live-session": live},
        events={"cancel-test": object()},
        detach=detach,
    )
    connection = object.__new__(AuthorityConnection)
    connection.authority = authority
    connection.actor = SimpleNamespace(transport_id="cancel-test")
    connection._siblings = {}
    connection.subscriptions = {"live-session": subscription}
    connection.handed_back = set()

    async def drive():
        closing = asyncio.create_task(connection.close())
        try:
            assert await asyncio.to_thread(read_started.wait, 5.0), "close never prepared the owner scope"
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
        finally:
            release.set()
        # The teardown outlives its cancelled caller: wait for whatever it left running.
        others = asyncio.all_tasks() - {asyncio.current_task()}
        await asyncio.wait_for(asyncio.gather(*others), timeout=5)

    asyncio.run(drive())
    assert released == [True]
    assert forgotten_before_prep == [True], "one-shot replies outlived the socket into the teardown"
    assert live.subscribers == set()
    assert unbound == ["cancel-test"]
    assert connection.subscriptions == {}
    assert "cancel-test" not in authority.events


def test_websocket_close_still_tears_down_when_a_sibling_close_fails(monkeypatch):
    """A sibling whose teardown raises (its own scope preparation refused) must not leave this
    socket's transport bound or its event registration behind."""
    from types import SimpleNamespace

    from gateway import session_local_migration
    from gateway.session_controls import AuthorityConnection

    unbound: list[str] = []
    monkeypatch.setattr(session_local_migration, "unbind_native_transport",
                        lambda _authority, actor: unbound.append(actor.transport_id))

    class _FailingSibling:
        async def close(self):
            raise RuntimeError("cannot schedule new futures after shutdown")

    authority = SimpleNamespace(sessions={}, events={"primary": object()})
    connection = object.__new__(AuthorityConnection)
    connection.authority = authority
    connection.actor = SimpleNamespace(transport_id="primary")
    connection._siblings = {"other": _FailingSibling()}
    connection.subscriptions = {}
    connection.handed_back = set()

    asyncio.run(connection.close())
    assert unbound == ["primary"]
    assert "primary" not in authority.events
    assert connection._siblings == {}


def test_websocket_close_with_nothing_to_detach_never_suspends(monkeypatch):
    """An empty connection tears down in one step, as before the owner scope moved off the loop:
    with no await, a cancel delivered to the socket's teardown cannot land inside close()."""
    from types import SimpleNamespace

    from gateway import session_local_migration
    from gateway.session_controls import AuthorityConnection

    unbound: list[str] = []
    monkeypatch.setattr(session_local_migration, "unbind_native_transport",
                        lambda _authority, actor: unbound.append(actor.transport_id))
    authority = SimpleNamespace(sessions={}, events={"empty": object()})
    connection = object.__new__(AuthorityConnection)
    connection.authority = authority
    connection.actor = SimpleNamespace(transport_id="empty")
    connection._siblings = {}
    connection.subscriptions = {}
    connection.handed_back = set()

    with pytest.raises(StopIteration):
        connection.close().send(None)
    assert unbound == ["empty"]
    assert "empty" not in authority.events
