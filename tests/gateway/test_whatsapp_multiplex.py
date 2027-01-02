"""Profile-local WhatsApp credentials and non-destructive secondary startup."""
import socket
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.run import _platform_has_bot_credential, _profile_runtime_scope
from plugins.platforms.whatsapp.adapter import WhatsAppAdapter


def test_credentials_follow_profile_home(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for home in (a, b):
        (home / "platforms/whatsapp/session").mkdir(parents=True)
    (a / "platforms/whatsapp/session/creds.json").write_text("{}")
    for home, expected in ((a, True), (b, False), (a, True)):
        with _profile_runtime_scope(home, hydrate_secrets=False):
            assert _platform_has_bot_credential(Platform.WHATSAPP, PlatformConfig()) is expected
            overridden = PlatformConfig(extra={"session_path": str(a / "platforms/whatsapp/session")})
            assert _platform_has_bot_credential(Platform.WHATSAPP, overridden)
    from gateway.status import write_runtime_status
    from hermes_cli import gateway_multiplex_served as served
    from unittest.mock import patch
    write_runtime_status(platform="work:whatsapp", platform_state="disabled",
                         error_code="whatsapp_unpaired", error_message="pair it: hermes -p work whatsapp")
    with patch.object(served, "live_default_gateway_pid", return_value=os.getpid()):
        assert served.served_profile_unserved_platforms("work") == {
            "whatsapp": "pair it: hermes -p work whatsapp"}


@pytest.mark.asyncio
async def test_secondary_ports_and_foreign_listener(tmp_path, monkeypatch):
    import plugins.platforms.whatsapp.adapter as module
    adapters = []
    listener = socket.socket()
    monkeypatch.setattr(module, "find_node_executable", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(module, "_write_bridge_pidfile", lambda *a: None)
    for name in ("a", "b"):
        home = tmp_path / name
        home.mkdir()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            adapter = WhatsAppAdapter(PlatformConfig())
        adapter._hermes_profile_name = name
        adapter._runtime_status_platform_key = f"{name}:whatsapp"
        monkeypatch.setattr(adapter, "_preflight", lambda: False)
        await adapter.connect()
        adapters.append(adapter)
        if name == "a":
            listener.bind(("127.0.0.1", adapter._bridge_port))
            listener.listen()
    assert 3001 <= adapters[0]._bridge_port <= 3999
    # Reserve the first profile's actual listener before the next startup.
    with listener:
        with _profile_runtime_scope(tmp_path / "b", hydrate_secrets=False):
            explicit = WhatsAppAdapter(PlatformConfig(extra={"bridge_port": adapters[0]._bridge_port}))
        explicit._hermes_profile_name = "b"
        explicit._runtime_status_platform_key = "b:whatsapp"
        monkeypatch.setattr(explicit, "_preflight", lambda: True)
        probe = AsyncMock(side_effect=AssertionError("must not probe foreign bridge"))
        monkeypatch.setattr(explicit, "_probe_bridge_health", probe)
        def no_kill(*args):
            raise AssertionError("must not kill foreign bridge")
        monkeypatch.setattr(module, "_kill_port_process", no_kill)
        monkeypatch.setattr(module, "_kill_stale_bridge_by_pidfile", no_kill)
        assert not await explicit.connect()
        assert explicit.has_fatal_error
        assert not explicit.fatal_error_retryable
        assert str(explicit._bridge_port) in explicit.fatal_error_message
        assert "platforms.whatsapp.extra.bridge_port" in explicit.fatal_error_message
        probe.assert_not_called()
        await explicit.disconnect()
    assert adapters[0]._bridge_port != adapters[1]._bridge_port
    for name, adapter in zip(("a", "b"), adapters):
        assert int((tmp_path / name / "platforms/whatsapp/bridge_port").read_text()) == adapter._bridge_port
        with _profile_runtime_scope(tmp_path / name, hydrate_secrets=False):
            restart = WhatsAppAdapter(PlatformConfig())
        restart._runtime_status_platform_key = f"{name}:whatsapp"
        monkeypatch.setattr(restart, "_preflight", lambda: False)
        await restart.connect()
        assert restart._bridge_port == adapter._bridge_port


def _hold_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    return sock, sock.getsockname()[1]


@pytest.mark.platforms("posix")  # POSIX TIME-WAIT bind semantics
def test_time_wait_leftovers_are_not_a_foreign_listener(tmp_path):
    """Real kernel TIME-WAIT, no mocks: the stopped bridge closed its accepted connection first, so
    the port carries a TIME-WAIT entry and no listener. The ownership check must call it free (#139425),
    while a real listener on the same port still fails closed."""
    from plugins.platforms.whatsapp.bridge_ownership import check_secondary_ownership, port_is_free
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port))
    accepted, _ = listener.accept()
    accepted.close()  # server side closes first -> TIME-WAIT lands on the bridge port
    client.recv(1)
    client.close()
    listener.close()
    session = tmp_path / "session"
    session.mkdir()
    assert port_is_free(port)
    assert check_secondary_ownership(session, port) == "free"
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen()
    with sock:
        assert not port_is_free(port)
        with pytest.raises(ValueError, match="does not own"):
            check_secondary_ownership(session, port)


def test_allocation_skips_ports_recorded_by_siblings(tmp_path):
    """A sibling whose bridge is down leaves its recorded port unbound; a new profile must not take it,
    or the sibling hits a non-retryable port conflict on its next start. A corrupt record names itself."""
    from plugins.platforms.whatsapp.bridge_ownership import port_is_free, secondary_bridge_port
    profiles = tmp_path / "profiles"
    sibling, fresh = profiles / "a", profiles / "b"
    recorded = next(p for p in range(3001, 4000) if port_is_free(p))
    (sibling / "platforms/whatsapp").mkdir(parents=True)
    (sibling / "platforms/whatsapp/bridge_port").write_text(str(recorded))
    fresh.mkdir()
    assert secondary_bridge_port(fresh, None) != recorded
    assert secondary_bridge_port(sibling, None) == recorded
    (fresh / "platforms/whatsapp/bridge_port").write_text("30o1")
    with pytest.raises(ValueError, match="delete it"):
        secondary_bridge_port(fresh, None)


def test_ownership_verdicts(tmp_path):
    """free: unbound port (a stale pidfile changes nothing, and nothing is signalled). ours: bound port
    and this profile's pidfile names a live process by pid + kernel start time. Anything else bound
    is a fatal, so a secondary never probes or signals another profile's bridge."""
    from gateway import status
    from plugins.platforms.whatsapp.adapter import _write_bridge_pidfile
    from plugins.platforms.whatsapp.bridge_ownership import check_secondary_ownership
    session = tmp_path / "session"
    session.mkdir()
    (session / "bridge.pid").write_text(str(os.getpid()))  # legacy, no start time
    sock, port = _hold_port()
    with sock:
        with pytest.raises(ValueError, match="does not own"):
            check_secondary_ownership(session, port)  # bound, pidfile unverifiable: fail closed
        _write_bridge_pidfile(session, os.getpid(), port)    # pid + start time + port of a live process
        assert check_secondary_ownership(session, port) == "ours"
        _write_bridge_pidfile(session, os.getpid(), port + 1)
        with pytest.raises(ValueError, match="does not own"):
            check_secondary_ownership(session, port)  # live recorded bridge, but spawned on another port
        _write_bridge_pidfile(session, os.getpid())
        with pytest.raises(ValueError, match="does not own"):
            check_secondary_ownership(session, port)  # pre-port pidfile: endpoint unproven, fail closed
        (session / "bridge.pid").write_text(
            f"{os.getpid()}\n{status.get_process_start_time(os.getpid()) + 1}\n{port}\n")
        with pytest.raises(ValueError, match="does not own"):
            check_secondary_ownership(session, port)  # recycled pid: fingerprint mismatch
    assert check_secondary_ownership(session, port) == "free"  # unbound now, pidfile irrelevant
    assert (session / "bridge.pid").exists()  # nothing was signalled or unlinked


@pytest.mark.asyncio
async def test_secondary_adopts_its_own_orphaned_bridge(tmp_path, monkeypatch):
    """Gateway crash, bridge child survives on the recorded port: the restart adopts it when healthy
    instead of dying with a port conflict. Only the identity-checked pidfile path may reap it."""
    import plugins.platforms.whatsapp.adapter as module
    from plugins.platforms.whatsapp.adapter import _write_bridge_pidfile
    monkeypatch.setattr(module, "find_node_executable", lambda name: f"/usr/bin/{name}")
    home = tmp_path / "c"
    home.mkdir()
    with _profile_runtime_scope(home, hydrate_secrets=False):
        adapter = WhatsAppAdapter(PlatformConfig())
    adapter._runtime_status_platform_key = "c:whatsapp"
    monkeypatch.setattr(adapter, "_preflight", lambda: True)
    monkeypatch.setattr(adapter, "_ensure_bridge_deps", lambda path: True)
    sock, port = _hold_port()
    (home / "platforms/whatsapp").mkdir(parents=True)
    (home / "platforms/whatsapp/bridge_port").write_text(str(port))
    adapter._session_path.mkdir(parents=True, exist_ok=True)
    _write_bridge_pidfile(adapter._session_path, os.getpid(), port)
    reuse = AsyncMock(return_value=True)
    monkeypatch.setattr(adapter, "_reuse_running_bridge", reuse)
    def no_port_kill(*args):
        raise AssertionError("a secondary never clears a port by scan")
    monkeypatch.setattr(module, "_kill_port_process", no_port_kill)
    with sock:
        assert await adapter.connect()
    reuse.assert_awaited_once()
    assert not adapter.has_fatal_error
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_live_old_bridge_does_not_authorize_a_different_port(tmp_path, monkeypatch):
    """Crash leaves this profile's bridge alive on its old port; the operator then points bridge_port at a
    port another listener holds. The live pidfile must not make that foreign endpoint "ours"."""
    import plugins.platforms.whatsapp.adapter as module
    from plugins.platforms.whatsapp.adapter import _write_bridge_pidfile
    monkeypatch.setattr(module, "find_node_executable", lambda name: f"/usr/bin/{name}")
    old_sock, old_port = _hold_port()
    foreign_sock, foreign_port = _hold_port()
    home = tmp_path / "d"
    home.mkdir()
    with _profile_runtime_scope(home, hydrate_secrets=False):
        adapter = WhatsAppAdapter(PlatformConfig(extra={"bridge_port": foreign_port}))
    adapter._runtime_status_platform_key = "d:whatsapp"
    monkeypatch.setattr(adapter, "_preflight", lambda: True)
    adapter._session_path.mkdir(parents=True, exist_ok=True)
    _write_bridge_pidfile(adapter._session_path, os.getpid(), old_port)
    reuse = AsyncMock(side_effect=AssertionError("must not probe or adopt a foreign endpoint"))
    monkeypatch.setattr(adapter, "_reuse_running_bridge", reuse)
    def no_kill(*args):
        raise AssertionError("must not signal anything")
    monkeypatch.setattr(module, "_kill_port_process", no_kill)
    monkeypatch.setattr(module, "_kill_stale_bridge_by_pidfile", no_kill)
    with old_sock, foreign_sock:
        assert not await adapter.connect()
    assert adapter.has_fatal_error and not adapter.fatal_error_retryable
    assert str(foreign_port) in adapter.fatal_error_message
    reuse.assert_not_called()
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_launch_startup_and_standalone_send_agree_after_role_change(tmp_path, monkeypatch):
    """A profile that recorded a port as a secondary and later launches its own gateway starts its bridge
    on the port `whatsapp send` resolves, instead of 3000 while sends go to the abandoned record."""
    import plugins.platforms.whatsapp.adapter as module
    from plugins.platforms.whatsapp.bridge_ownership import secondary_bridge_port, standalone_bridge_port
    monkeypatch.setattr(module, "find_node_executable", lambda name: f"/usr/bin/{name}")
    home = tmp_path / "profiles" / "e"
    home.mkdir(parents=True)
    recorded = secondary_bridge_port(home, None)
    with _profile_runtime_scope(home, hydrate_secrets=False):
        launch = WhatsAppAdapter(PlatformConfig())
    monkeypatch.setattr(launch, "_preflight", lambda: False)  # stop before any bridge work
    await launch.connect()
    assert launch._bridge_port == recorded == standalone_bridge_port(home, None)
    fresh = tmp_path / "profiles" / "f"
    fresh.mkdir()
    with _profile_runtime_scope(fresh, hydrate_secrets=False):
        default_like = WhatsAppAdapter(PlatformConfig())
    monkeypatch.setattr(default_like, "_preflight", lambda: False)
    await default_like.connect()
    assert default_like._bridge_port == 3000 == standalone_bridge_port(fresh, None)  # no record: unchanged


@pytest.mark.parametrize("move", ("delete", "rename"))
def test_secondary_bridge_port_refuses_a_deleted_or_renamed_profile_home(tmp_path, monkeypatch, move):
    """A late port allocation for a dead secondary fails instead of recreating it (#155595 U3)."""
    from plugins.platforms.whatsapp.bridge_ownership import secondary_bridge_port
    from tests.fixtures.dead_profile_home import dead_named_home

    home = dead_named_home(tmp_path, move)
    with pytest.raises(FileNotFoundError, match="Named profile home does not exist"):
        secondary_bridge_port(home, None)
    assert not home.exists()


@pytest.mark.asyncio
async def test_ensure_bridge_deps_runs_off_the_event_loop(tmp_path, monkeypatch):
    """WhatsApp bridge dependency install runs off the loop so sibling connects in a wave do not time out."""
    import threading
    import plugins.platforms.whatsapp.adapter as module

    monkeypatch.setattr(module, "find_node_executable", lambda name: f"/usr/bin/{name}")
    home = tmp_path / "wa-offloop"
    home.mkdir()
    with _profile_runtime_scope(home, hydrate_secrets=False):
        adapter = WhatsAppAdapter(PlatformConfig())
    monkeypatch.setattr(adapter, "_preflight", lambda: True)
    main_thread = threading.current_thread()
    seen: list[threading.Thread] = []

    def fake_ensure_deps(_bridge_dir):
        seen.append(threading.current_thread())
        return False

    monkeypatch.setattr(adapter, "_ensure_bridge_deps", fake_ensure_deps)
    assert await adapter.connect() is False
    assert len(seen) == 1
    assert seen[0] is not main_thread


def test_concurrent_bridge_workers_install_once(tmp_path, monkeypatch):
    """A timed-out connect leaves its install worker running when the next profile starts."""
    import plugins.platforms.whatsapp.adapter as module

    (tmp_path / "package.json").write_text("{}")
    (tmp_path / "package-lock.json").write_text("{}")
    first, second = (WhatsAppAdapter(PlatformConfig()) for _ in range(2))
    installing, second_reached = Event(), Event()
    installs = []
    lock = module._bridge_token_lock

    def observe_lock(path):
        if installing.is_set():
            second_reached.set()
        return lock(path)

    def install(argv, **kwargs):
        installs.append(argv)
        if installing.is_set():  # Without serialization the second worker reaches npm instead.
            second_reached.set()
        installing.set()
        assert second_reached.wait(5)
        (tmp_path / "node_modules").mkdir(exist_ok=True)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(module, "_bridge_token_lock", observe_lock)
    monkeypatch.setattr("pm.lazy_installs_allowed", lambda: True)
    monkeypatch.setattr("pm.npm_command", lambda: ("npm", {}))
    monkeypatch.setattr(subprocess, "run", install)
    with ThreadPoolExecutor(max_workers=2) as pool:
        worker = pool.submit(first._ensure_bridge_deps, tmp_path)
        assert installing.wait(5)
        assert second._ensure_bridge_deps(tmp_path) is True
        assert worker.result(timeout=5) is True
    assert len(installs) == 1


@pytest.mark.parametrize("failure, current", [("open", True), ("open", False), ("acquire", True), ("acquire", False)])
def test_bridge_lock_failure_never_installs_unlocked(tmp_path, monkeypatch, failure, current):
    from gateway.platforms.whatsapp_common import record_whatsapp_bridge_dependency_fingerprint
    import plugins.platforms.whatsapp.adapter as module

    adapter = WhatsAppAdapter(PlatformConfig())
    package = tmp_path / "package.json"
    package.write_text("{}")
    (tmp_path / "package-lock.json").write_text("{}")
    modules = tmp_path / "node_modules"
    modules.mkdir()
    if current:
        assert record_whatsapp_bridge_dependency_fingerprint(tmp_path)
    lock_path = tmp_path / ".hermes-npm-install.lock"
    if failure == "open":
        lock_path.mkdir()  # Cannot open as a file, even though its parent is writable.
    else:
        def busy(_lock):
            raise OSError("lock busy")

        monkeypatch.setattr(module, "_bridge_token_lock", busy)
    monkeypatch.setattr("pm.lazy_installs_allowed", lambda: True)
    monkeypatch.setattr("pm.npm_command", lambda: pytest.fail("must not install unlocked"))

    ready = adapter._ensure_bridge_deps(tmp_path)
    assert ready is (current and failure == "open")
    if not ready:
        assert adapter.has_fatal_error and adapter.fatal_error_retryable is (failure == "acquire")
        assert ("lock busy" if failure == "acquire" else lock_path.name) in adapter.fatal_error_message
