"""Tests for the gateway control socket (#92091 migration step 1)."""

import asyncio
import errno
import json
import socket
import sys
from pathlib import Path

import pytest

from gateway.control_socket import (
    CONTROL_PROTOCOL_VERSION,
    GatewayControlServer,
    identify_gateway,
    query_gateway_control,
    query_gateway_control_checked,
    resolve_client_socket_path,
    resolve_server_socket_path,
    windows_pipe_name,
)

pytestmark = pytest.mark.platforms("posix")  # Unix-socket transport; the named-pipe half is covered on the wine2e lane


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    d = tmp_path / "home" / ".hermes"
    d.mkdir(parents=True)
    return d


def _serve(home: Path, handlers=None):
    """Context helper: start a server in a fresh loop, yield inside coro."""
    return GatewayControlServer(home, verb_handlers=handlers)


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def test_short_home_binds_in_home(tmp_path: Path):
    # A home short enough for sun_path binds in-home with no pointer.
    # tmp_path can exceed the limit on CI runners, so build one in the
    # system temp root directly.
    import tempfile

    try:
        short_root = Path(tempfile.mkdtemp(prefix="hgw-", dir="/tmp"))
    except OSError:
        pytest.skip("/tmp not writable on this host")
    try:
        short_home = short_root / ".hermes"
        short_home.mkdir()
        assert len(str(short_home / "gateway.sock").encode()) <= 100
        bind, pointer = resolve_server_socket_path(short_home)
        assert bind == short_home / "gateway.sock"
        assert pointer is None
    finally:
        import shutil

        shutil.rmtree(short_root, ignore_errors=True)


def test_long_home_uses_pointer_fallback(tmp_path: Path):
    deep = tmp_path / ("x" * 120) / ".hermes"
    deep.mkdir(parents=True)
    bind, pointer = resolve_server_socket_path(deep)
    assert bind != deep / "gateway.sock"
    assert len(str(bind).encode()) <= 100
    assert pointer == deep / "gateway.sock.path"


def test_client_resolution_prefers_direct_then_pointer(home: Path, tmp_path: Path):
    assert resolve_client_socket_path(home) is None
    # pointer file to an existing socket-ish file
    target = tmp_path / "elsewhere.sock"
    target.touch()
    (home / "gateway.sock.path").write_text(str(target), encoding="utf-8")
    assert resolve_client_socket_path(home) == target
    # A private direct file wins over the pointer.
    direct = home / "gateway.sock"
    direct.touch(mode=0o600)
    assert resolve_client_socket_path(home) == direct


def test_windows_pipe_name_is_stable_and_home_scoped(tmp_path: Path):
    a = windows_pipe_name(tmp_path / "a")
    b = windows_pipe_name(tmp_path / "b")
    assert a.startswith(r"\\.\pipe\hermes-gateway-")
    assert a != b
    assert a == windows_pipe_name(tmp_path / "a")


# ---------------------------------------------------------------------------
# Server lifecycle + verbs (real sockets, real event loop)
# ---------------------------------------------------------------------------

def test_server_answers_identify_and_status(home: Path):
    async def scenario():
        server = GatewayControlServer(
            home,
            verb_handlers={
                "identify": lambda: {"pid": 4242, "code_sha": "abc123", "protocol": 1},
                "status": lambda: {"gateway_state": "running"},
            },
        )
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            ident = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "identify")
            )
            status = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "status")
            )
            return ident, status
        finally:
            await server.stop()

    ident, status = _run(scenario())
    assert ident == {"pid": 4242, "code_sha": "abc123", "protocol": 1}
    assert status == {"gateway_state": "running"}


def test_identify_answers_from_identity_resolved_before_accepting(home: Path, monkeypatch):
    """A fresh process's first ``identify`` must not pay the code-identity git walk inside the
    client's deadline: the listener warms it before it accepts (a loaded Windows runner
    stretched that walk past the 5 s identify budget)."""
    from hermes_cli import version_info

    resolved = []

    def _resolve_once():
        resolved.append(True)
        return version_info.VersionInfo("1.2.3", "1.2.3", 0, "f" * 40, "main", "git")

    monkeypatch.setattr(version_info, "_cached_version_info", None)
    monkeypatch.setattr(version_info, "_stamp_or_none", _resolve_once)

    async def scenario():
        server = GatewayControlServer(home)
        assert await server.start()
        try:
            resolved_at_start = len(resolved)
            ident = await asyncio.get_running_loop().run_in_executor(None, lambda: identify_gateway(home))
            return resolved_at_start, ident
        finally:
            await server.stop()

    resolved_at_start, ident = _run(scenario())
    assert resolved_at_start == 1
    assert ident is not None and ident["code_sha"] == "f" * 40
    assert len(resolved) == 1


def test_process_record_is_built_before_the_listener_opens(home: Path, monkeypatch):
    """The first psutil process probe (``_build_pid_record``) is the other cold cost of a fresh
    ``identify``: the listener builds it before it opens, so no client's deadline pays it."""
    from gateway import control_socket, status

    order = []
    real_record = status._build_pid_record
    real_open = control_socket.GatewayControlServer._start_windows if sys.platform == "win32" \
        else control_socket.GatewayControlServer._start_posix

    def _record():
        order.append("pid_record")
        return real_record()

    async def _open(self):
        order.append("listener")
        return await real_open(self)

    monkeypatch.setattr(status, "_build_pid_record", _record)
    monkeypatch.setattr(control_socket.GatewayControlServer,
                        "_start_windows" if sys.platform == "win32" else "_start_posix", _open)

    async def scenario():
        server = GatewayControlServer(home)
        assert await server.start()
        await server.stop()

    _run(scenario())
    assert order[:2] == ["pid_record", "listener"], order


def test_unknown_verb_and_malformed_request(home: Path):
    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={"identify": lambda: {"pid": 1}}
        )
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            unknown = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "restart")
            )

            def raw_garbage():
                path = resolve_client_socket_path(home)
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(2)
                    s.connect(str(path))
                    s.sendall(b"this is not json\n")
                    return s.recv(65536)

            garbage_reply = await loop.run_in_executor(None, raw_garbage)
            return unknown, garbage_reply
        finally:
            await server.stop()

    unknown, garbage_reply = _run(scenario())
    # unknown verb → ok:false → client returns None (fallback signal)
    assert unknown is None
    payload = json.loads(garbage_reply.decode())
    assert payload["ok"] is False
    assert payload["protocol"] == CONTROL_PROTOCOL_VERSION


def test_verb_handler_receives_params(home: Path):
    """A handler declaring a ``params`` argument is called with the request's params dict; a bare
    handler is still called with no args (backward compat for identify/status/rescan)."""
    received = {}

    def with_params(params):
        received.update(params)
        return {"echo": params}

    def bare():
        return {"ok": 1}

    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={"with-params": with_params, "bare": bare})
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            got = await loop.run_in_executor(
                None, lambda: query_gateway_control(
                    home, "with-params", params={"old": "a", "new": "b"}))
            bare_ok = await loop.run_in_executor(
                None, lambda: query_gateway_control(home, "bare"))
            return got, bare_ok
        finally:
            await server.stop()

    got, bare_ok = _run(scenario())
    assert got == {"echo": {"old": "a", "new": "b"}}
    assert received == {"old": "a", "new": "b"}
    assert bare_ok == {"ok": 1}


def test_stop_removes_socket_and_pointer(home: Path):
    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={"identify": lambda: {"pid": 1}}
        )
        assert await server.start()
        bind, _ = resolve_server_socket_path(home)
        assert bind.exists()
        await server.stop()
        return bind

    bind = _run(scenario())
    assert not bind.exists()
    assert resolve_client_socket_path(home) is None
    # queries after stop cleanly return None
    assert query_gateway_control(home, "identify") is None


def test_stale_socket_file_is_replaced_on_bind(home: Path):
    # Plant the stale file at wherever the server will actually bind
    # (in-home OR the temp-dir fallback, depending on path length).
    bind, _ = resolve_server_socket_path(home)
    bind.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    bind.touch()  # crashed predecessor's leftover

    async def scenario():
        server = GatewayControlServer(
            home, verb_handlers={"identify": lambda: {"pid": 7}}
        )
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: identify_gateway(home))
        finally:
            await server.stop()

    assert _run(scenario()) == {"pid": 7}


@pytest.fixture()
def short_home():
    """A home short enough that the server binds IN-HOME (no pointer fallback).

    pytest's tmp_path can exceed sun_path on macOS/CI, in which case the
    server already uses the temp-dir fallback and an in-home bind refusal can
    never be exercised — so build the home directly under /tmp, like
    test_short_home_binds_in_home does.
    """
    import shutil
    import tempfile
    try:
        root = Path(tempfile.mkdtemp(prefix="hgw-", dir="/tmp"))
    except OSError:
        pytest.skip("/tmp not writable on this host")
    home = root / ".hermes"
    home.mkdir()
    if resolve_server_socket_path(home)[1] is not None:
        shutil.rmtree(root, ignore_errors=True)
        pytest.skip("even /tmp yields a too-long socket path here")
    try:
        yield home
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _refusing_start_unix_server(monkeypatch, *, refuse_under: Path, err: int):
    """start_unix_server that refuses paths under ``refuse_under`` with ``err``
    and otherwise delegates — the behaviour of a Docker Desktop bind mount."""
    real = asyncio.start_unix_server
    attempts: list[str] = []

    async def fake(client_connected_cb, path=None, **kwargs):
        attempts.append(str(path))
        if Path(path).is_relative_to(refuse_under):
            raise OSError(err, "Operation not supported" if err == errno.EOPNOTSUPP else "refused")
        return await real(client_connected_cb, path=path, **kwargs)

    monkeypatch.setattr(asyncio, "start_unix_server", fake)
    return attempts


def test_home_refusing_sockets_listens_on_private_fallback_both_clients_reach(short_home: Path, monkeypatch):
    """Docker Desktop bind mount (#123761): the in-home path refuses the socket and a socket inode an
    earlier container left there cannot even be stat'ed. The listener moves to the private temp-dir
    socket + 0600 pointer, and both the authenticated discovery client and the legacy client reach it."""
    import os
    import stat

    from hermes_cli.gateway_runtime_discovery import query_identify

    home = short_home.resolve()  # the server resolves its home; macOS /tmp is a symlink to /private/tmp
    home.chmod(0o700)
    stale = home / "gateway.sock"
    attempts = _refusing_start_unix_server(monkeypatch, refuse_under=home, err=errno.EOPNOTSUPP)
    for name in ("lstat", "stat"):
        real = getattr(os, name)

        def unstatable(path, *a, _real=real, **k):
            if os.fspath(path) == str(stale):
                raise OSError(errno.EOPNOTSUPP, "Operation not supported", str(stale))
            return _real(path, *a, **k)

        monkeypatch.setattr(os, name, unstatable)

    async def scenario():
        server = GatewayControlServer(home, verb_handlers={"identify": lambda: {"pid": 11}})
        assert await server.start()
        try:
            pointer = home / "gateway.sock.path"
            target = Path(pointer.read_text(encoding="utf-8-sig"))
            assert server._bind_path == target and target.name == "control.sock"
            assert stat.S_IMODE(pointer.lstat().st_mode) == 0o600
            assert stat.S_IMODE(target.parent.lstat().st_mode) == 0o700
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: (query_identify(home, timeout=3), identify_gateway(home)))
        finally:
            await server.stop()

    assert _run(scenario()) == ({"pid": 11}, {"pid": 11})
    assert attempts[-1].endswith("/control.sock")  # the in-home attempt, if made, was refused
    assert not (home / "gateway.sock.path").exists()


@pytest.mark.parametrize("live", [True, False])
def test_unstatable_socket_in_home_is_replaced_only_when_stale(short_home: Path, monkeypatch, live):
    """Docker Desktop bind mount (#167097): a socket left by a killed container cannot be stat'ed,
    yet bind() hits EADDRINUSE and unlink() removes it. A live sibling must keep failing loudly."""
    import os

    home = short_home.resolve()  # match the server's resolved home (macOS /tmp -> /private/tmp)
    path = str(home / "gateway.sock")
    left = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    left.bind(path)
    if live:
        left.listen()
    else:
        left.close()
    hidden = [True]
    for name in ("lstat", "stat"):
        def unstatable(p, *a, _real=getattr(os, name), **k):
            if hidden[0] and os.fspath(p) == path:
                raise FileNotFoundError(errno.ENOENT, "No such file or directory", path)
            return _real(p, *a, **k)
        monkeypatch.setattr(os, name, unstatable)

    def unlink(p, *a, _real=os.unlink, **k):
        hidden[0] = hidden[0] and os.fspath(p) != path
        return _real(p, *a, **k)
    monkeypatch.setattr(os, "unlink", unlink)

    async def scenario():
        server = GatewayControlServer(home, verb_handlers={"identify": lambda: {"pid": 13}})
        if not await server.start():
            return None
        try:
            return await asyncio.get_running_loop().run_in_executor(None, lambda: identify_gateway(home))
        finally:
            await server.stop()

    try:
        assert _run(scenario()) == (None if live else {"pid": 13})
        assert hidden[0] is live  # the live listener's socket is never unlinked
    finally:
        left.close()
    assert not (home / "gateway.sock.path").exists()


def test_home_answering_eperm_listens_on_private_fallback(short_home: Path, monkeypatch):
    """sshfs (colima) and podman machine virtiofs (#144696): bind() on the in-home path fails with
    EPERM, and a leftover socket inode can be unstatable the same way as on Docker Desktop virtiofs.
    Bootstrap treats a missing listener as fatal, so the server must move to the private temp-dir
    socket + 0600 pointer, and both discovery clients must reach it."""
    import os
    import stat

    from hermes_cli.gateway_runtime_discovery import query_identify

    home = short_home.resolve()  # the server resolves its home; macOS /tmp is a symlink to /private/tmp
    home.chmod(0o700)
    stale = home / "gateway.sock"
    attempts = _refusing_start_unix_server(monkeypatch, refuse_under=home, err=errno.EPERM)
    for name in ("lstat", "stat"):
        real = getattr(os, name)

        def unstatable(path, *a, _real=real, **k):
            if os.fspath(path) == str(stale):
                raise OSError(errno.EPERM, "Operation not permitted", str(stale))
            return _real(path, *a, **k)

        monkeypatch.setattr(os, name, unstatable)

    async def scenario():
        server = GatewayControlServer(home, verb_handlers={"identify": lambda: {"pid": 12}})
        assert await server.start()
        try:
            pointer = home / "gateway.sock.path"
            target = Path(pointer.read_text(encoding="utf-8-sig"))
            assert server._bind_path == target and target.name == "control.sock"
            assert stat.S_IMODE(pointer.lstat().st_mode) == 0o600
            assert stat.S_IMODE(target.parent.lstat().st_mode) == 0o700
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: (query_identify(home, timeout=3), identify_gateway(home)))
        finally:
            await server.stop()

    assert _run(scenario()) == ({"pid": 12}, {"pid": 12})
    assert attempts[-1].endswith("/control.sock")  # the in-home attempt, if made, was refused
    assert not (home / "gateway.sock.path").exists()


def test_socket_owned_by_another_user_does_not_fall_back(short_home: Path, monkeypatch, caplog):
    # The ownership refusal is a PermissionError without an errno: a foreign inode at the socket
    # name is a collision to report, not a filesystem that cannot hold sockets. EPERM on bind()
    # must not turn that collision into a fallback.
    import logging
    import os

    home = short_home.resolve()
    (home / "gateway.sock").touch()
    attempts = _refusing_start_unix_server(monkeypatch, refuse_under=home, err=errno.EPERM)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(home).st_uid + 1)

    async def scenario():
        return await GatewayControlServer(home).start()

    with caplog.at_level(logging.WARNING, logger="gateway.control_socket"):
        assert _run(scenario()) is False
    assert attempts == []
    assert "belongs to another user" in caplog.text
    assert not (home / "gateway.sock.path").exists()


def test_long_home_end_to_end_via_pointer(tmp_path: Path):
    deep = tmp_path / ("p" * 120) / ".hermes"
    deep.mkdir(parents=True)

    async def scenario():
        server = GatewayControlServer(
            deep, verb_handlers={"identify": lambda: {"pid": 9}}
        )
        assert await server.start()
        try:
            assert (deep / "gateway.sock.path").is_file()
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: identify_gateway(deep))
        finally:
            await server.stop()

    assert _run(scenario()) == {"pid": 9}
    assert not (deep / "gateway.sock.path").exists()


def test_no_socket_returns_none_fast(home: Path):
    assert identify_gateway(home) is None
    assert query_gateway_control(home, "status") is None


def test_default_identify_payload_shape(home: Path, monkeypatch):
    """The real identify handler carries the fleet-consumer contract fields."""
    monkeypatch.setenv("HERMES_HOME", str(home))

    async def scenario():
        server = GatewayControlServer(home)  # default handlers
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, lambda: identify_gateway(home))
        finally:
            await server.stop()

    ident = _run(scenario())
    assert ident is not None
    assert ident["protocol"] == CONTROL_PROTOCOL_VERSION
    assert ident["pid"] == __import__("os").getpid()
    # contract keys exist even when values are None/absent-degradable
    for key in ("hermes_home", "supervisor", "kind", "start_time"):
        assert key in ident
    assert ident["supervisor"] in {
        "systemd",
        "launchd",
        "desktop",
        "external",
        "manual",
    }


# ---------------------------------------------------------------------------
# Consumer integration: fleet matrix + inventory prefer socket, fall back
# ---------------------------------------------------------------------------

def _fake_identity(pid: int, sha: str):
    return {
        "protocol": 1,
        "pid": pid,
        "code_sha": sha,
        "code_version": "9.9.9",
        "supervisor": "systemd",
        "kind": "hermes-gateway",
    }


def test_collect_fleet_versions_prefers_socket(tmp_path: Path, monkeypatch):
    import hermes_cli.update_receipt as ur

    home = tmp_path / ".hermes"
    home.mkdir()

    monkeypatch.setattr(
        "hermes_cli.version_info.get_code_identity",
        lambda refresh=False: {"sha": "HEADSHA", "version": "1.0"},
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_default_hermes_home", lambda: home
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_profiles_root", lambda: tmp_path / "no-profiles"
    )
    # stale state file that would report a WRONG pid — socket must win
    (home / "gateway_state.json").write_text(
        json.dumps({"pid": 1, "code_sha": "stalefile", "kind": "hermes-gateway"})
    )
    monkeypatch.setattr(
        "gateway.control_socket.identify_gateway",
        lambda h, **kw: _fake_identity(31337, "HEADSHA"),
    )

    fleet = ur.collect_fleet_versions()
    assert len(fleet) == 1
    entry = fleet[0]
    assert entry["pid"] == 31337
    assert entry["state"] == "current"
    assert entry["source"] == "socket"


def test_collect_fleet_versions_falls_back_to_state_file(tmp_path: Path, monkeypatch):
    """Without a socket answer the state file is a fallback claim, not an identity.

    A live PID that is not the home's verified gateway (here: this pytest
    process wrote the record) stays visible as ``unknown`` with no
    self-reported sha; only the verified gateway PID is classified
    ``current``/``stale`` from the file (#110420).
    """
    import os

    import hermes_cli.update_receipt as ur

    home = tmp_path / ".hermes"
    home.mkdir()

    monkeypatch.setattr(
        "hermes_cli.version_info.get_code_identity",
        lambda refresh=False: {"sha": "HEADSHA", "version": "1.0"},
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_default_hermes_home", lambda: home
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_profiles_root", lambda: tmp_path / "no-profiles"
    )
    monkeypatch.setattr(
        "gateway.control_socket.identify_gateway", lambda h, **kw: None
    )
    (home / "gateway_state.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),  # a live pid so _pid_exists passes
                "code_sha": "OLDSHA",
                "kind": "hermes-gateway",
            }
        )
    )

    fleet = ur.collect_fleet_versions()
    assert len(fleet) == 1
    assert fleet[0]["pid"] == os.getpid()
    assert fleet[0]["state"] == "unknown"
    assert fleet[0]["code_sha"] is None
    assert "source" not in fleet[0]

    # Same file, but the profile's identity resolver verifies this PID as the
    # gateway: the fallback may now classify from the stamped sha.
    monkeypatch.setattr(
        "gateway.status.live_gateway_pid_for_home", lambda h: os.getpid()
    )
    fleet = ur.collect_fleet_versions()
    assert len(fleet) == 1
    assert fleet[0]["state"] == "stale"
    assert fleet[0]["code_sha"] == "OLDSHA"
    assert "source" not in fleet[0]


def test_runtime_inventory_dedupes_same_pid_across_homes(tmp_path: Path, monkeypatch):
    """One multiplex gateway answering identify for two profile homes must
    yield exactly ONE runtime record (reviewer point on #92447)."""
    import hermes_cli.update_inventory as ui

    home = tmp_path / ".hermes"
    home.mkdir()
    profiles_root = tmp_path / "profiles"
    (profiles_root / "coder").mkdir(parents=True)

    monkeypatch.setattr(
        "hermes_cli.profiles._get_default_hermes_home", lambda: home
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_profiles_root", lambda: profiles_root
    )
    monkeypatch.setattr(
        "hermes_cli.gateway._get_service_pids", lambda all_profiles=False: set()
    )
    monkeypatch.setattr(
        "hermes_cli.gateway.find_profile_gateway_processes", list
    )
    monkeypatch.setattr(
        "gateway.control_socket.identify_gateway",
        lambda h, **kw: _fake_identity(777, "SHA777"),
    )

    plan = ui.collect_runtime_inventory()
    gws = [r for r in plan.runtimes if r.kind == "gateway"]
    assert len(gws) == 1, [r.__dict__ for r in gws]
    assert gws[0].pid == 777


def test_runtime_inventory_prefers_socket_supervisor(tmp_path: Path, monkeypatch):
    import hermes_cli.update_inventory as ui

    home = tmp_path / ".hermes"
    home.mkdir()

    monkeypatch.setattr(
        "hermes_cli.profiles._get_default_hermes_home", lambda: home
    )
    monkeypatch.setattr(
        "hermes_cli.profiles._get_profiles_root", lambda: tmp_path / "no-profiles"
    )
    monkeypatch.setattr(
        "hermes_cli.gateway._get_service_pids", lambda all_profiles=False: set()
    )
    monkeypatch.setattr(
        "hermes_cli.gateway.find_profile_gateway_processes", list
    )
    monkeypatch.setattr(
        "gateway.control_socket.identify_gateway",
        lambda h, **kw: _fake_identity(555, "SHA555"),
    )

    plan = ui.collect_runtime_inventory()
    gws = [r for r in plan.runtimes if r.kind == "gateway"]
    assert len(gws) == 1
    assert gws[0].pid == 555
    # supervisor comes from the gateway's own declaration, not a PID scan
    assert gws[0].supervisor == "systemd"
    assert gws[0].code_sha == "SHA555"


def test_windows_pipe_query_is_bounded_when_the_peer_never_answers(home: Path, monkeypatch):
    """#132547: a pipe handle read cannot time out on its own; the query must still return None at its bound."""
    import threading
    import time

    from gateway import control_socket

    released = threading.Event()

    def _silent_native_client(_home, _request, _timeout):  # accepts the request, never answers
        released.wait(10)
        return b""

    monkeypatch.setattr("gateway.runtime_bootstrap_windows.query_runtime_control", _silent_native_client)
    start = time.monotonic()
    try:
        assert control_socket._query_windows_pipe(home, b"{}\n", 0.3) is None
        assert time.monotonic() - start < 2.0
    finally:
        released.set()


def test_query_gateway_control_checked_distinguishes_absent_stale_from_post_connect_timeout(home: Path):
    """Absent or stale sockets report ``reached=False`` (safe to start/retry); a live server that
    times out or replies ``ok: false`` reports ``reached=True`` (do not retry non-idempotent verbs)."""
    import threading

    # 1. Absent socket -> (None, False)
    assert query_gateway_control_checked(home, "identify", timeout=0.5) == (None, False)

    # 2. Stale (unlistening) Unix socket -> ConnectionRefusedError on connect -> (None, False)
    bind, pointer = resolve_server_socket_path(home)
    bind.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(bind))
    if pointer is not None:
        pointer.write_text(str(bind), encoding="utf-8")
    assert resolve_client_socket_path(home) == bind
    assert query_gateway_control_checked(home, "identify", timeout=0.5) == (None, False)

    release = threading.Event()
    calls = []

    def slow_handler():
        calls.append(1)
        release.wait(5)
        return {"done": True}

    async def scenario():
        server = GatewayControlServer(home, verb_handlers={"slow": slow_handler, "fast": lambda: {"ok": 1}})
        assert await server.start()
        try:
            loop = asyncio.get_running_loop()
            timed_out = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "slow", timeout=0.2)
            )
            unknown = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "no-such-verb", timeout=0.5)
            )
            ok = await loop.run_in_executor(
                None, lambda: query_gateway_control_checked(home, "fast", timeout=0.5)
            )
            return timed_out, unknown, ok
        finally:
            release.set()
            await server.stop()

    timed_out, unknown, ok = _run(scenario())
    assert len(calls) == 1
    assert timed_out == (None, True)
    assert unknown == (None, True)
    assert ok == ({"ok": 1}, True)


def test_query_windows_pipe_with_status_classifies_absent_vs_timeout(home: Path, monkeypatch):
    """Windows pipe helper treats absent/inaccessible pipe as ``reached=False`` and timeout/hang
    as ``reached=True``."""
    import threading

    from gateway import control_socket

    monkeypatch.setattr(
        "gateway.runtime_bootstrap_windows.query_runtime_control",
        lambda *_a: (_ for _ in ()).throw(FileNotFoundError("runtime control pipe absent")),
    )
    assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.5) == (None, False)

    monkeypatch.setattr(
        "gateway.runtime_bootstrap_windows.query_runtime_control",
        lambda *_a: (_ for _ in ()).throw(PermissionError("runtime control pipe inaccessible")),
    )
    assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.5) == (None, False)
    assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.5, require_absent_pipe=True) == (None, True)

    monkeypatch.setattr(
        "gateway.runtime_bootstrap_windows.query_runtime_control",
        lambda *_a: (_ for _ in ()).throw(TimeoutError("runtime control deadline exceeded")),
    )
    assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.5) == (None, True)

    released = threading.Event()
    monkeypatch.setattr(
        "gateway.runtime_bootstrap_windows.query_runtime_control",
        lambda *_a: (released.wait(10), b"")[1],
    )
    try:
        assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.2) == (None, True)
    finally:
        released.set()

    raw = b'{"ok":true,"result":{"pid":1}}\n'
    monkeypatch.setattr("gateway.runtime_bootstrap_windows.query_runtime_control", lambda *_a: raw)
    assert control_socket._query_windows_pipe_with_status(home, b"{}\n", 0.5) == (raw, True)
