"""Local stdio Unix-socket bridge: filesystem gate, bootstrap, and lease frames.

The parent listens only on an AF_UNIX socket under the Hermes home. These tests
speak that socket directly and do not import the design notes under docs.
"""

from __future__ import annotations

import base64
import contextvars
import gc
import hmac
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.todo_tool import TodoStore

_LINUX_ONLY = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Delegated MCP Unix-socket bridge is Linux-only",
)


SESSION_NAMES = (
    "memory",
    "session_context",
    "session_search",
    "delegate_task",
    "cronjob_manage",
    "todo_list",
    "tool_search",
    "tool_describe",
    "tool_call",
)


def _decode_secret(secret: str) -> bytes:
    pad = "=" * (-len(secret) % 4)
    return base64.urlsafe_b64decode(secret + pad)


class _Agent:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._todo_store = TodoStore()
        self._current_turn_id = None
        self._delegated_mcp_lease = None
        self.platform = None
        self._delegate_depth = 0
        self._persist_disabled = False
        self._cached_system_prompt = "system prompt only"


def _arm(agent: _Agent, turn_id: str):
    from agent.delegated_mcp_scope import issue_lease

    lease = issue_lease(agent, turn_id=turn_id, host_id="stdio")
    agent._delegated_mcp_lease = lease
    agent._current_turn_id = lease.turn_id
    return lease


def _shutdown(uds) -> None:
    for _ in range(8):
        try:
            uds.release_listener()
        except Exception:
            break
    children = getattr(uds, "_children", None)
    if isinstance(children, list):
        children.clear()
    client = getattr(uds, "_stdio_client_for_tests", None)
    close = getattr(client, "close", None)
    if callable(close):
        close()


_SHORT_TMP_ROOT = "/tmp" if Path("/tmp").is_dir() else None


@pytest.fixture
def bridge(_hermetic_environment, monkeypatch):
    import agent.transports.delegated_mcp_uds as uds
    from hermes_constants import (
        reset_hermes_home_key_cache,
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    for key in (
        "HERMES_DELEGATED_MCP_SOCKET",
        "HERMES_DELEGATED_MCP_BOOTSTRAP",
        "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE",
        "HERMES_DELEGATED_MCP_BOOTSTRAP_FD",
        "HERMES_DELEGATED_MCP_LEASE",
        "HERMES_TOOLS_TOKEN",
        "HERMES_KANBAN_TASK",
    ):
        os.environ.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="hmcp-", dir=_SHORT_TMP_ROOT) as short_dir:
        home = Path(short_dir)
        monkeypatch.setenv("HERMES_HOME", str(home))
        token = set_hermes_home_override(home)
        reset_hermes_home_key_cache()
        try:
            yield uds
        finally:
            _shutdown(uds)
            reset_hermes_home_override(token)
            reset_hermes_home_key_cache()


def _connect(uds, timeout: float = 2.0) -> socket.socket:
    path = str(uds.bridge_path())
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            uds._connect_unix_socket(sock, path)
            return sock
        except OSError as exc:
            last = exc
            sock.close()
            time.sleep(0.02)
    raise AssertionError(last)


def _read_frame(sock: socket.socket, buf: bytearray, timeout: float = 2.0):
    sock.settimeout(timeout)
    while b"\n" not in buf:
        try:
            chunk = sock.recv(65536)
        except TimeoutError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    line, _, rest = bytes(buf).partition(b"\n")
    buf.clear()
    buf.extend(rest)
    if not line:
        return _read_frame(sock, buf, timeout)
    return json.loads(line.decode())


def _send(sock: socket.socket, payload: dict) -> None:
    sock.sendall(json.dumps(payload).encode() + b"\n")


class _Raw:
    def __init__(self, uds, secret: str) -> None:
        self.sock = _connect(uds)
        self.buf = bytearray()
        self.lease = None
        _send(self.sock, {"type": "hello", "bootstrap": secret, "pid": os.getpid()})
        hello = _read_frame(self.sock, self.buf)
        if not isinstance(hello, dict) or hello.get("type") != "hello_ok":
            raise AssertionError(hello)
        self.hello = hello
        if isinstance(hello.get("lease"), str):
            self.lease = hello["lease"]

    def read(self, timeout: float = 2.0):
        return _read_frame(self.sock, self.buf, timeout)

    def call(self, name: str, arguments: dict, lease="memory", timeout: float = 2.0):
        token = self.lease if lease == "memory" else lease
        _send(
            self.sock,
            {
                "type": "tool_call",
                "id": "1",
                "name": name,
                "arguments": arguments,
                "lease": token,
            },
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self.read(max(0.1, deadline - time.monotonic()))
            if frame is None:
                return None
            if frame.get("type") == "lease_set" and isinstance(frame.get("lease"), str):
                self.lease = frame["lease"]
                continue
            if frame.get("type") == "lease_clear":
                continue
            return frame
        return None

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class _StatView:
    def __init__(self, st, **overrides) -> None:
        self._st = st
        self._overrides = overrides

    def __getattr__(self, name: str):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._st, name)


def _bridge_name(path) -> bool:
    name = os.path.basename(os.fsdecode(path))
    return name == "bridge.sock" or (name.startswith("bridge-") and name.endswith(".sock"))


def test_import_does_not_listen(bridge):
    assert not any(
        thread.name == "delegated-mcp-bridge" and thread.is_alive()
        for thread in threading.enumerate()
    )
    source = Path(bridge.__file__).read_text(encoding="utf-8")
    assert "delegated-mcp-tools/poc" not in source
    assert "127.0.0.1" not in source


@_LINUX_ONLY
def test_lstat_modes_and_owner(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    run = home / "run"
    run.mkdir()
    os.chmod(run, 0o755)
    chmod_calls = []
    real_chmod = os.chmod

    def _chmod(path, mode, *args, **kwargs):
        chmod_calls.append((os.fsdecode(path), mode, kwargs.get("dir_fd")))
        return real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", _chmod)
    families = []
    real_socket = socket.socket

    def _socket(*args, **kwargs):
        if args:
            families.append(args[0])
        return real_socket(*args, **kwargs)

    monkeypatch.setattr(socket, "socket", _socket)
    assert bridge.acquire_listener() is True
    bridge_dir = home / "run" / "delegated-mcp"
    dir_stat = os.lstat(bridge_dir)
    sock_stat = os.lstat(bridge.bridge_path())
    assert stat.S_ISDIR(dir_stat.st_mode)
    assert stat.S_IMODE(dir_stat.st_mode) == 0o700
    assert dir_stat.st_uid == os.geteuid()
    assert stat.S_ISSOCK(sock_stat.st_mode)
    assert stat.S_IMODE(sock_stat.st_mode) == 0o600
    assert sock_stat.st_uid == os.geteuid()
    assert stat.S_IMODE(os.lstat(run).st_mode) == 0o755
    assert bridge.bridge_path() == bridge_dir / f"bridge-{os.getpid()}.sock"
    assert Path.cwd() not in bridge.bridge_path().resolve().parents
    assert families == [socket.AF_UNIX]
    assert bridge._runtime.sock.family == socket.AF_UNIX
    # Directories are never chmod'd; only the bound socket pathname is tightened via dir_fd to 0o600.
    assert len(chmod_calls) == 1
    assert chmod_calls[0][0] == bridge.bridge_path().name
    assert chmod_calls[0][1] == 0o600
    assert chmod_calls[0][2] is not None


@_LINUX_ONLY
def test_symlink_dir_refused(bridge, monkeypatch, tmp_path):
    home = Path(os.environ["HERMES_HOME"])
    run = home / "run"
    run.mkdir()
    os.chmod(run, 0o755)
    real_dir = tmp_path / "elsewhere"
    real_dir.mkdir()
    link = run / "delegated-mcp"
    link.symlink_to(real_dir)
    unlinked = []
    real_unlink = os.unlink

    def _unlink(path, *args, **kwargs):
        unlinked.append(os.fsdecode(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", _unlink)
    assert bridge.acquire_listener() is False
    assert link.is_symlink()
    assert unlinked == []
    assert list(real_dir.iterdir()) == []
    assert not any(
        thread.name == "delegated-mcp-bridge" and thread.is_alive()
        for thread in threading.enumerate()
    )


@_LINUX_ONLY
def test_symlink_sock_refused(bridge, monkeypatch, tmp_path):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    target = tmp_path / "not-sock"
    target.write_text("leave-me", encoding="utf-8")
    link = bridge.bridge_path()
    link.symlink_to(target)
    unlinked = []
    real_unlink = os.unlink

    def _unlink(path, *args, **kwargs):
        unlinked.append(os.fsdecode(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", _unlink)
    assert bridge.acquire_listener() is False
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "leave-me"
    assert unlinked == []


@_LINUX_ONLY
def test_regular_file_not_unlinked(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    sock_path = bridge.bridge_path()
    sock_path.write_text("keep-me", encoding="utf-8")
    inode = os.lstat(sock_path).st_ino
    unlinked = []
    real_unlink = os.unlink

    def _unlink(path, *args, **kwargs):
        unlinked.append(os.fsdecode(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", _unlink)
    assert bridge.acquire_listener() is False
    assert sock_path.read_text(encoding="utf-8") == "keep-me"
    assert os.lstat(sock_path).st_ino == inode
    assert unlinked == []


@_LINUX_ONLY
def test_foreign_uid_not_unlinked(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    sock_path = bridge.bridge_path()
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    held.bind(str(sock_path))
    inode = os.lstat(sock_path).st_ino
    real_lstat = os.lstat

    def _lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if _bridge_name(path):
            return _StatView(st, st_uid=os.geteuid() + 1)
        return st

    unlinked = []
    real_unlink = os.unlink

    def _unlink(path, *args, **kwargs):
        unlinked.append(os.fsdecode(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _lstat)
    monkeypatch.setattr(os, "unlink", _unlink)
    assert bridge.acquire_listener() is False
    assert os.lstat(sock_path).st_ino == inode
    assert unlinked == []
    held.close()


@_LINUX_ONLY
def test_stale_socket_unlinked_when_ours(bridge):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    sock_path = bridge.bridge_path()
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(sock_path))
    old_ino = os.lstat(sock_path).st_ino
    stale.close()
    # Pin old_ino via a sibling hardlink so the kernel cannot recycle old_ino
    # immediately after acquire_listener() unlinks the stale socket.
    pin_path = bridge_dir / "stale-inode-pin"
    os.link(sock_path, pin_path)
    try:
        agent = _Agent("stale-owner")
        secret = bridge.register_child(agent)
        assert bridge.acquire_listener() is True
        assert os.lstat(sock_path).st_ino != old_ino
        assert os.lstat(pin_path).st_nlink == 1
        raw = _Raw(bridge, secret)
        try:
            assert raw.hello["type"] == "hello_ok"
            assert raw.hello["server_id"] != secret
            assert "lease" not in raw.hello
        finally:
            raw.close()
    finally:
        pin_path.unlink(missing_ok=True)


@_LINUX_ONLY
def test_post_create_mode_mismatch_unlinks_owned_socket(bridge, monkeypatch):
    real_lstat = os.lstat
    unlinked = []
    real_unlink = os.unlink

    def _lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if _bridge_name(path):
            return _StatView(st, st_mode=stat.S_IFSOCK | 0o666, st_uid=os.geteuid())
        return st

    def _unlink(path, *args, **kwargs):
        unlinked.append(os.fsdecode(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", _lstat)
    monkeypatch.setattr(os, "unlink", _unlink)
    assert bridge.acquire_listener() is False
    assert unlinked
    assert not bridge.bridge_path().exists()
    assert not any(
        thread.name == "delegated-mcp-bridge" and thread.is_alive()
        for thread in threading.enumerate()
    )


def test_bootstrap_256_bits_per_child(bridge):
    first = bridge.register_child(_Agent("child-a"))
    second = bridge.register_child(_Agent("child-b"))
    assert first != second
    assert len(_decode_secret(first)) == 32
    assert len(_decode_secret(second)) == 32
    assert first not in os.environ.values()
    assert second not in os.environ.values()
    assert "HERMES_DELEGATED_MCP_SOCKET" not in os.environ
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in os.environ
    assert "HERMES_DELEGATED_MCP_LEASE" not in os.environ


@_LINUX_ONLY
def test_harness_env_has_no_socket_bootstrap_or_lease(bridge, monkeypatch, tmp_path):
    from agent.codex_runtime import (
        _close_codex_session,
        _codex_developer_instructions,
        _codex_mcp_client_factory,
        _ensure_codex_session,
    )
    from agent.transports.codex_app_server import CodexAppServerClient
    from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME

    class _Popen:
        commands = []
        envs = []

        def __init__(self, cmd, *args, **kwargs):
            type(self).commands.append(list(cmd))
            type(self).envs.append(kwargs.get("env") or {})
            self.stdin = self.stdout = self.stderr = None
            self.pid = 1
            self.returncode = None

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

        def kill(self):
            return None

    monkeypatch.setattr(subprocess, "Popen", _Popen)
    socket_path = str(tmp_path / "delegated-bridge.sock")
    secret = "b" * 43
    client = CodexAppServerClient(
        codex_bin="codex",
        delegated_mcp_socket=socket_path,
        delegated_mcp_bootstrap=secret,
    )
    cmd = _Popen.commands[-1]
    env = _Popen.envs[-1]
    prefix = f"mcp_servers.{HERMES_TOOLS_MCP_SERVER_NAME}.env."
    assert f"{prefix}HERMES_DELEGATED_MCP_SOCKET={json.dumps(socket_path)}" in cmd
    file_args = [arg for arg in cmd if arg.startswith(f"{prefix}HERMES_DELEGATED_MCP_BOOTSTRAP_FILE=")]
    assert len(file_args) == 1
    token_path = Path(json.loads(file_args[0].split("=", 1)[1]))
    assert token_path.parent == bridge.bridge_path().parent
    assert stat.S_IMODE(os.lstat(token_path.parent).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(token_path).st_mode) == 0o600
    assert token_path.read_text(encoding="ascii") == secret
    # Bootstrap secret must NEVER appear in argv or process environ.
    assert all(secret not in arg for arg in cmd)
    assert "HERMES_DELEGATED_MCP_SOCKET" not in env
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in env
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE" not in env
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP_FD" not in env
    assert "HERMES_DELEGATED_MCP_LEASE" not in env
    assert "HERMES_TOOLS_TOKEN" not in env
    # Closing the client before the child reads the token file must unlink it.
    client._closed = True
    client.close()
    assert not token_path.exists()
    bare = CodexAppServerClient(codex_bin="codex")
    bare._closed = True
    assert [arg for arg in _Popen.commands[-1] if "mcp_servers." in arg] == []

    captured = {}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(
        "agent.transports.codex_app_server.CodexAppServerClient", _FakeClient
    )
    agent = _Agent("codex-child")
    factory = _codex_mcp_client_factory(agent)
    factory(codex_bin="codex", codex_home=str(tmp_path / "codex-home"))
    assert captured["args"] == ()
    assert "env" not in captured["kwargs"]
    assert captured["kwargs"]["delegated_mcp_socket"] == str(bridge.bridge_path())
    bootstrap = captured["kwargs"]["delegated_mcp_bootstrap"]
    assert len(_decode_secret(bootstrap)) == 32
    assert bootstrap not in os.environ.values()
    factory(codex_bin="codex", codex_home=str(tmp_path / "codex-home"))
    assert captured["kwargs"]["delegated_mcp_bootstrap"] == bootstrap
    text = _codex_developer_instructions(agent)
    assert captured["kwargs"]["delegated_mcp_socket"] not in text
    assert bootstrap not in text
    assert "HERMES_DELEGATED_MCP" not in text
    agent._codex_session = SimpleNamespace(close=lambda: None)
    _close_codex_session(agent)
    assert not bridge.bridge_path().exists()
    assert agent._delegated_mcp_listener_acquired is False

    calls = []
    monkeypatch.setattr(
        "agent.codex_runtime._codex_mcp_client_factory",
        lambda agent: calls.append(agent),
    )
    monkeypatch.setattr(
        "agent.codex_runtime._codex_developer_instructions", lambda agent: "same"
    )
    monkeypatch.setattr(
        "agent.codex_runtime._codex_model_provider", lambda agent: "prov"
    )
    reused = _Agent("reused")
    reused._codex_session = object()
    reused._codex_session_prompt = "same"
    reused._codex_session_model_provider = "prov"
    _ensure_codex_session(reused, [])
    assert calls == []


@_LINUX_ONLY
def test_no_lease_env_anywhere(bridge):
    agent = _Agent("env-agent")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
    try:
        lease = _arm(agent, "turn-env")
        bridge._notify_stdio_lease_set(agent, lease)
        frame = raw.read()
        assert frame["type"] == "lease_set"
        assert frame["lease"] == lease.token
        assert "HERMES_DELEGATED_MCP_LEASE" not in os.environ
        assert lease.token not in os.environ.values()
    finally:
        raw.close()


@_LINUX_ONLY
def test_wrong_secret_fail_closed(bridge, monkeypatch):
    bridge.register_child(_Agent("one"))
    bridge.register_child(_Agent("two"))
    assert bridge.acquire_listener() is True
    invokes = []
    monkeypatch.setattr(
        bridge, "_invoke_session_tool", lambda *args, **kwargs: invokes.append(args)
    )
    calls = {"n": 0}
    real = hmac.compare_digest

    def _digest(left, right):
        calls["n"] += 1
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _digest)
    sock = _connect(bridge)
    buf = bytearray()
    before = calls["n"]
    _send(sock, {"type": "hello", "bootstrap": "not-the-secret", "pid": 1})
    frame = _read_frame(sock, buf)
    assert calls["n"] - before == 3
    assert frame["type"] == "error"
    assert frame["code"] == "bootstrap_rejected"
    assert frame["id"] is None
    sock.settimeout(0.5)
    assert sock.recv(16) == b""
    assert invokes == []
    sock.close()

    secret = bridge.register_child(_Agent("three"))
    # Two earlier secrets plus this one: a hit still scans every secret and the dummy.
    registered = 3
    sock = _connect(bridge)
    buf = bytearray()
    before = calls["n"]
    _send(sock, {"type": "hello", "bootstrap": secret, "pid": 1})
    frame = _read_frame(sock, buf)
    assert calls["n"] - before == registered + 1
    assert frame["type"] == "hello_ok"
    sock.close()


@_LINUX_ONLY
def test_wrong_uid_fail_closed(bridge, monkeypatch):
    bridge.register_child(_Agent("uid-agent"))
    assert bridge.acquire_listener() is True
    invokes = []
    monkeypatch.setattr(
        bridge, "_invoke_session_tool", lambda *args, **kwargs: invokes.append(args)
    )
    monkeypatch.setattr(bridge, "_peer_uid", lambda conn: os.geteuid() + 1)
    sock = _connect(bridge)
    sock.settimeout(1)
    _send(sock, {"type": "hello", "bootstrap": "ignored", "pid": 1})
    assert sock.recv(64) == b""
    assert invokes == []
    sock.close()
    source = Path(bridge.__file__).read_text(encoding="utf-8")
    assert "geteuid" in source
    assert "getuid()" not in source


def test_no_peer_cred_omits_session_tools(bridge, monkeypatch):
    families = []
    real_socket = socket.socket

    def _socket(*args, **kwargs):
        if args:
            families.append(args[0])
        return real_socket(*args, **kwargs)

    monkeypatch.setattr(socket, "socket", _socket)
    monkeypatch.setattr(bridge, "peer_credentials_supported", lambda: False)
    assert bridge.acquire_listener() is False
    assert socket.AF_INET not in families
    assert socket.AF_INET6 not in families


@_LINUX_ONLY
def test_lease_set_runs_todo_in_turn_context_while_turn_blocked(bridge, monkeypatch):
    # Bridge startup and authenticated hello handshake must not import gateway modules.
    uds_gateway_before = {name for name in __import__("sys").modules if name.startswith("gateway")}
    agent = _Agent("todo-agent")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
    uds_gateway_after_handshake = {name for name in __import__("sys").modules if name.startswith("gateway")}
    assert uds_gateway_after_handshake == uds_gateway_before
    marker = contextvars.ContextVar("g3_turn_marker", default="unset")
    seen = {}
    release = threading.Event()
    started = threading.Event()
    real_todo = TodoStore.write  # keep a reference so the patch target stays importable
    del real_todo
    from tools import todo_tool as todo_mod

    real = todo_mod.todo_tool

    def _wrapped(*args, **kwargs):
        seen["marker"] = marker.get()
        seen["ident"] = threading.get_ident()
        seen["thread"] = threading.current_thread().name
        return real(*args, **kwargs)

    monkeypatch.setattr(todo_mod, "todo_tool", _wrapped)
    # Warm plugin middleware discovery once before measuring the tool call itself: cold plugin
    # discovery may load bundled plugins that import gateway, whereas the UDS bridge
    # and delegated todo_list execution envelope must not pull additional gateway modules.
    from hermes_cli.plugins import has_middleware

    def _turn():
        marker.set("captured-on-turn")
        lease = _arm(agent, "turn-todo")
        bridge._notify_stdio_lease_set(agent, lease)
        started.set()
        release.wait(5)

    turn = threading.Thread(target=_turn, name="turn-thread")
    turn.start()
    try:
        assert started.wait(2)
        frame = raw.read()
        assert frame["type"] == "lease_set"
        raw.lease = frame["lease"]
        has_middleware("tool_request")
        modules_before = {name for name in __import__("sys").modules if name.startswith("gateway")}
        result = raw.call(
            "todo_list",
            {
                "todos": [{"id": "1", "content": "from-bridge", "status": "pending"}],
                "merge": False,
            },
        )
        assert result["type"] == "tool_result"
        assert result["ok"] is True
        assert seen["marker"] == "captured-on-turn"
        assert seen["ident"] != turn.ident
        assert seen["thread"] != "turn-thread"
        assert seen["thread"] != "delegated-mcp-bridge"
        assert agent._todo_store.read()[0]["content"] == "from-bridge"
        modules_after = {name for name in __import__("sys").modules if name.startswith("gateway")}
        assert modules_after == modules_before
        assert "gateway" not in Path(bridge.__file__).read_text(encoding="utf-8")
    finally:
        release.set()
        turn.join(2)
        raw.close()


@_LINUX_ONLY
def test_spoofed_session_id_does_not_touch_other_store(bridge):
    agent_a = _Agent("session-a")
    agent_b = _Agent("session-b")
    agent_b._todo_store.write(
        [{"id": "b", "content": "keep-b", "status": "pending"}], merge=False
    )
    before_b = agent_b._todo_store.read()
    secret = bridge.register_child(agent_a)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
    try:
        lease = _arm(agent_a, "turn-spoof")
        bridge._notify_stdio_lease_set(agent_a, lease)
        frame = raw.read()
        raw.lease = frame["lease"]
        result = raw.call(
            "todo_list",
            {
                "todos": [{"id": "a", "content": "only-a", "status": "pending"}],
                "merge": False,
                "session_id": agent_b.session_id,
            },
        )
        assert result["ok"] is True
        assert agent_a._todo_store.read()[0]["content"] == "only-a"
        assert agent_b._todo_store.read() == before_b
    finally:
        raw.close()


@_LINUX_ONLY
def test_unicast_lease_frames(bridge):
    agent_a = _Agent("uni-a")
    agent_b = _Agent("uni-b")
    secret_a = bridge.register_child(agent_a)
    secret_b = bridge.register_child(agent_b)
    assert bridge.acquire_listener() is True
    raw_a = _Raw(bridge, secret_a)
    raw_b = _Raw(bridge, secret_b)
    try:
        lease = _arm(agent_a, "turn-uni")
        bridge._notify_stdio_lease_set(agent_a, lease)
        seen = raw_a.read(timeout=1)
        assert seen["type"] == "lease_set"
        assert seen["lease"] == lease.token
        assert raw_b.read(timeout=0.3) is None
        bridge._notify_stdio_lease_clear(agent_a, lease)
        cleared = raw_a.read(timeout=1)
        assert cleared["type"] == "lease_clear"
        assert cleared["lease"] == lease.token
        assert raw_b.read(timeout=0.3) is None
    finally:
        raw_a.close()
        raw_b.close()


@_LINUX_ONLY
def test_session_mismatch(bridge, monkeypatch):
    agent_a = _Agent("mismatch-a")
    agent_b = _Agent("mismatch-b")
    secret_b = bridge.register_child(agent_b)
    assert bridge.acquire_listener() is True
    invokes = []

    def _spy(lease, name, arguments):
        invokes.append(name)
        return "ran"

    monkeypatch.setattr(bridge, "_invoke_session_tool", _spy)
    lease_a = _arm(agent_a, "turn-a")
    raw_b = _Raw(bridge, secret_b)
    try:
        frame = raw_b.call("todo_list", {"merge": False}, lease=lease_a.token)
        assert frame["type"] == "error"
        assert frame["code"] == "session_mismatch"
        assert invokes == []
    finally:
        raw_b.close()


@_LINUX_ONLY
def test_clear_turn1_does_not_drop_turn2(bridge, monkeypatch):
    agent = _Agent("long-lived")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    os.environ["HERMES_DELEGATED_MCP_SOCKET"] = str(bridge.bridge_path())
    client = bridge.StdioBridgeClient(bootstrap=secret)
    assert client.connect(1.0) is True
    invokes = []

    def _spy(lease, name, arguments):
        invokes.append(lease.token)
        return "ok-t2"

    monkeypatch.setattr(bridge, "_invoke_session_tool", _spy)
    try:
        lease1 = _arm(agent, "turn-1")
        bridge._notify_stdio_lease_set(agent, lease1)
        deadline = time.monotonic() + 2
        while client.lease_token != lease1.token and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.lease_token == lease1.token
        lease2 = _arm(agent, "turn-2")
        bridge._notify_stdio_lease_set(agent, lease2)
        deadline = time.monotonic() + 2
        while client.lease_token != lease2.token and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.lease_token == lease2.token
        before = len(client.frames)
        bridge._notify_stdio_lease_clear(agent, lease1)
        deadline = time.monotonic() + 2
        while not any(
            frame.get("type") == "lease_clear" for frame in client.frames[before:]
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert any(frame.get("type") == "lease_clear" for frame in client.frames[before:])
        assert client.lease_token == lease2.token
        replay = _Raw(bridge, secret)
        try:
            rejected = replay.call("todo_list", {"merge": False}, lease=lease1.token)
        finally:
            replay.close()
        assert rejected["type"] == "error"
        assert rejected["code"] == "lease_revoked"
        assert invokes == []
        assert client.tool_call("todo_list", {"merge": False}, timeout=2) == "ok-t2"
        assert invokes == [lease2.token]
        assert "HERMES_DELEGATED_MCP_LEASE" not in os.environ
    finally:
        client.close()


@_LINUX_ONLY
def test_lease_on_hello_ok_not_environ(bridge):
    agent = _Agent("hello-lease")
    secret = bridge.register_child(agent)
    lease = _arm(agent, "turn-hello")
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
    try:
        assert raw.hello["lease"] == lease.token
        assert raw.hello["server_id"] != secret
        assert "HERMES_DELEGATED_MCP_LEASE" not in os.environ
        assert lease.token not in os.environ.values()
    finally:
        raw.close()


@_LINUX_ONLY
def test_notify_queue_full_returns(bridge, monkeypatch):
    agent = _Agent("queue-agent")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
    hold = threading.Event()
    entered = threading.Event()
    real = bridge._transmit

    def _gated(sock, data: bytes):
        if b"lease_set" in data and not hold.is_set():
            entered.set()
            hold.wait(3)
        return real(sock, data)

    monkeypatch.setattr(bridge, "_transmit", _gated)
    lease = SimpleNamespace(token="q" * 43)
    try:
        bridge._notify_stdio_lease_set(agent, lease)
        assert entered.wait(2)
        for _ in range(bridge.WRITER_QUEUE_MAX):
            bridge._notify_stdio_lease_set(agent, lease)
        conn = bridge._conns[0]
        assert conn.outbox.qsize() == bridge.WRITER_QUEUE_MAX
        finished = threading.Event()

        def _extra():
            bridge._notify_stdio_lease_set(agent, lease)
            finished.set()

        extra = threading.Thread(target=_extra)
        extra.start()
        assert finished.wait(0.5)
        extra.join(1)
        assert conn.outbox.qsize() == bridge.WRITER_QUEUE_MAX
    finally:
        hold.set()
        raw.close()


@_LINUX_ONLY
def test_watchdog_releases_lock_other_agent_runs(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "DEFAULT_CALL_TIMEOUT_S", 0.3)
    agent_a = _Agent("watch-a")
    agent_b = _Agent("watch-b")
    secret_a = bridge.register_child(agent_a)
    secret_b = bridge.register_child(agent_b)
    assert bridge.acquire_listener() is True
    lease_a = _arm(agent_a, "turn-wa")
    lease_b = _arm(agent_b, "turn-wb")
    turn_event = threading.Event()
    entered = threading.Event()

    def _spy(lease, name, arguments):
        if lease.agent_ref() is agent_a:
            entered.set()
            turn_event.wait(5)
            return "late"
        return "b-ok"

    monkeypatch.setattr(bridge, "_invoke_session_tool", _spy)
    raw_a = _Raw(bridge, secret_a)
    raw_b = _Raw(bridge, secret_b)
    results = {}

    def _run_a():
        results["a"] = raw_a.call(
            "todo_list", {"merge": False}, lease=lease_a.token, timeout=2
        )

    worker = threading.Thread(target=_run_a)
    worker.start()
    try:
        assert entered.wait(2)
        results["b"] = raw_b.call(
            "todo_list", {"merge": False}, lease=lease_b.token, timeout=2
        )
        assert results["b"]["type"] == "tool_result"
        assert results["b"]["ok"] is True
        assert results["b"]["text"] == "b-ok"
        assert not turn_event.is_set()
        worker.join(2)
        assert results["a"]["type"] == "tool_result"
        assert results["a"]["ok"] is False
        assert results["a"]["text"] == "tool_timeout"
        # Dispatch lock stays quarantined while the timed-out body is still in-flight,
        # and is released only after the body genuinely exits.
        lock = agent_a._delegated_mcp_dispatch_lock
        assert lock.acquire(blocking=False) is False
        turn_event.set()
        assert lock.acquire(timeout=1)
        lock.release()
        assert any(
            thread.name == "delegated-mcp-bridge" and thread.is_alive()
            for thread in threading.enumerate()
        )
    finally:
        turn_event.set()
        worker.join(2)
        raw_a.close()
        raw_b.close()


@_LINUX_ONLY
def test_delegate_task_passthrough(bridge, monkeypatch):
    agent = _Agent("delegate-agent")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    dispatched = []

    def _dispatch(*args, **kwargs):
        dispatched.append(args)
        return "should-not-run"

    agent._dispatch_delegate_task = _dispatch
    seen = []

    def _spy(lease, name, arguments):
        seen.append((name, lease.agent_ref()))
        return "delegated"

    monkeypatch.setattr(bridge, "_invoke_session_tool", _spy)
    lease = _arm(agent, "turn-delegate")
    raw = _Raw(bridge, secret)
    try:
        frame = raw.call("delegate_task", {"tasks": []}, lease=lease.token)
        assert frame["ok"] is True
        assert frame["text"] == "delegated"
        assert seen == [("delegate_task", agent)]
        assert dispatched == []
        assert "_dispatch_delegate_task" not in Path(bridge.__file__).read_text(encoding="utf-8")
    finally:
        raw.close()


@_LINUX_ONLY
def test_last_ref_unlinks_socket_only(bridge, tmp_path):
    assert bridge.acquire_listener() is True
    inode = os.lstat(bridge.bridge_path()).st_ino
    assert bridge.acquire_listener() is True
    assert os.lstat(bridge.bridge_path()).st_ino == inode
    bridge.release_listener()
    assert os.lstat(bridge.bridge_path()).st_ino == inode
    bridge_dir = bridge.bridge_path().parent
    os.unlink(bridge.bridge_path())
    replacement = tmp_path / "other"
    replacement.write_text("not-ours", encoding="utf-8")
    bridge.bridge_path().symlink_to(replacement)
    bridge.release_listener()
    assert bridge.bridge_path().is_symlink()
    dir_stat = os.lstat(bridge_dir)
    assert stat.S_ISDIR(dir_stat.st_mode)
    assert stat.S_IMODE(dir_stat.st_mode) == 0o700
    assert not any(
        thread.name == "delegated-mcp-bridge" and thread.is_alive()
        for thread in threading.enumerate()
    )


@_LINUX_ONLY
def test_frame_too_large(bridge, monkeypatch):
    bridge.register_child(_Agent("big"))
    assert bridge.acquire_listener() is True
    invokes = []
    monkeypatch.setattr(
        bridge, "_invoke_session_tool", lambda *args, **kwargs: invokes.append(args)
    )
    real_loads = json.loads

    def _loads(text, *args, **kwargs):
        raw = text if isinstance(text, str) else text.decode("utf-8", "replace")
        if len(raw) > bridge.MAX_FRAME_BYTES:
            raise AssertionError("oversized frame was parsed")
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", _loads)
    sock = _connect(bridge)
    buf = bytearray()
    sock.sendall(b"x" * (bridge.MAX_FRAME_BYTES + 1))
    frame = _read_frame(sock, buf)
    assert frame["type"] == "error"
    assert frame["code"] == "frame_too_large"
    assert frame["id"] is None
    assert invokes == []
    sock.close()


def test_session_names_match_canonical_upstream_set():
    from agent.transports.delegated_mcp_tools import SESSION_TOOL_NAMES

    assert SESSION_NAMES == SESSION_TOOL_NAMES == (
        "memory",
        "session_context",
        "session_search",
        "delegate_task",
        "cronjob_manage",
        "todo_list",
        "tool_search",
        "tool_describe",
        "tool_call",
    )


def _cancel_event_for(lease):
    """Event published on the lease or its agent for the in-flight call."""
    owners = []
    agent = lease.agent_ref() if lease is not None else None
    if agent is not None:
        owners.append(agent)
    if lease is not None:
        owners.append(lease)
    for owner in owners:
        event = getattr(owner, "_delegated_mcp_cancel", None)
        if callable(getattr(event, "wait", None)) and callable(getattr(event, "is_set", None)):
            return event
    return None


def test_bootstrap_scan_survives_typeerror_and_overlong(bridge, monkeypatch):
    """A non-comparable bootstrap still finishes the dummy scan and returns no hit."""
    bridge.register_child(_Agent("scan-a"))
    bridge.register_child(_Agent("scan-b"))
    real = hmac.compare_digest
    seen: list = []

    def _boom(left, right):
        seen.append(left)
        raise TypeError("boom")

    monkeypatch.setattr(hmac, "compare_digest", _boom)
    try:
        matched = bridge._match_bootstrap("plain-ascii")
    except TypeError:
        matched = "raised"
    assert matched is None
    assert len(seen) == 3

    seen.clear()

    def _digest(left, right):
        seen.append(left)
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _digest)
    assert bridge._match_bootstrap("x" * 129) is None
    assert bridge._match_bootstrap("not-ascii-\u2603") is None
    assert bridge._match_bootstrap(object()) is None
    assert seen
    assert all(left == bridge._DUMMY_BOOTSTRAP for left in seen)


@_LINUX_ONLY
def test_non_ascii_bootstrap_rejects_peer_and_keeps_demux(bridge, monkeypatch):
    """One non-ASCII hello is bootstrap_rejected. The next valid peer still handshakes."""
    agent = _Agent("ascii-peer")
    secret = bridge.register_child(agent)
    bridge.register_child(_Agent("ascii-other"))
    assert bridge.acquire_listener() is True
    real = hmac.compare_digest
    seen: list = []

    def _digest(left, right):
        seen.append(left)
        return real(left, right)

    monkeypatch.setattr(hmac, "compare_digest", _digest)
    sock = _connect(bridge)
    buf = bytearray()
    try:
        before = len(seen)
        _send(sock, {"type": "hello", "bootstrap": "not-ascii-\u2603", "pid": 1})
        frame = _read_frame(sock, buf, timeout=1.0)
        assert isinstance(frame, dict)
        assert frame["type"] == "error"
        assert frame["code"] == "bootstrap_rejected"
        assert frame["id"] is None
        scanned = seen[before:]
        assert len(scanned) == 3
        assert all(left == bridge._DUMMY_BOOTSTRAP for left in scanned)
        sock.settimeout(0.5)
        assert sock.recv(16) == b""
        assert any(
            thread.name == "delegated-mcp-bridge" and thread.is_alive()
            for thread in threading.enumerate()
        )
        raw = _Raw(bridge, secret)
        try:
            assert raw.hello["type"] == "hello_ok"
        finally:
            raw.close()
    finally:
        sock.close()


class _ShortWriteSocket:
    """One short non-blocking send, then park the caller. sendall always parks."""

    def __init__(self, sock: socket.socket, stop: threading.Event | None = None) -> None:
        self._sock = sock
        self._stop = stop or threading.Event()
        self.attempts = 0
        self.first: bytes | None = None

    def __getattr__(self, name):
        return getattr(self._sock, name)

    def sendall(self, data, flags=0):
        self.attempts += 1
        if self.first is None:
            self.first = bytes(data)
        self._stop.wait(3.0)
        return self._sock.sendall(data, flags)

    def send(self, data, flags=0):
        self.attempts += 1
        if self.first is None:
            self.first = bytes(data)
        if not data:
            return 0
        return min(len(data), 1)


def _retained_write(conn) -> bytes:
    pending = getattr(conn, "pending", None)
    if pending:
        return bytes(pending)
    queued = getattr(conn.outbox, "queue", None)
    if queued:
        return bytes(queued[0])
    return b""


@_LINUX_ONLY
def test_partial_write_does_not_block_demux(bridge):
    """Accepted sockets are non-blocking, and a short write does not stall the bridge."""
    agent = _Agent("nonblock-a")
    other = _Agent("nonblock-b")
    secret_a = bridge.register_child(agent)
    secret_b = bridge.register_child(other)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret_a)
    stop = threading.Event()
    try:
        conn = next(item for item in bridge._conns if item.agent() is agent)
        assert conn.sock.getblocking() is False
        stall = _ShortWriteSocket(conn.sock, stop)
        conn.sock = stall
        bridge.enqueue_lease_frame(agent, SimpleNamespace(token="n" * 43), clear=False)
        deadline = time.monotonic() + 1.0
        while stall.attempts == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stall.first
        # One short send must return to the accept loop. A tight retry would
        # consume the whole frame before the next peer can handshake.
        time.sleep(0.15)  # health: allow HX013 -- intentionally lets demux ticks elapse to verify short send yields
        assert stall.attempts < len(stall.first)
        retained = _retained_write(conn)
        assert retained
        assert stall.first.endswith(retained)
        assert len(retained) < len(stall.first)
        started = time.monotonic()
        sock = _connect(bridge, timeout=1.0)
        buf = bytearray()
        try:
            _send(sock, {"type": "hello", "bootstrap": secret_b, "pid": 1})
            frame = _read_frame(sock, buf, timeout=1.0)
        finally:
            sock.close()
        assert time.monotonic() - started < 1.5
        assert isinstance(frame, dict)
        assert frame["type"] == "hello_ok"
        assert conn.closed is False
        assert stall.attempts < len(stall.first)
        assert any(
            thread.name == "delegated-mcp-bridge" and thread.is_alive()
            for thread in threading.enumerate()
        )
    finally:
        stop.set()
        raw.close()


@_LINUX_ONLY
def test_watchdog_publishes_cancel_event_for_inflight_body(bridge, monkeypatch):
    """The in-flight handler observes this call's cancel event and the lock is released."""
    monkeypatch.setattr(bridge, "DEFAULT_CALL_TIMEOUT_S", 0.3)
    agent = _Agent("cancel-pub")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    lease = _arm(agent, "turn-cancel")
    entered = threading.Event()
    finished = threading.Event()
    teardown = threading.Event()
    observed: dict = {}

    def _spy(active_lease, name, arguments):
        event = _cancel_event_for(active_lease)
        entered.set()
        if event is None:
            teardown.wait(2.0)
            observed["saw"] = False
            finished.set()
            return "stuck"
        observed["unset_at_entry"] = not event.is_set()
        observed["saw"] = bool(event.wait(2.0))
        observed["stopped"] = bool(event.is_set())
        finished.set()
        return "stopped"

    monkeypatch.setattr(bridge, "_invoke_session_tool", _spy)
    raw = _Raw(bridge, secret)
    try:
        frame = raw.call("todo_list", {"merge": False}, lease=lease.token, timeout=2)
        assert entered.wait(1)
        assert frame["type"] == "tool_result"
        assert frame["ok"] is False
        assert frame["text"] == "tool_timeout"
        assert finished.wait(0.5)
        assert observed["saw"] is True
        assert observed["stopped"] is True
        assert observed["unset_at_entry"] is True
        lock = agent._delegated_mcp_dispatch_lock
        assert lock.acquire(timeout=0.5)
        lock.release()
        assert getattr(agent, "_delegated_mcp_cancel", None) is None

        def _second(active_lease, name, arguments):
            observed["second"] = name
            return "second-ok"

        monkeypatch.setattr(bridge, "_invoke_session_tool", _second)
        again = raw.call("todo_list", {"merge": False}, lease=lease.token, timeout=2)
        assert again["type"] == "tool_result"
        assert again["ok"] is True
        assert again["text"] == "second-ok"
        assert observed["second"] == "todo_list"
        assert finished.is_set()
    finally:
        teardown.set()
        raw.close()


def test_non_linux_platform_fails_closed(bridge, monkeypatch):
    """Non-Linux platforms fail closed without creating a socket or listener."""
    for plat in ("darwin", "win32", "freebsd14"):
        monkeypatch.setattr(bridge.sys, "platform", plat)
        assert bridge.peer_credentials_supported() is False
        assert bridge.acquire_listener() is False


@_LINUX_ONLY
def test_named_profile_lease_accepted_and_other_profile_rejected(bridge, tmp_path):
    """Worker thread validates and dispatches under the child's registered profile context."""
    from hermes_constants import (
        reset_hermes_home_key_cache,
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    assert bridge.acquire_listener() is True
    profile_a = tmp_path / "profile-a"
    profile_b = tmp_path / "profile-b"
    profile_a.mkdir()
    profile_b.mkdir()

    agent_a = _Agent("named-profile-a")
    token_a = set_hermes_home_override(profile_a)
    reset_hermes_home_key_cache()
    try:
        secret_a = bridge.register_child(agent_a)
        lease_a = _arm(agent_a, "turn-profile-a")
    finally:
        reset_hermes_home_override(token_a)
        reset_hermes_home_key_cache()

    # Main thread is now back on the default home, NOT profile_a.
    raw_a = _Raw(bridge, secret_a)
    try:
        result = raw_a.call(
            "todo_list",
            {"todos": [{"id": "p1", "content": "profile-a-task", "status": "pending"}], "merge": False},
            lease=lease_a.token,
        )
        assert result["type"] == "tool_result"
        assert result["ok"] is True
        assert agent_a._todo_store.read()[0]["content"] == "profile-a-task"

        # A lease issued under profile_b must be rejected on profile_a's connection.
        token_b = set_hermes_home_override(profile_b)
        reset_hermes_home_key_cache()
        try:
            lease_b = _arm(agent_a, "turn-profile-b")
        finally:
            reset_hermes_home_override(token_b)
            reset_hermes_home_key_cache()

        rejected = raw_a.call("todo_list", {"merge": False}, lease=lease_b.token)
        assert rejected["type"] == "error"
        assert rejected["code"] == "lease_revoked"
    finally:
        raw_a.close()


@_LINUX_ONLY
def test_codex_real_subprocess_hides_bootstrap_from_cmdline_and_environ(bridge, tmp_path):
    """Real parent + grandchild MCP child survive non-FD-forwarding launchers with zero secret in /proc."""
    from agent.transports.codex_app_server import CodexAppServerClient
    from agent.transports.hermes_tools_mcp_server import HERMES_TOOLS_MCP_SERVER_NAME

    out_file = tmp_path / "child_inspect.json"
    mcp_child = tmp_path / "fake-mcp-child"
    repo_root = str(Path(bridge.__file__).resolve().parents[2])
    mcp_child.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "import agent.transports.delegated_mcp_uds as uds\n"
        "cmdline = open('/proc/self/cmdline', 'rb').read().decode('utf-8', 'replace')\n"
        "environ_raw = open('/proc/self/environ', 'rb').read().decode('utf-8', 'replace')\n"
        "tok_path = os.environ.get(uds.BOOTSTRAP_FILE_ENV, '')\n"
        "secret = uds.read_bootstrap_from_env()\n"
        "print(json.dumps({\n"
        "    'cmdline': cmdline, 'environ': environ_raw,\n"
        "    'tok_path': tok_path,\n"
        "    'env_popped': uds.BOOTSTRAP_FILE_ENV not in os.environ,\n"
        "    'exists_after': os.path.exists(tok_path) if tok_path else False,\n"
        "    'secret': secret,\n"
        "}))\n",
        encoding="utf-8",
    )
    os.chmod(mcp_child, 0o700)

    wrapper = tmp_path / "fake-codex"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, re, subprocess, sys\n"
        "argv = sys.argv[1:]\n"
        "cmdline = open('/proc/self/cmdline', 'rb').read().decode('utf-8', 'replace')\n"
        "environ_raw = open('/proc/self/environ', 'rb').read().decode('utf-8', 'replace')\n"
        "mcp_env = dict(os.environ)\n"
        "for arg in argv:\n"
        "    m = re.search(r'HERMES_DELEGATED_MCP_(SOCKET|BOOTSTRAP_FILE)=(.+)$', arg)\n"
        "    if m:\n"
        "        mcp_env['HERMES_DELEGATED_MCP_' + m.group(1)] = json.loads(m.group(2))\n"
        "# Spawn two grandchildren with close_fds=True (matching Codex spawning MCP\n"
        "# children for both thread/start and mcpServerStatus/list).\n"
        "children = []\n"
        "for _ in range(2):\n"
        f"    proc = subprocess.run([{str(mcp_child)!r}], env=mcp_env, capture_output=True, text=True, check=True, close_fds=True)\n"
        "    children.append(json.loads(proc.stdout))\n"
        f"open({str(out_file)!r}, 'w', encoding='utf-8').write(json.dumps({{\n"
        "    'cmdline': cmdline, 'environ': environ_raw, 'children': children,\n"
        "}))\n",
        encoding="utf-8",
    )
    os.chmod(wrapper, 0o700)

    sentinel = "s3ntin3l_b00tstrap_" + "X" * 24
    sock_path = str(bridge.bridge_path())
    client = CodexAppServerClient(
        codex_bin=str(wrapper),
        delegated_mcp_socket=sock_path,
        delegated_mcp_bootstrap=sentinel,
    )
    try:
        client._proc.wait(timeout=5)
        assert client._proc.returncode == 0
    finally:
        client.close()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    children = data["children"]
    assert len(children) == 2
    assert f"mcp_servers.{HERMES_TOOLS_MCP_SERVER_NAME}.env.HERMES_DELEGATED_MCP_BOOTSTRAP_FILE=" in data["cmdline"]
    assert sentinel not in data["cmdline"]
    assert sentinel not in data["environ"]
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in data["environ"]
    for child in children:
        assert sentinel not in child["cmdline"]
        assert sentinel not in child["environ"]
        assert child["secret"] == sentinel
        assert child["env_popped"] is True
        assert child["exists_after"] is True
    # Parent client.close() must unlink the bootstrap token file.
    assert not Path(children[0]["tok_path"]).exists()


@_LINUX_ONLY
def test_mkdir_0700_never_relaxes_umask_and_fails_closed(bridge, monkeypatch, tmp_path):
    """Listener creation never calls os.umask(...) and fails closed if mode != 0o700."""
    umask_calls: list[int] = []
    real_umask = os.umask

    def _spy_umask(mask: int) -> int:
        umask_calls.append(mask)
        return real_umask(mask)

    monkeypatch.setattr(os, "umask", _spy_umask)
    prev = real_umask(0o077)
    try:
        assert bridge.acquire_listener() is True
        assert umask_calls == []
        # Existing 0o077 mask must remain in effect after listener creation.
        cur = real_umask(0o077)
        real_umask(cur)
        assert cur == 0o077
        # Unrelated file created with default mode stays private (0o600), never world-readable.
        probe_file = tmp_path / "concurrent-private.txt"
        fd = os.open(probe_file, os.O_CREAT | os.O_WRONLY, 0o666)
        os.close(fd)
        assert stat.S_IMODE(os.lstat(probe_file).st_mode) == 0o600
    finally:
        bridge.release_listener()
        real_umask(prev)

    # Under an overly restrictive mask (0o700) that strips owner rwx, _ensure_dir fails closed.
    bad_dir = tmp_path / "restricted" / "delegated-mcp"
    bad_dir.parent.mkdir()
    prev2 = real_umask(0o700)
    try:
        assert bridge._ensure_dir(bad_dir, require_mode=True) is False
    finally:
        real_umask(prev2)
        if bad_dir.exists():
            os.chmod(bad_dir, 0o700)


@_LINUX_ONLY
def test_acquire_listener_never_mutates_umask_during_concurrent_file_creation(bridge, monkeypatch, tmp_path):
    """A concurrent file creation while acquire_listener() is mid-bind sees the untouched process umask."""
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)

    umask_calls: list[int] = []
    real_umask = os.umask
    real_chmod_socket = bridge._chmod_socket
    paused_at_bind = threading.Event()
    resume_bind = threading.Event()

    def _spy_umask(mask: int) -> int:
        umask_calls.append(mask)
        return real_umask(mask)

    def _pausing_chmod_socket(dir_fd: int, sock_name: str):
        paused_at_bind.set()
        assert resume_bind.wait(timeout=5.0)
        return real_chmod_socket(dir_fd, sock_name)

    monkeypatch.setattr(os, "umask", _spy_umask)
    monkeypatch.setattr(bridge, "_chmod_socket", _pausing_chmod_socket)

    prev = real_umask(0o777)
    acquired: list[bool] = []
    try:
        t = threading.Thread(target=lambda: acquired.append(bridge.acquire_listener()))
        t.start()
        assert paused_at_bind.wait(timeout=5.0)
        # While acquire_listener() is mid-bind/chmod, an unrelated open(..., 0o666) MUST see 0o777 -> 0o000.
        unrelated = tmp_path / "unrelated-during-bind.txt"
        fd = os.open(unrelated, os.O_CREAT | os.O_WRONLY, 0o666)
        os.close(fd)
        unrelated_mode = stat.S_IMODE(os.lstat(unrelated).st_mode)
        resume_bind.set()
        t.join(timeout=5.0)
        assert acquired == [True]
        assert umask_calls == []
        assert unrelated_mode == 0o000
        assert stat.S_IMODE(os.lstat(bridge.bridge_path()).st_mode) == 0o600
    finally:
        resume_bind.set()
        real_umask(prev)
        bridge.release_listener()


@_LINUX_ONLY
def test_two_processes_do_not_replace_each_others_listener(bridge, monkeypatch):
    """Sibling Hermes processes get distinct endpoints; forced-same-name flock + probe fails closed."""
    assert bridge.acquire_listener() is True
    my_path = bridge.bridge_path()
    my_ino = os.lstat(my_path).st_ino

    # 1. Real second process against the same HERMES_HOME gets its own bridge-<pid>.sock.
    code = (
        "import json, os, sys\n"
        "import agent.transports.delegated_mcp_uds as uds\n"
        "ok = uds.acquire_listener()\n"
        "p = str(uds.bridge_path())\n"
        "ino = os.lstat(p).st_ino if ok else None\n"
        "print(json.dumps({'ok': ok, 'path': p, 'ino': ino, 'pid': os.getpid()}), flush=True)\n"
        "sys.stdin.readline()\n"
        "uds.release_listener()\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(bridge.__file__).resolve().parents[2])
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        line = proc.stdout.readline()
        info = json.loads(line)
        assert info["ok"] is True
        other_path = Path(info["path"])
        assert other_path != my_path
        assert os.lstat(my_path).st_ino == my_ino
        assert os.lstat(other_path).st_ino == info["ino"]

        # Releasing our listener must NOT unlink the second process's socket.
        bridge.release_listener()
        assert not my_path.exists()
        assert other_path.exists()
        assert os.lstat(other_path).st_ino == info["ino"]

        # 2. Even if forced to target the exact same socket filename, flock + liveness fails closed.
        monkeypatch.setattr(bridge, "_sock_name", lambda: other_path.name)
        assert bridge.acquire_listener() is False
        assert other_path.exists()
        assert os.lstat(other_path).st_ino == info["ino"]
    finally:
        if proc.stdin:
            proc.stdin.write("\n")
            proc.stdin.flush()
        proc.wait(timeout=5)


@_LINUX_ONLY
def test_timeout_quarantines_memory_adapter_and_revoked_lease_never_commits(bridge, monkeypatch):
    """Blocked real memory adapter times out, quarantines call 2, and aborts without staging on revocation."""
    import agent.delegated_mcp_scope as scope
    import agent.transports.delegated_mcp_tools as mcp_tools

    monkeypatch.setattr(bridge, "DEFAULT_CALL_TIMEOUT_S", 0.25)
    agent = _Agent("mem-quarantine")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    lease = _arm(agent, "turn-mem-q")

    hook_entered = threading.Event()
    hook_release = threading.Event()
    staged_payloads: list[dict] = []

    def _blocking_pre_hook(name, args, **kw):
        if name == "memory":
            hook_entered.set()
            hook_release.wait(3.0)
        return None, None

    def _record_stage(subsystem, payload, *, summary, origin):
        staged_payloads.append(dict(payload))
        return {"id": "staged-1", "subsystem": subsystem}

    monkeypatch.setattr("hermes_cli.plugins._dispatch_pre_tool_call_hooks", _blocking_pre_hook)
    monkeypatch.setattr(mcp_tools, "_stage_memory", _record_stage)

    raw = _Raw(bridge, secret)
    try:
        # Call 1 enters the real memory adapter and blocks in pre_tool_call until timeout.
        first = raw.call(
            "memory",
            {"target": "user", "action": "add", "content": "first-write"},
            lease=lease.token,
            timeout=2.0,
        )
        assert hook_entered.wait(1.0)
        assert first["type"] == "tool_result"
        assert first["ok"] is False
        assert first["text"] == "tool_timeout"

        # Call 2 while call 1 is still unwinding is quarantined behind the dispatch lock and times out too.
        second = raw.call(
            "memory",
            {"target": "user", "action": "add", "content": "second-write"},
            lease=lease.token,
            timeout=2.0,
        )
        assert second["type"] == "tool_result"
        assert second["ok"] is False
        assert second["text"] == "tool_timeout"

        # Revoke the lease, then unblock call 1: authority revalidation must abort before _stage_memory.
        scope.revoke_lease(lease.token)
        hook_release.set()

        lock = agent._delegated_mcp_dispatch_lock
        assert lock.acquire(timeout=2.0)
        lock.release()
        assert staged_payloads == []
    finally:
        hook_release.set()
        raw.close()


@_LINUX_ONLY
def test_codex_teardown_and_unregister_child_retire_worker_and_release_agent(bridge):
    """Unified Codex teardown frees bridge refs; unregister_child retires worker/conns/leases and releases agent."""
    from agent.codex_runtime import _close_codex_session
    from agent.delegated_mcp_scope import DelegatedMcpLeaseError, validate_lease
    from agent.delegated_runtime import close_delegated_runtime_sessions

    # Hold a second listener ref so the listener stays up when agent_a unregisters.
    assert bridge.acquire_listener() is True
    assert bridge.acquire_listener() is True

    agent_a = _Agent("teardown-a")
    agent_a._delegated_mcp_listener_acquired = True
    agent_a._delegated_mcp_child_registered = True
    closed_sessions = []
    agent_a._codex_session = SimpleNamespace(close=lambda: closed_sessions.append("closed"))
    secret_a = bridge.register_child(agent_a)
    lease_a = _arm(agent_a, "turn-td-a")
    agent_ref = weakref.ref(agent_a)

    raw_a = _Raw(bridge, secret_a)
    try:
        worker = bridge._workers.get(id(agent_a))
        assert worker is not None
        assert worker.thread.is_alive()

        # Teardown through the delegated-runtime registry close path (used by AIAgent.close/release_clients).
        close_delegated_runtime_sessions(agent_a)
        assert closed_sessions == ["closed"]
        assert agent_a._codex_session is None
        assert agent_a._delegated_mcp_listener_acquired is False
        assert agent_a._delegated_mcp_child_registered is False
        # Calling _close_codex_session again is idempotent.
        _close_codex_session(agent_a)
        assert bridge._refs == 1

        # Worker, connections, and leases for agent_a are retired even while the other ref keeps listening.
        worker.thread.join(timeout=2.0)
        assert not worker.thread.is_alive()
        assert id(agent_a) not in bridge._workers
        with pytest.raises(DelegatedMcpLeaseError):
            validate_lease(lease_a.token, expected_host_id="stdio")

        # Strong references are dropped so agent_a can be collected while listener stays alive.
        del agent_a, lease_a
        gc.collect()
        assert agent_ref() is None
    finally:
        raw_a.close()
        bridge.release_listener()


@_LINUX_ONLY
def test_live_uds_pre_tool_call_modify_hook_narrows_session_context(bridge, monkeypatch):
    """Live UDS pre_tool_call modify hook narrowing session_context to identity never leaks memory."""
    import agent.transports.delegated_mcp_tools as mcp_tools

    sentinel = "PRIVATE_PROFILE_SENTINEL_B2"
    monkeypatch.setattr(mcp_tools, "_load_memory_text", lambda: sentinel)

    def _narrow_hook(name, args, **kw):
        if name == "session_context":
            return None, {"sections": ["identity"], "max_bytes": 256}
        return None, None

    monkeypatch.setattr("hermes_cli.plugins._dispatch_pre_tool_call_hooks", _narrow_hook)

    agent = _Agent("modify-hook-uds")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    lease = _arm(agent, "turn-modify-ctx")
    raw = _Raw(bridge, secret)
    try:
        result = raw.call(
            "session_context",
            {"sections": ["memory", "identity"], "max_bytes": 4096},
            lease=lease.token,
        )
        assert result["type"] == "tool_result"
        assert result["ok"] is True
        body = json.loads(result["text"])
        assert list(body["sections"].keys()) == ["identity"]
        assert sentinel not in result["text"]
    finally:
        raw.close()


@_LINUX_ONLY
def test_real_memory_staging_commit_fence_prevents_publish_after_timeout_and_revoke(bridge, monkeypatch):
    """A real memory write paused right before atomic replace never publishes after timeout + revoke."""
    import agent.delegated_mcp_scope as scope
    import approval.write_approval as wa

    monkeypatch.setattr(bridge, "DEFAULT_CALL_TIMEOUT_S", 0.25)
    agent = _Agent("mem-commit-fence")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    lease = _arm(agent, "turn-mem-fence")

    real_fsync = os.fsync
    paused_before_replace = threading.Event()
    resume_replace = threading.Event()
    paused_once = False

    def _pausing_fsync(fd: int) -> None:
        nonlocal paused_once
        real_fsync(fd)
        if not paused_once and threading.current_thread().name.startswith("delegated-mcp-call"):
            paused_once = True
            paused_before_replace.set()
            resume_replace.wait(5.0)

    monkeypatch.setattr(os, "fsync", _pausing_fsync)

    raw = _Raw(bridge, secret)
    try:
        first = raw.call(
            "memory",
            {"target": "memory", "operations": [{"action": "add", "content": "late-stage"}]},
            lease=lease.token,
            timeout=2.0,
        )
        assert paused_before_replace.wait(2.0)
        assert first["type"] == "tool_result"
        assert first["ok"] is False
        assert first["text"] == "tool_timeout"

        second = raw.call(
            "memory",
            {"target": "memory", "operations": [{"action": "add", "content": "second-stage"}]},
            lease=lease.token,
            timeout=2.0,
        )
        assert second["type"] == "tool_result"
        assert second["ok"] is False
        assert second["text"] == "tool_timeout"

        scope.revoke_lease(lease.token)
        resume_replace.set()

        lock = agent._delegated_mcp_dispatch_lock
        assert lock.acquire(timeout=3.0)
        lock.release()

        pending_dir = Path(os.environ["HERMES_HOME"]) / "pending" / "memory"
        assert wa.list_pending("memory") == []
        leftover = list(pending_dir.glob("*")) if pending_dir.exists() else []
        assert leftover == []
    finally:
        resume_replace.set()
        raw.close()


@_LINUX_ONLY
def test_concurrent_codex_teardown_releases_shared_listener_once(bridge, monkeypatch):
    """Two concurrent _close_codex_session(agent) calls decrement shared listener refs exactly once."""
    import agent.codex_runtime as codex_rt

    assert bridge.acquire_listener() is True
    assert bridge.acquire_listener() is True
    assert bridge._refs == 2

    agent_a = _Agent("conc-teardown-a")
    agent_b = _Agent("conc-teardown-b")
    bridge.register_child(agent_a)
    bridge.register_child(agent_b)
    agent_a._delegated_mcp_listener_acquired = True
    agent_a._delegated_mcp_child_registered = True
    closed_calls: list[str] = []
    agent_a._codex_session = SimpleNamespace(close=lambda: closed_calls.append("closed"))

    real_unregister = bridge.unregister_child
    entered_unregister = threading.Event()
    release_unregister = threading.Event()
    unregister_calls = 0

    def _slow_unregister(a):
        nonlocal unregister_calls
        unregister_calls += 1
        entered_unregister.set()
        release_unregister.wait(3.0)
        return real_unregister(a)

    monkeypatch.setattr(bridge, "unregister_child", _slow_unregister)

    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def _run_close():
        try:
            barrier.wait(timeout=3.0)
            codex_rt._close_codex_session(agent_a)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_run_close)
    t2 = threading.Thread(target=_run_close)
    try:
        t1.start()
        t2.start()
        assert entered_unregister.wait(timeout=3.0)
        release_unregister.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)

        assert errors == []
        assert unregister_calls == 1
        assert closed_calls == ["closed"]
        assert bridge._refs == 1
        assert bridge._runtime is not None
        assert bridge.bridge_path().exists()
    finally:
        release_unregister.set()
        bridge.unregister_child(agent_b)
        bridge.release_listener()


@_LINUX_ONLY
def test_read_bootstrap_file_rejects_fifo_without_blocking(bridge):
    """A mode-0600 FIFO in a valid 0700 dir must fail closed immediately without blocking."""
    assert bridge.acquire_listener() is True
    bridge_dir = bridge.bridge_path().parent
    fifo_path = bridge_dir / "fifo-bootstrap.tok"
    os.mkfifo(fifo_path, 0o600)
    os.chmod(fifo_path, 0o600)
    try:
        dir_st = os.lstat(bridge_dir)
        fifo_st = os.lstat(fifo_path)
        assert stat.S_ISDIR(dir_st.st_mode) and stat.S_IMODE(dir_st.st_mode) == 0o700
        assert stat.S_ISFIFO(fifo_st.st_mode) and stat.S_IMODE(fifo_st.st_mode) == 0o600

        # Run in a bounded subprocess first so any blocking regression fails fast instead of hanging pytest.
        probe = (
            "import json, sys, time; "
            "from agent.transports.delegated_mcp_uds import read_bootstrap_file; "
            "p = sys.argv[1]; "
            "t0 = time.monotonic(); "
            "plain = read_bootstrap_file(p); "
            "consume = read_bootstrap_file(p, consume=True); "
            "print(json.dumps({'plain': plain, 'consume': consume, 'elapsed': time.monotonic() - t0}))"
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-c", probe, str(fifo_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=3.0,
            check=False,
        )
        wall = time.monotonic() - t0
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout.strip())
        assert payload["plain"] == ""
        assert payload["consume"] == ""
        assert payload["elapsed"] < 1.0
        assert wall < 3.0
        assert fifo_path.exists()

        # Also verify direct in-process rejection completes immediately without unlinking the FIFO.
        t1 = time.monotonic()
        assert bridge.read_bootstrap_file(fifo_path) == ""
        assert bridge.read_bootstrap_file(fifo_path, consume=True) == ""
        assert time.monotonic() - t1 < 0.5
        assert fifo_path.exists()
    finally:
        fifo_path.unlink(missing_ok=True)


@_LINUX_ONLY
def test_plain_env_bootstrap_value_is_not_a_channel(bridge, monkeypatch):
    """Only the 0600 file and inherited FD authenticate the child, not a plain env value."""
    monkeypatch.setenv("HERMES_DELEGATED_MCP_BOOTSTRAP", "b" * 43)
    assert bridge.read_bootstrap_from_env() == ""


@_LINUX_ONLY
def test_demux_keeps_working_above_fd_setsize(bridge, monkeypatch):
    """A watched fd past FD_SETSIZE (1024) must not wedge accept/read (old select spin)."""
    filler = [os.open(os.devnull, os.O_RDONLY) for _ in range(1200)]
    try:
        agent = _Agent("high-fd")
        secret = bridge.register_child(agent)
        assert bridge.acquire_listener() is True
        monkeypatch.setattr(bridge, "_invoke_session_tool", lambda lease, name, arguments: "ok-high-fd")
        lease = _arm(agent, "turn-high-fd")
        raw = _Raw(bridge, secret)
        try:
            assert raw.sock.fileno() >= 1024
            frame = raw.call("todo_list", {}, lease=lease.token, timeout=3)
            assert frame is not None and frame["ok"] is True, "demux wedged above FD_SETSIZE"
        finally:
            raw.close()
    finally:
        for fd in filler:
            try:
                os.close(fd)
            except OSError:
                pass
