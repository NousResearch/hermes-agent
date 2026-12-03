"""Local stdio Unix-socket bridge: filesystem gate, bootstrap, and lease frames.

The parent listens only on an AF_UNIX socket under the Hermes home. These tests
speak that socket directly and do not import the design notes under docs.
"""

from __future__ import annotations

import base64
import contextvars
import hmac
import json
import os
import socket
import stat
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.todo_tool import TodoStore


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


@pytest.fixture
def bridge(_hermetic_environment):
    import agent.transports.delegated_mcp_uds as uds

    for key in (
        "HERMES_DELEGATED_MCP_SOCKET",
        "HERMES_DELEGATED_MCP_BOOTSTRAP",
        "HERMES_DELEGATED_MCP_LEASE",
        "HERMES_TOOLS_TOKEN",
        "HERMES_KANBAN_TASK",
    ):
        os.environ.pop(key, None)
    yield uds
    _shutdown(uds)


def _connect(uds, timeout: float = 2.0) -> socket.socket:
    path = str(uds.bridge_path())
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(path)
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
    text = os.fsdecode(path)
    return text == "bridge.sock" or text.endswith("/bridge.sock") or text.endswith(os.sep + "bridge.sock")


def test_import_does_not_listen(bridge):
    assert not any(
        thread.name == "delegated-mcp-bridge" and thread.is_alive()
        for thread in threading.enumerate()
    )
    source = Path(bridge.__file__).read_text(encoding="utf-8")
    assert "delegated-mcp-tools/poc" not in source
    assert "127.0.0.1" not in source


def test_lstat_modes_and_owner(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    run = home / "run"
    run.mkdir()
    os.chmod(run, 0o755)
    chmod_calls = []
    real_chmod = os.chmod

    def _chmod(path, mode):
        chmod_calls.append((os.fsdecode(path), mode))
        return real_chmod(path, mode)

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
    assert bridge.bridge_path() == bridge_dir / "bridge.sock"
    assert Path.cwd() not in bridge.bridge_path().resolve().parents
    assert families == [socket.AF_UNIX]
    assert bridge._runtime.sock.family == socket.AF_UNIX
    assert chmod_calls == []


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


def test_symlink_sock_refused(bridge, monkeypatch, tmp_path):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    target = tmp_path / "not-sock"
    target.write_text("leave-me", encoding="utf-8")
    link = bridge_dir / "bridge.sock"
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


def test_regular_file_not_unlinked(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    sock_path = bridge_dir / "bridge.sock"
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


def test_foreign_uid_not_unlinked(bridge, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    sock_path = bridge_dir / "bridge.sock"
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


def test_stale_socket_unlinked_when_ours(bridge):
    home = Path(os.environ["HERMES_HOME"])
    bridge_dir = home / "run" / "delegated-mcp"
    bridge_dir.mkdir(parents=True)
    os.chmod(bridge_dir, 0o700)
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(bridge.bridge_path()))
    old_ino = os.lstat(bridge.bridge_path()).st_ino
    stale.close()
    agent = _Agent("stale-owner")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    assert os.lstat(bridge.bridge_path()).st_ino != old_ino
    raw = _Raw(bridge, secret)
    try:
        assert raw.hello["type"] == "hello_ok"
        assert raw.hello["server_id"] != secret
        assert "lease" not in raw.hello
    finally:
        raw.close()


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
    socket_path = "/tmp/delegated-bridge.sock"
    secret = "b" * 43
    client = CodexAppServerClient(
        codex_bin="codex",
        delegated_mcp_socket=socket_path,
        delegated_mcp_bootstrap=secret,
    )
    client._closed = True
    cmd = _Popen.commands[-1]
    env = _Popen.envs[-1]
    prefix = f"mcp_servers.{HERMES_TOOLS_MCP_SERVER_NAME}.env."
    assert f"{prefix}HERMES_DELEGATED_MCP_SOCKET={json.dumps(socket_path)}" in cmd
    assert f"{prefix}HERMES_DELEGATED_MCP_BOOTSTRAP={json.dumps(secret)}" in cmd
    assert "HERMES_DELEGATED_MCP_SOCKET" not in env
    assert "HERMES_DELEGATED_MCP_BOOTSTRAP" not in env
    assert "HERMES_DELEGATED_MCP_LEASE" not in env
    assert "HERMES_TOOLS_TOKEN" not in env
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


def test_lease_set_runs_todo_in_turn_context_while_turn_blocked(bridge, monkeypatch):
    agent = _Agent("todo-agent")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    raw = _Raw(bridge, secret)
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
    modules_before = {name for name in __import__("sys").modules if name.startswith("gateway")}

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


def test_clear_turn1_does_not_drop_turn2(bridge, monkeypatch):
    agent = _Agent("long-lived")
    secret = bridge.register_child(agent)
    assert bridge.acquire_listener() is True
    os.environ["HERMES_DELEGATED_MCP_SOCKET"] = str(bridge.bridge_path())
    os.environ["HERMES_DELEGATED_MCP_BOOTSTRAP"] = secret
    client = bridge.StdioBridgeClient()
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
        lock = agent_a._delegated_mcp_dispatch_lock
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
