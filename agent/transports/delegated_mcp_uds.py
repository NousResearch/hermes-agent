"""Parent Unix-socket bridge for stdio session tools (Linux-only).

Fail-closed rules: the peer uid must equal ``os.geteuid()``, each child presents
its own bootstrap secret, session calls are checked with ``host_id="stdio"``,
and the lease token is never placed in environ. This bridge relies on Linux
``/proc/self/fd`` directory-fd socket binding and ``SO_PEERCRED`` peer
credentials, and fails closed on non-Linux hosts (Windows, macOS, BSD). This
front has no TCP listener and no loopback substitute.
"""

from __future__ import annotations

import atexit
import contextvars
import errno
import hmac
import json
import logging
import os
import queue
import secrets
import selectors
import socket
import stat
import struct
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

SOCKET_ENV = "HERMES_DELEGATED_MCP_SOCKET"
BOOTSTRAP_FILE_ENV = "HERMES_DELEGATED_MCP_BOOTSTRAP_FILE"
BOOTSTRAP_FD_ENV = "HERMES_DELEGATED_MCP_BOOTSTRAP_FD"
DEFAULT_CALL_TIMEOUT_S = 60.0
MAX_FRAME_BYTES = 1 << 20
WRITER_QUEUE_MAX = 16
# Bound on the client's diagnostic frame history. The client lives as long as
# the MCP child process, so keeping every frame would grow without limit.
CLIENT_FRAME_HISTORY_MAX = 128
LIST_CONNECT_BUDGET_S = 1.0
HOST_ID = "stdio"
_BOOTSTRAP_MAX_LEN = 128
_CANCEL_ATTR = "_delegated_mcp_cancel"

_DUMMY_BOOTSTRAP = secrets.token_urlsafe(32)

_state = threading.Lock()
_conn_lock = threading.Lock()
_worker_lock = threading.Lock()
_refs = 0
_runtime: _Runtime | None = None
_conns: list[_Conn] = []
_children: list[tuple[str, weakref.ref, Any, str, contextvars.Context]] = []
_bootstrap_files: dict[Path, tuple[int, Any]] = {}
_workers: dict[int, _Worker] = {}
_atexit_registered = False
_stdio_client_for_tests: StdioBridgeClient | None = None


def _sock_name() -> str:
    """Process-unique socket filename so sibling Hermes processes never collide."""
    return f"bridge-{os.getpid()}.sock"


def _lock_name(sock_name: str) -> str:
    return f"{sock_name}.lock"


def _thread_in_context(
    ctx: contextvars.Context | None,
    target: Callable[..., Any],
    *,
    args: tuple[Any, ...] = (),
    name: str,
) -> threading.Thread:
    """Create a daemon thread bound to *ctx* (or the caller's current ContextVars)."""
    def _build() -> threading.Thread:
        return threading.Thread(
            target=contextvars.copy_context().run,
            args=(target, *args),
            name=name,
            daemon=True,
        )

    if ctx is None:
        return _build()
    return ctx.copy().run(_build)


class _Runtime:
    def __init__(
        self,
        sock: socket.socket,
        path: Path,
        *,
        dev: int,
        ino: int,
        lock_fd: int | None = None,
        lock_path: Path | None = None,
        lock_ino: int | None = None,
    ) -> None:
        self.sock = sock
        self.path = path
        self.dev = dev
        self.ino = ino
        self.lock_fd = lock_fd
        self.lock_path = lock_path
        self.lock_ino = lock_ino
        self.creator_pid = os.getpid()
        self.stop = threading.Event()
        self.thread = _thread_in_context(
            None, _demux, args=(self,), name="delegated-mcp-bridge",
        )


class _Conn:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.buf = bytearray()
        self.outbox: queue.Queue[bytes] = queue.Queue(maxsize=WRITER_QUEUE_MAX)
        self._agent: weakref.ref | None = None
        self.home_key: str | None = None
        self.context: contextvars.Context | None = None
        self.ready = False
        self.closed = False
        self.rejected = False
        self.pending: bytes | None = None

    def agent(self) -> Any:
        ref = self._agent
        return None if ref is None else ref()

    def bind(
        self,
        agent: Any,
        *,
        home_key: str,
        context: contextvars.Context,
    ) -> None:
        self._agent = _agent_ref(agent)
        self.home_key = home_key
        self.context = context
        self.ready = True


class _Worker:
    def __init__(
        self,
        agent: Any,
        *,
        home_key: str,
        context: contextvars.Context,
    ) -> None:
        self.agent_id = id(agent)
        self._agent_ref = _agent_ref(agent)
        self.home_key = home_key
        self.context = context
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.thread = _thread_in_context(
            context, _worker_main, args=(self,), name="delegated-mcp-worker",
        )

    def agent(self) -> Any:
        ref = self._agent_ref
        return None if ref is None else ref()


def bridge_path() -> Path:
    """``<HERMES_HOME>/run/delegated-mcp/bridge-<pid>.sock``. One socket per process."""
    with _state:
        if _runtime is not None:
            return _runtime.path
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "run" / "delegated-mcp" / _sock_name()


def peer_credentials_supported() -> bool:
    """True when this host supports the Linux UDS bridge and peer-uid checks."""
    if not sys.platform.startswith("linux"):
        return False
    if _current_euid() is None:
        return False
    if hasattr(socket, "SO_PEERCRED"):
        return True
    return callable(getattr(socket, "getpeereid", None))


def _peer_uid(conn: socket.socket) -> int | None:
    """Peer uid from ``SO_PEERCRED`` (uid is the second int) or ``getpeereid``."""
    if hasattr(socket, "SO_PEERCRED"):
        try:
            raw = conn.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"),
            )
            _pid, uid, _gid = struct.unpack("3i", raw)
            return int(uid)
        except (OSError, struct.error):
            return None
    getpeereid = getattr(socket, "getpeereid", None)
    if not callable(getpeereid):
        return None
    try:
        return int(getpeereid(conn)[0])
    except OSError:
        return None


def _mkdir_0700(path: Path) -> None:
    """Create ``path`` at mode 0o700 under the existing process umask (never relaxes umask)."""
    os.mkdir(path, 0o700)


def _ensure_dir(path: Path, *, require_mode: bool) -> bool:
    """Create ``path`` at 0700 only when ``lstat`` says it is absent. Never chmod."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        try:
            _mkdir_0700(path)
        except FileExistsError:
            pass
        except OSError:
            return False
        try:
            st = os.lstat(path)
        except OSError:
            return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    euid = _current_euid()
    if euid is None or st.st_uid != euid:
        return False
    if require_mode and stat.S_IMODE(st.st_mode) != 0o700:
        return False
    return True


def _current_euid() -> int | None:
    getter = getattr(os, "geteuid", None)
    return getter() if callable(getter) else None


def _socket_owned(st: os.stat_result) -> bool:
    euid = _current_euid()
    return euid is not None and stat.S_ISSOCK(st.st_mode) and st.st_uid == euid


def _socket_mode_ok(st: os.stat_result) -> bool:
    return _socket_owned(st) and stat.S_IMODE(st.st_mode) == 0o600


def _acquire_socket_lock(dir_fd: int, sock_name: str) -> tuple[int, int] | None:
    """Acquire an exclusive non-blocking flock guarding *sock_name* inside *dir_fd*."""
    try:
        import fcntl
    except ImportError:
        return None
    name = _lock_name(sock_name)
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    cloexec = getattr(os, "O_CLOEXEC", 0)
    if cloexec:
        flags |= cloexec
    try:
        fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        euid = _current_euid()
        fst = os.fstat(fd)
        if euid is None or not stat.S_ISREG(fst.st_mode) or fst.st_uid != euid:
            os.close(fd)
            return None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        lst = os.lstat(name, dir_fd=dir_fd)
        if stat.S_ISLNK(lst.st_mode) or lst.st_dev != fst.st_dev or lst.st_ino != fst.st_ino:
            os.close(fd)
            return None
        return fd, fst.st_ino
    except OSError:
        try:
            os.close(fd)
        except OSError:
            pass
        return None


def _socket_is_live(dir_fd: int, sock_name: str) -> bool:
    """Probe whether an existing Unix socket has an active listener (fail-closed)."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.setblocking(False)
        try:
            probe.connect(f"/proc/self/fd/{dir_fd}/{sock_name}")
            return True
        except ConnectionRefusedError:
            return False
        except FileNotFoundError:
            return False
        except OSError as exc:
            if exc.errno in (errno.ECONNREFUSED, errno.ENOENT):
                return False
            # EAGAIN / EINPROGRESS / EPERM / unknown error: treat as live (fail closed).
            return True
    finally:
        try:
            probe.close()
        except OSError:
            pass


def _clear_stale_socket(dir_fd: int, sock_name: str) -> bool:
    """Unlink a socket only when ``lstat`` proves our uid AND a liveness probe confirms it is dead."""
    try:
        st = os.lstat(sock_name, dir_fd=dir_fd)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not _socket_owned(st):
        return False
    if _socket_is_live(dir_fd, sock_name):
        return False
    try:
        os.unlink(sock_name, dir_fd=dir_fd)
    except OSError:
        return False
    return True


def _chmod_socket(dir_fd: int, sock_name: str) -> tuple[int, int] | None:
    """Tighten the bound Unix socket pathname to 0o600 without touching process umask.

    Verifies via ``lstat`` inside the already-validated ``0o700`` ``dir_fd`` that
    the entry is an owned non-symlink socket before and after ``os.chmod`` and
    that its ``(st_dev, st_ino)`` did not change.
    """
    st_before = os.lstat(sock_name, dir_fd=dir_fd)
    if stat.S_ISLNK(st_before.st_mode) or not _socket_owned(st_before):
        return None
    os.chmod(sock_name, 0o600, dir_fd=dir_fd)
    st = os.lstat(sock_name, dir_fd=dir_fd)
    if st.st_dev != st_before.st_dev or st.st_ino != st_before.st_ino:
        return None
    if not _socket_mode_ok(st):
        _unlink_owned_name(dir_fd, sock_name, expected_dev=st.st_dev, expected_ino=st.st_ino)
        return None
    return st.st_dev, st.st_ino


def _unlink_owned_name(
    dir_fd: int,
    sock_name: str,
    *,
    expected_dev: int | None = None,
    expected_ino: int | None = None,
) -> None:
    try:
        st = os.lstat(sock_name, dir_fd=dir_fd)
    except OSError:
        return
    if not _socket_owned(st):
        return
    if expected_dev is not None and st.st_dev != expected_dev:
        return
    if expected_ino is not None and st.st_ino != expected_ino:
        return
    try:
        os.unlink(sock_name, dir_fd=dir_fd)
    except OSError:
        pass


def _create_socket(
    dir_fd: int,
    sock_name: str,
    path: Path,
    *,
    lock_fd: int | None,
    lock_path: Path | None,
    lock_ino: int | None,
) -> _Runtime | None:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ready = False
    bound_dev: int | None = None
    bound_ino: int | None = None
    try:
        # Bind inside the validated 0o700 dir under the existing process umask
        # (never mutate process-global umask), then chmod + lstat verify 0o600.
        sock.bind(f"/proc/self/fd/{dir_fd}/{sock_name}")
        identity = _chmod_socket(dir_fd, sock_name)
        if identity is None:
            return None
        bound_dev, bound_ino = identity
        sock.listen(16)
        sock.setblocking(False)
        ready = True
        return _Runtime(
            sock,
            path,
            dev=bound_dev,
            ino=bound_ino,
            lock_fd=lock_fd,
            lock_path=lock_path,
            lock_ino=lock_ino,
        )
    except OSError:
        if bound_dev is not None and bound_ino is not None:
            _unlink_owned_name(dir_fd, sock_name, expected_dev=bound_dev, expected_ino=bound_ino)
        return None
    finally:
        if not ready:
            try:
                sock.close()
            except OSError:
                pass


def _open_private_dir_fd(dir_path: Path, *, create: bool) -> int | None:
    """Open *dir_path* with ``O_DIRECTORY|O_NOFOLLOW`` and verify euid ownership + mode 0o700."""
    if create:
        if not _ensure_dir(dir_path.parent, require_mode=False):
            return None
        if not _ensure_dir(dir_path, require_mode=True):
            return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cloexec = getattr(os, "O_CLOEXEC", 0)
    if cloexec:
        flags |= cloexec
    if not (flags & os.O_NOFOLLOW) or not (flags & os.O_DIRECTORY):
        return None
    try:
        dir_fd = os.open(os.fspath(dir_path), flags)
    except OSError:
        return None
    try:
        st = os.fstat(dir_fd)
        euid = _current_euid()
        if (
            euid is None
            or not stat.S_ISDIR(st.st_mode)
            or st.st_uid != euid
            or stat.S_IMODE(st.st_mode) != 0o700
        ):
            os.close(dir_fd)
            return None
        return dir_fd
    except OSError:
        try:
            os.close(dir_fd)
        except OSError:
            pass
        return None


def _bind_listener() -> _Runtime | None:
    sock_name = _sock_name()
    from hermes_constants import get_hermes_home

    path = Path(get_hermes_home()) / "run" / "delegated-mcp" / sock_name
    dir_fd = _open_private_dir_fd(path.parent, create=True)
    if dir_fd is None:
        return None
    lock_fd: int | None = None
    lock_ino: int | None = None
    lock_path = path.parent / _lock_name(sock_name)
    runtime: _Runtime | None = None
    try:
        lock_pair = _acquire_socket_lock(dir_fd, sock_name)
        if lock_pair is None:
            return None
        lock_fd, lock_ino = lock_pair
        if not _clear_stale_socket(dir_fd, sock_name):
            return None
        runtime = _create_socket(
            dir_fd,
            sock_name,
            path,
            lock_fd=lock_fd,
            lock_path=lock_path,
            lock_ino=lock_ino,
        )
        return runtime
    finally:
        os.close(dir_fd)
        if runtime is None and lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass


def _unlink_ours(runtime: _Runtime) -> None:
    """Unlink only the exact socket (dev, ino) owned by *runtime*, then release its lock."""
    try:
        try:
            st = os.lstat(runtime.path)
        except OSError:
            st = None
        if st is not None and _socket_owned(st) and st.st_dev == runtime.dev and st.st_ino == runtime.ino:
            try:
                os.unlink(runtime.path)
            except OSError:
                pass
    finally:
        if runtime.lock_path is not None and runtime.lock_ino is not None:
            try:
                lst = os.lstat(runtime.lock_path)
                euid = _current_euid()
                if (
                    euid is not None
                    and not stat.S_ISLNK(lst.st_mode)
                    and stat.S_ISREG(lst.st_mode)
                    and lst.st_uid == euid
                    and lst.st_ino == runtime.lock_ino
                ):
                    os.unlink(runtime.lock_path)
            except OSError:
                pass
        if runtime.lock_fd is not None:
            try:
                os.close(runtime.lock_fd)
            except OSError:
                pass
            runtime.lock_fd = None


def _stop_worker(worker: _Worker) -> None:
    worker.stop.set()
    try:
        worker.queue.put_nowait(None)
    except queue.Full:
        try:
            worker.queue.get_nowait()
        except queue.Empty:
            pass
        try:
            worker.queue.put_nowait(None)
        except queue.Full:
            pass


def _stop_workers() -> None:
    with _worker_lock:
        workers = list(_workers.values())
        _workers.clear()
    for worker in workers:
        _stop_worker(worker)


def _shutdown_runtime(runtime: _Runtime) -> None:
    runtime.stop.set()
    try:
        runtime.sock.close()
    except OSError:
        pass
    thread = runtime.thread
    if thread.is_alive() and threading.current_thread() is not thread:
        thread.join(timeout=3)
    _stop_workers()
    with _conn_lock:
        conns = list(_conns)
        _conns.clear()
    for conn in conns:
        conn.closed = True
        conn._agent = None
        conn.context = None
        try:
            conn.sock.close()
        except OSError:
            pass
    _unlink_ours(runtime)


def _atexit_release() -> None:
    global _refs
    pid = os.getpid()
    with _state:
        stale_files = [path for path, (owner_pid, _ref) in list(_bootstrap_files.items()) if owner_pid == pid]
        for path in stale_files:
            _bootstrap_files.pop(path, None)
        should_release = _runtime is None or pid == _runtime.creator_pid
        if should_release:
            _refs = min(_refs, 1)
    for path in stale_files:
        _unlink_bootstrap_path(path)
    if should_release:
        release_listener()


def acquire_listener() -> bool:
    """Listen on the bridge socket. False leaves session tools unregistered."""
    global _refs, _runtime, _atexit_registered
    if not peer_credentials_supported():
        return False
    with _state:
        if _refs > 0 and _runtime is not None:
            _refs += 1
            return True
        runtime = _bind_listener()
        if runtime is None:
            return False
        _runtime = runtime
        _refs += 1
        if not _atexit_registered:
            atexit.register(_atexit_release)
            _atexit_registered = True
        runtime.thread.start()
        return True


def release_listener() -> None:
    """Drop one listener ref. The last ref unlinks a socket we still own."""
    global _refs, _runtime
    with _state:
        if _refs <= 0 or _runtime is None:
            _refs = 0
            return
        _refs -= 1
        if _refs > 0:
            return
        runtime = _runtime
        _runtime = None
    _shutdown_runtime(runtime)


def _agent_ref(agent: Any) -> Any:
    """Weakref when the object allows it. Otherwise a strong thunk."""
    try:
        return weakref.ref(agent)
    except TypeError:
        return lambda: agent


def register_child(agent: Any) -> str:
    """Mint a 256-bit bootstrap secret bound to ``agent`` and its trusted profile context.

    Captures the caller's ``hermes_home_key()`` and ``ContextVars`` at
    registration time so worker threads validate and dispatch named-profile
    leases under the agent's trusted home rather than the process default.
    """
    from hermes_constants import hermes_home_key

    secret = secrets.token_urlsafe(32)
    home_key = hermes_home_key()
    reg_context = contextvars.copy_context()
    with _state:
        # The registry holds the agent until unregister. Connections and workers
        # keep only weakrefs, so retiring a child releases strong ownership.
        _children.append((secret, _agent_ref(agent), agent, home_key, reg_context))
    return secret


def unregister_child(agent: Any) -> None:
    """Unregister *agent* and retire its worker, bridge connections, bootstrap files, and active leases."""
    stale_files: list[Path] = []
    with _state:
        _children[:] = [row for row in _children if row[2] is not agent]
        for path, (_pid, owner_ref) in list(_bootstrap_files.items()):
            owner = owner_ref() if callable(owner_ref) else None
            if owner is agent or (owner_ref is not None and owner is None):
                _bootstrap_files.pop(path, None)
                stale_files.append(path)
    for path in stale_files:
        _unlink_bootstrap_path(path)

    retired_workers: list[_Worker] = []
    with _worker_lock:
        for key, worker in list(_workers.items()):
            w_agent = worker.agent()
            if w_agent is agent or w_agent is None:
                retired_workers.append(_workers.pop(key))
    for worker in retired_workers:
        _stop_worker(worker)

    with _conn_lock:
        bound_conns = [conn for conn in _conns if conn.agent() is agent or conn.agent() is None]
    for conn in bound_conns:
        _drop(conn)

    from agent.delegated_mcp_scope import purge_agent_leases

    purge_agent_leases(agent)
    if getattr(agent, "_delegated_mcp_lease", None) is not None:
        try:
            agent._delegated_mcp_lease = None
        except (AttributeError, TypeError):
            pass


def _bootstrap_comparable(presented: Any) -> bool:
    # hmac.compare_digest rejects a non-ASCII str. Same cap as the lease scan.
    return (
        isinstance(presented, str)
        and len(presented) <= _BOOTSTRAP_MAX_LEN
        and presented.isascii()
    )


def _digest(left: str, right: str) -> bool:
    """One compare. A TypeError is a miss so the rest of the scan still runs."""
    try:
        return bool(hmac.compare_digest(left, right))
    except TypeError:
        return False


def _match_bootstrap_entry(
    presented: Any,
) -> tuple[Any, str, contextvars.Context] | None:
    """Scan every registered secret, then one dummy. No early exit on a hit."""
    with _state:
        snapshot = list(_children)
    valid = _bootstrap_comparable(presented)
    hits: list[tuple[weakref.ref, str, contextvars.Context]] = []
    for secret, ref, _agent, home_key, reg_context in snapshot:
        if valid and isinstance(presented, str):
            if _digest(presented, secret):
                hits.append((ref, home_key, reg_context))
        else:
            _digest(_DUMMY_BOOTSTRAP, secret)
    _digest(_DUMMY_BOOTSTRAP, _DUMMY_BOOTSTRAP)
    if not valid or len(hits) != 1:
        return None
    ref, home_key, reg_context = hits[0]
    agent = ref()
    if agent is None:
        return None
    return agent, home_key, reg_context


def _match_bootstrap(presented: Any) -> Any:
    """Return the registered agent matching *presented*, or ``None``."""
    matched = _match_bootstrap_entry(presented)
    return None if matched is None else matched[0]


def _transmit(sock: socket.socket, data: bytes) -> int | None:
    """One non-blocking send. A patched sender may return None once it accepts ``data``."""
    return sock.send(data)


def _apply_send(conn: _Conn, data: bytes) -> bool:
    """Write ``data`` without blocking. False parks the unsent tail on this connection."""
    try:
        sent = _transmit(conn.sock, data)
    except BlockingIOError:
        conn.pending = data
        return False
    except OSError:
        _drop(conn)
        return False
    if sent is None or sent >= len(data):
        conn.pending = None
        return True
    sent = max(sent, 0)
    conn.pending = data[sent:]
    return False


def _write_direct(conn: _Conn, payload: dict) -> None:
    if conn.closed:
        return
    data = (json.dumps(payload) + "\n").encode()
    if conn.pending:
        try:
            conn.outbox.put_nowait(data)
        except queue.Full:
            return
        return
    _apply_send(conn, data)


def _enqueue_out(conn: _Conn, payload: dict) -> None:
    if conn.closed:
        return
    data = (json.dumps(payload) + "\n").encode()
    try:
        conn.outbox.put_nowait(data)
    except queue.Full:
        return


def _error(conn: _Conn, call_id: Any, code: str, *, direct: bool = False) -> None:
    payload = {"type": "error", "id": call_id, "code": code, "message": code}
    if direct:
        _write_direct(conn, payload)
    else:
        _enqueue_out(conn, payload)


def _result(conn: _Conn, call_id: Any, *, ok: bool, text: str) -> None:
    _enqueue_out(conn, {"type": "tool_result", "id": call_id, "ok": ok, "text": text})


def _drop(conn: _Conn) -> None:
    if conn.closed:
        return
    conn.closed = True
    conn._agent = None
    conn.context = None
    try:
        conn.sock.shutdown(socket.SHUT_WR)
    except OSError:
        pass
    try:
        conn.sock.close()
    except OSError:
        pass
    with _conn_lock:
        if conn in _conns:
            _conns.remove(conn)


def _hello(conn: _Conn, frame: dict) -> None:
    matched = _match_bootstrap_entry(frame.get("bootstrap"))
    if matched is None:
        _error(conn, None, "bootstrap_rejected", direct=True)
        _drop(conn)
        return
    agent, home_key, reg_context = matched
    conn.bind(agent, home_key=home_key, context=reg_context)
    _ensure_worker(agent, home_key=home_key, context=reg_context)
    body: dict[str, Any] = {"type": "hello_ok", "server_id": secrets.token_hex(8)}
    lease = getattr(agent, "_delegated_mcp_lease", None)
    token = getattr(lease, "token", None) if lease is not None else None
    if isinstance(token, str) and token:
        body["lease"] = token
    _write_direct(conn, body)


def _ensure_worker(
    agent: Any,
    *,
    home_key: str,
    context: contextvars.Context,
) -> _Worker:
    with _worker_lock:
        worker = _workers.get(id(agent))
        if worker is not None and worker.thread.is_alive() and worker.agent() is agent:
            worker.home_key = home_key
            worker.context = context
            return worker
        worker = _Worker(agent, home_key=home_key, context=context)
        _workers[id(agent)] = worker
        worker.thread.start()
        return worker


def _enqueue_call(conn: _Conn, frame: dict) -> None:
    agent = conn.agent()
    if agent is None or conn.home_key is None or conn.context is None:
        _error(conn, frame.get("id"), "lease_revoked")
        return
    arguments = frame.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    item = {
        "conn": conn,
        "id": frame.get("id"),
        "name": frame.get("name"),
        "arguments": arguments,
        "lease": frame.get("lease"),
        "cancel": threading.Event(),
    }
    worker = _ensure_worker(agent, home_key=conn.home_key, context=conn.context)
    try:
        worker.queue.put_nowait(item)
    except queue.Full:
        _error(conn, frame.get("id"), "session_tool_unavailable")


def _handle_line(conn: _Conn, line: bytes) -> None:
    try:
        frame = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        _error(conn, None, "bootstrap_rejected", direct=True)
        _drop(conn)
        return
    if not isinstance(frame, dict):
        _error(conn, None, "bootstrap_rejected", direct=True)
        _drop(conn)
        return
    if not conn.ready:
        if frame.get("type") != "hello":
            _error(conn, None, "bootstrap_rejected", direct=True)
            _drop(conn)
            return
        _hello(conn, frame)
        return
    if frame.get("type") == "tool_call":
        _enqueue_call(conn, frame)


def _fail_frame(conn: _Conn) -> None:
    _error(conn, None, "frame_too_large", direct=True)
    _drop(conn)


def _read_conn(conn: _Conn) -> None:
    try:
        _read_conn_body(conn)
    except Exception:
        # One bad frame must not kill the process-wide accept loop.
        logger.debug("delegated_mcp_uds read failed", exc_info=True)
        _drop(conn)


def _read_conn_body(conn: _Conn) -> None:
    if conn.closed:
        return
    if conn.rejected:
        try:
            chunk = conn.sock.recv(65536)
        except BlockingIOError:
            return
        except TimeoutError:
            return
        except OSError:
            _drop(conn)
            return
        _drop(conn)
        return
    try:
        chunk = conn.sock.recv(65536)
    except BlockingIOError:
        return
    except TimeoutError:
        return
    except OSError:
        _drop(conn)
        return
    if not chunk:
        _drop(conn)
        return
    conn.buf.extend(chunk)
    if b"\n" not in conn.buf and len(conn.buf) > MAX_FRAME_BYTES:
        _fail_frame(conn)
        return
    while b"\n" in conn.buf and not conn.closed:
        index = conn.buf.find(b"\n")
        if index > MAX_FRAME_BYTES:
            _fail_frame(conn)
            return
        line = bytes(conn.buf[:index])
        del conn.buf[: index + 1]
        if not line:
            continue
        _handle_line(conn, line)


def _accept(runtime: _Runtime) -> None:
    try:
        sock, _addr = runtime.sock.accept()
    except OSError:
        return
    # accept does not inherit the listener's O_NONBLOCK. A blocking send on
    # this fd would stall every other child on the demux thread.
    try:
        sock.setblocking(False)
    except OSError:
        try:
            sock.close()
        except OSError:
            pass
        return
    uid = _peer_uid(sock)
    euid = _current_euid()
    if uid is None or euid is None or uid != euid:
        # Keep the fd until the peer writes, then close with no reply. An
        # immediate close resets the peer instead of an empty read.
        conn = _Conn(sock)
        conn.rejected = True
        with _conn_lock:
            _conns.append(conn)
        return
    conn = _Conn(sock)
    with _conn_lock:
        _conns.append(conn)


def _drain_conn(conn: _Conn) -> None:
    while not conn.closed:
        if conn.pending:
            data = conn.pending
        else:
            try:
                data = conn.outbox.get_nowait()
            except queue.Empty:
                return
        if not _apply_send(conn, data):
            return


def _drain_all() -> None:
    with _conn_lock:
        conns = list(_conns)
    for conn in conns:
        if conn.closed:
            continue
        try:
            _drain_conn(conn)
        except Exception:
            logger.debug("delegated_mcp_uds drain failed", exc_info=True)
            _drop(conn)


def _demux(runtime: _Runtime) -> None:
    # ``select.select`` raises ValueError once any watched fd number reaches
    # FD_SETSIZE (1024), and retrying the same watch list would spin a core
    # forever. ``selectors.DefaultSelector`` uses epoll on this Linux-only
    # transport, so a busy process with high fd numbers keeps working.
    selector = selectors.DefaultSelector()
    watched: list[socket.socket] = []
    try:
        while not runtime.stop.is_set():
            _drain_all()
            if runtime.stop.is_set():
                break
            with _conn_lock:
                conns = [conn for conn in _conns if not conn.closed]
            sockets = [runtime.sock, *[conn.sock for conn in conns]]
            if sockets != watched:
                for sock in watched:
                    try:
                        selector.unregister(sock)
                    except (KeyError, ValueError):
                        pass
                for sock in sockets:
                    try:
                        selector.register(sock, selectors.EVENT_READ)
                    except (KeyError, ValueError, OSError):
                        logger.debug("delegated_mcp_uds demux cannot watch fd", exc_info=True)
                watched = sockets
            try:
                events = selector.select(0.05)
            except (OSError, ValueError):
                if runtime.stop.is_set():
                    break
                # A socket was closed under us; rebuild the watch set next pass.
                for sock in watched:
                    try:
                        selector.unregister(sock)
                    except (KeyError, ValueError):
                        pass
                watched = []
                continue
            if runtime.stop.is_set():
                break
            readable = {key.fileobj for key, _mask in events}
            if runtime.sock in readable:
                try:
                    _accept(runtime)
                except Exception:
                    logger.debug("delegated_mcp_uds accept failed", exc_info=True)
                    continue
            for conn in conns:
                if conn.closed or conn.sock not in readable:
                    continue
                _read_conn(conn)
    finally:
        selector.close()


def _dispatch_lock(agent: Any) -> threading.Lock:
    lock = getattr(agent, "_delegated_mcp_dispatch_lock", None)
    if type(lock) is not type(threading.Lock()):
        lock = threading.Lock()
        agent._delegated_mcp_dispatch_lock = lock
    return lock


def _invoke_session_tool(lease: Any, name: Any, arguments: Any) -> str:
    from agent.transports.delegated_mcp_tools import invoke_session_tool

    return invoke_session_tool(name, arguments, lease)


def _publish_call_cancel(agent: Any, lease: Any, cancel: threading.Event) -> None:
    """Hand this call's event to the body before the tool runs."""
    for owner in (agent, lease):
        if owner is None:
            continue
        try:
            setattr(owner, _CANCEL_ATTR, cancel)
        except (AttributeError, TypeError):
            continue


def _clear_call_cancel(agent: Any, lease: Any, cancel: threading.Event) -> None:
    for owner in (agent, lease):
        if owner is None:
            continue
        try:
            if getattr(owner, _CANCEL_ATTR, None) is cancel:
                setattr(owner, _CANCEL_ATTR, None)
        except (AttributeError, TypeError):
            continue


def _worker_main(worker: _Worker) -> None:
    try:
        while not worker.stop.is_set():
            try:
                item = worker.queue.get(timeout=0.2)
            except queue.Empty:
                if worker.agent() is None:
                    return
                continue
            if item is None:
                return
            agent = worker.agent()
            if agent is None:
                _error(item["conn"], item["id"], "lease_revoked")
                return
            _run_call(
                agent,
                item,
                expected_home_key=worker.home_key,
                worker_context=worker.context,
            )
    finally:
        with _worker_lock:
            if _workers.get(worker.agent_id) is worker:
                _workers.pop(worker.agent_id, None)


def _run_call(
    agent: Any,
    item: dict,
    *,
    expected_home_key: str | None = None,
    worker_context: contextvars.Context | None = None,
) -> None:
    conn = item["conn"]
    call_id = item["id"]
    lock = _dispatch_lock(agent)
    # Quarantine dispatch ownership while any earlier timed-out body is still
    # unwinding: a new call cannot overtake or overlap an in-flight mutation.
    if not lock.acquire(timeout=DEFAULT_CALL_TIMEOUT_S):
        _result(conn, call_id, ok=False, text="tool_timeout")
        return
    lock_transferred = False
    lease = None
    cancel: threading.Event | None = None
    try:
        try:
            from agent.delegated_mcp_scope import DelegatedMcpLeaseError, validate_lease

            lease = validate_lease(
                item["lease"],
                expected_host_id=HOST_ID,
                expected_home_key=expected_home_key,
                tool_name=item["name"] if isinstance(item.get("name"), str) else None,
            )
        except DelegatedMcpLeaseError:
            _error(conn, call_id, "lease_revoked")
            return
        ref = lease.agent_ref()
        if ref is None or getattr(ref, "_current_turn_id", None) != lease.turn_id:
            _error(conn, call_id, "lease_revoked")
            return
        if ref is not agent:
            _error(conn, call_id, "session_mismatch")
            return
        box: dict[str, Any] = {}
        done = threading.Event()
        cancel = item["cancel"]
        # Publish before invoke. The body waits on this Event; clearing the
        # attribute afterward happens only after _body genuinely exits.
        _publish_call_cancel(agent, lease, cancel)

        def _body() -> None:
            from tools.context import set_interrupt

            tid = threading.current_thread().ident
            try:
                if cancel.is_set():
                    return
                box["text"] = _invoke_session_tool(lease, item["name"], item["arguments"])
                if cancel.is_set():
                    return
            except Exception as exc:  # health: allow BLE001 -- worker thread captures exception and converts it to a public error code
                box["error"] = exc
            finally:
                set_interrupt(False, thread_id=tid)
                _clear_call_cancel(agent, lease, cancel)
                done.set()
                # Release serialization ownership ONLY after the body exits so a
                # timed-out handler can never race a subsequent call.
                lock.release()

        from tools.context import set_interrupt

        body_thread = _thread_in_context(
            worker_context, _body, name="delegated-mcp-call",
        )
        body_thread.start()
        lock_transferred = True
        if not done.wait(DEFAULT_CALL_TIMEOUT_S):
            cancel.set()
            if body_thread.ident is not None:
                set_interrupt(True, thread_id=body_thread.ident, reason="tool_timeout")
            _result(conn, call_id, ok=False, text="tool_timeout")
            return
        if "error" in box:
            _result(conn, call_id, ok=False, text="session_tool_unavailable")
            return
        text = box.get("text")
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        _result(conn, call_id, ok=True, text=text)
    finally:
        if not lock_transferred:
            if cancel is not None:
                _clear_call_cancel(agent, lease, cancel)
            lock.release()


def enqueue_lease_frame(agent: Any, lease: Any, *, clear: bool) -> None:
    """Unicast one lease frame. A full writer queue drops the frame and does not raise."""
    token = getattr(lease, "token", None)
    if not isinstance(token, str):
        return
    payload = {"type": "lease_clear" if clear else "lease_set", "lease": token}
    data = (json.dumps(payload) + "\n").encode()
    with _conn_lock:
        conns = list(_conns)
    for conn in conns:
        if conn.closed or conn.agent() is not agent:
            continue
        try:
            conn.outbox.put_nowait(data)
        except queue.Full:
            continue


def _notify_stdio_lease_set(agent: Any, lease: Any) -> None:
    enqueue_lease_frame(agent, lease, clear=False)


def _notify_stdio_lease_clear(agent: Any, lease: Any) -> None:
    enqueue_lease_frame(agent, lease, clear=True)


def _unlink_bootstrap_path(path: Path) -> None:
    """Unlink a regular bootstrap file we own without following symlinks."""
    try:
        st = os.lstat(path)
    except OSError:
        return
    euid = _current_euid()
    if euid is None or stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_uid != euid:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def cleanup_bootstrap_file(path: Path | str | None) -> None:
    """Remove a parent-owned bootstrap token file and stop tracking it."""
    if not path:
        return
    target = Path(path)
    with _state:
        _bootstrap_files.pop(target, None)
    _unlink_bootstrap_path(target)


def write_bootstrap_file(
    secret: str,
    *,
    dir_path: Path | str | None = None,
    agent: Any = None,
) -> Path:
    """Create a parent-owned mode-0600 bootstrap token file inside a validated 0o700 directory.

    Uses ``O_CREAT|O_EXCL|O_NOFOLLOW`` with mode ``0o600`` and verifies ``fstat``
    ownership and permissions before writing the secret. Stays readable across
    all MCP child spawns for the parent session and is unlinked on
    ``cleanup_bootstrap_file()``, ``unregister_child()``, and ``atexit``.
    """
    global _atexit_registered
    if not _bootstrap_comparable(secret) or not secret:
        raise ValueError("invalid delegated MCP bootstrap secret")
    target_dir = Path(dir_path) if dir_path is not None else bridge_path().parent
    dir_fd = _open_private_dir_fd(target_dir, create=True)
    if dir_fd is None:
        raise OSError("delegated MCP directory unavailable or has unsafe permissions")
    name = f"bootstrap-{os.getpid()}-{secrets.token_hex(12)}.tok"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    cloexec = getattr(os, "O_CLOEXEC", 0)
    if cloexec:
        flags |= cloexec
    fd: int | None = None
    created = False
    try:
        fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
        created = True
        os.fchmod(fd, 0o600)
        fst = os.fstat(fd)
        euid = _current_euid()
        if (
            euid is None
            or not stat.S_ISREG(fst.st_mode)
            or fst.st_uid != euid
            or stat.S_IMODE(fst.st_mode) != 0o600
        ):
            raise OSError("delegated MCP bootstrap file failed permission verification")
        data = secret.encode("ascii")
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write on delegated MCP bootstrap file")
            view = view[written:]
        os.close(fd)
        fd = None
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                os.unlink(name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        os.close(dir_fd)

    token_path = target_dir / name
    with _state:
        owner_ref: Any = _agent_ref(agent) if agent is not None else None
        if owner_ref is None:
            for row_secret, row_ref, _strong, _hk, _ctx in _children:
                if _digest(secret, row_secret):
                    owner_ref = row_ref
                    break
        _bootstrap_files[token_path] = (os.getpid(), owner_ref)
        if not _atexit_registered:
            atexit.register(_atexit_release)
            _atexit_registered = True
    return token_path


def read_bootstrap_file(path: str | os.PathLike[str], *, consume: bool = False) -> str:
    """Validate and read a mode-0600 bootstrap token file inside a 0o700 directory (fail-closed).

    Opens with ``O_RDONLY|O_NOFOLLOW|O_NONBLOCK`` (when available) and checks
    ``fstat`` (``S_ISREG``, ``st_uid == euid``, mode ``0o600``, ``st_nlink == 1``)
    before reading so symlinks, FIFOs, and other non-regular files fail closed
    immediately without blocking. By default leaves the file on disk
    (``consume=False``) so multi-spawn MCP clients (such as Codex launching
    separate MCP processes for thread startup and status/discovery) can all
    authenticate until parent teardown unlinks it.
    """
    if not path:
        return ""
    target = Path(path)
    if not target.name or target.name in (".", ".."):
        return ""
    dir_fd = _open_private_dir_fd(target.parent, create=False)
    if dir_fd is None:
        return ""
    flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd: int | None = None
    owned_regular = False
    try:
        try:
            fd = os.open(target.name, flags, dir_fd=dir_fd)
        except OSError:
            return ""
        fst = os.fstat(fd)
        euid = _current_euid()
        if euid is None or not stat.S_ISREG(fst.st_mode) or fst.st_uid != euid:
            return ""
        owned_regular = True
        if (
            stat.S_IMODE(fst.st_mode) != 0o600
            or fst.st_nlink != 1
            or fst.st_size > _BOOTSTRAP_MAX_LEN + 2
        ):
            return ""
        chunks: list[bytes] = []
        total = 0
        while total <= _BOOTSTRAP_MAX_LEN:
            chunk = os.read(fd, (_BOOTSTRAP_MAX_LEN + 1) - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > _BOOTSTRAP_MAX_LEN:
            return ""
        try:
            secret = b"".join(chunks).decode("ascii").strip()
        except UnicodeDecodeError:
            return ""
        if not secret or not _bootstrap_comparable(secret):
            return ""
        return secret
    except OSError:
        return ""
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if consume and owned_regular:
            try:
                os.unlink(target.name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def read_bootstrap_from_env(
    *,
    consume_file: bool = False,
    pop_file_env: bool = True,
    consume_fd: bool = True,
) -> str:
    """Read the per-child bootstrap secret from a mode-0600 token file or an inherited FD.

    When ``HERMES_DELEGATED_MCP_BOOTSTRAP_FILE`` is set, pops the env var from
    the child's environment (when ``pop_file_env=True``), opens with
    ``O_NOFOLLOW|O_NONBLOCK``, verifies ``fstat`` ownership/mode
    ``0o600``/regular-file/``st_nlink==1``, and reads the secret (failing closed
    without falling back if the file is missing, non-regular, or invalid). Unlinks the file only if ``consume_file=True``; normally
    the parent unlinks it on close, ``unregister_child()``, or ``atexit``.

    There is deliberately no plain-environment channel: a secret exported as an
    env var lands in ``/proc/<pid>/environ`` and is inherited by every process
    the session spawns, including model-chosen shell commands.
    """
    raw_file = (
        os.environ.pop(BOOTSTRAP_FILE_ENV, "")
        if pop_file_env
        else os.environ.get(BOOTSTRAP_FILE_ENV, "")
    )
    if raw_file:
        return read_bootstrap_file(raw_file, consume=consume_file)
    raw_fd = (
        os.environ.pop(BOOTSTRAP_FD_ENV, "")
        if consume_fd
        else os.environ.get(BOOTSTRAP_FD_ENV, "")
    )
    if raw_fd:
        try:
            fd = int(raw_fd)
        except ValueError:
            return ""
        if fd <= 2:
            return ""
        chunks: list[bytes] = []
        total = 0
        try:
            while total <= _BOOTSTRAP_MAX_LEN:
                chunk = os.read(fd, (_BOOTSTRAP_MAX_LEN + 1) - total)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
        except OSError:
            return ""
        finally:
            try:
                os.close(fd)
            except OSError:
                pass
        if total > _BOOTSTRAP_MAX_LEN:
            return ""
        try:
            return b"".join(chunks).decode("ascii").strip()
        except UnicodeDecodeError:
            return ""
    return ""


def _connect_unix_socket(sock: socket.socket, path: str) -> None:
    """Connect *sock* to *path*, using ``/proc/self/fd`` on Linux when *path* exceeds sun_path limits."""
    if sys.platform.startswith("linux") and len(path.encode("utf-8")) >= 100:
        sock_path = Path(path)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        cloexec = getattr(os, "O_CLOEXEC", 0)
        if cloexec:
            flags |= cloexec
        dir_fd = os.open(os.fspath(sock_path.parent), flags)
        try:
            sock.connect(f"/proc/self/fd/{dir_fd}/{sock_path.name}")
        finally:
            os.close(dir_fd)
        return
    sock.connect(path)


class StdioBridgeClient:
    """MCP child side. Connects out; never calls ``acquire_listener``."""

    def __init__(self, *, bootstrap: str | None = None) -> None:
        self.lease_token: str | None = None
        # Recent frames only: this client outlives every individual call, and the
        # diagnostic history must not grow with the session.
        self.frames: list[dict] = []
        self._bootstrap = bootstrap
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._waiters: dict[Any, dict] = {}
        self._seq = 0

    def connect(self, timeout: float, *, bootstrap: str | None = None) -> bool:
        global _stdio_client_for_tests
        path = os.environ.get(SOCKET_ENV) or ""
        secret = (
            bootstrap
            if isinstance(bootstrap, str) and bootstrap
            else (
                self._bootstrap
                if isinstance(self._bootstrap, str) and self._bootstrap
                else read_bootstrap_from_env()
            )
        )
        if not path or not secret:
            return False
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            _connect_unix_socket(sock, path)
        except OSError:
            sock.close()
            return False
        self._sock = sock
        self._stop.clear()
        try:
            self._write({"type": "hello", "bootstrap": secret, "pid": os.getpid()})
            frame = self._read_one()
        except (OSError, json.JSONDecodeError, UnicodeError, ValueError):
            self.close()
            return False
        if not isinstance(frame, dict) or frame.get("type") != "hello_ok":
            self.close()
            return False
        self._note_lease(frame)
        self._remember_frame(frame)
        sock.settimeout(0.2)
        self._reader = _thread_in_context(
            None, self._read_loop, name="delegated-mcp-client",
        )
        self._reader.start()
        _stdio_client_for_tests = self
        return True

    def tool_call(self, name: str, arguments: dict, *, timeout: float) -> str:
        if self._sock is None:
            return json.dumps({"error": "session_tool_unavailable", "tool": name})
        with self._wait_lock:
            self._seq += 1
            call_id = str(self._seq)
            event = threading.Event()
            self._waiters[call_id] = {"event": event, "frame": None}
        try:
            self._write({
                "type": "tool_call",
                "id": call_id,
                "name": name,
                "arguments": arguments if isinstance(arguments, dict) else {},
                "lease": self.lease_token,
            })
        except OSError:
            self._drop_waiter(call_id)
            return json.dumps({"error": "session_tool_unavailable", "tool": name})
        answered = event.wait(timeout)
        # Always retire the waiter: a late frame that arrives after we gave up
        # must not keep the per-call state alive for the rest of the session.
        waiter = self._drop_waiter(call_id)
        frame = (waiter or {}).get("frame") or {}
        if not frame:
            if not answered:
                return json.dumps({"error": "tool_timeout", "tool": name})
            return json.dumps({"error": "session_tool_unavailable", "tool": name})
        if frame.get("type") == "error":
            code = frame.get("code") or "session_tool_unavailable"
            return json.dumps({"error": code, "tool": name})
        if frame.get("ok") is True:
            text = frame.get("text")
            return text if isinstance(text, str) else ""
        text = frame.get("text")
        code = text if isinstance(text, str) and text else "session_tool_unavailable"
        return json.dumps({"error": code, "tool": name})

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        reader = self._reader
        if reader is not None and reader is not threading.current_thread() and reader.is_alive():
            reader.join(timeout=1)
        with self._wait_lock:
            for waiter in self._waiters.values():
                waiter["event"].set()
            self._waiters.clear()

    def _write(self, payload: dict) -> None:
        data = (json.dumps(payload) + "\n").encode()
        sock = self._sock
        if sock is None:
            raise OSError("closed")
        with self._send_lock:
            sock.sendall(data)

    def _read_one(self) -> Any:
        sock = self._sock
        if sock is None:
            raise OSError("closed")
        while b"\n" not in self._buf:
            chunk = sock.recv(65536)
            if not chunk:
                raise OSError("closed")
            self._buf.extend(chunk)
        line, _, rest = bytes(self._buf).partition(b"\n")
        self._buf = bytearray(rest)
        if not line:
            return self._read_one()
        return json.loads(line.decode("utf-8"))

    def _note_lease(self, frame: dict) -> None:
        kind = frame.get("type")
        token = frame.get("lease")
        if kind in {"hello_ok", "lease_set"} and isinstance(token, str):
            self.lease_token = token
            return
        if kind == "lease_clear" and isinstance(token, str):
            current = self.lease_token
            if isinstance(current, str) and hmac.compare_digest(current, token):
                self.lease_token = None

    def _drop_waiter(self, call_id: str) -> dict | None:
        with self._wait_lock:
            return self._waiters.pop(call_id, None)

    def _remember_frame(self, frame: dict) -> None:
        frames = self.frames
        frames.append(frame)
        excess = len(frames) - CLIENT_FRAME_HISTORY_MAX
        if excess > 0:
            del frames[:excess]

    def _on_frame(self, frame: dict) -> None:
        self._remember_frame(frame)
        self._note_lease(frame)
        if frame.get("type") not in {"tool_result", "error"}:
            return
        with self._wait_lock:
            waiter = self._waiters.get(frame.get("id"))
        if waiter is not None:
            waiter["frame"] = frame
            waiter["event"].set()

    def _read_loop(self) -> None:
        sock = self._sock
        while not self._stop.is_set() and sock is not None:
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            self._buf.extend(chunk)
            while b"\n" in self._buf:
                line, _, rest = bytes(self._buf).partition(b"\n")
                self._buf = bytearray(rest)
                if not line:
                    continue
                try:
                    frame = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if isinstance(frame, dict):
                    self._on_frame(frame)
