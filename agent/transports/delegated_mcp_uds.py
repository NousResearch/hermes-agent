"""Parent Unix-socket bridge for stdio session tools.

Fail-closed rules: the peer uid must equal ``os.geteuid()``, each child presents
its own bootstrap secret, session calls are checked with ``host_id="stdio"``,
and the lease token is never placed in environ. Platforms without peer
credentials do not listen. This front has no TCP listener and no loopback
substitute.
"""

from __future__ import annotations

import atexit
import hmac
import json
import logging
import os
import queue
import secrets
import select
import socket
import stat
import struct
import threading
import weakref
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SOCKET_ENV = "HERMES_DELEGATED_MCP_SOCKET"
BOOTSTRAP_ENV = "HERMES_DELEGATED_MCP_BOOTSTRAP"
DEFAULT_CALL_TIMEOUT_S = 60.0
MAX_FRAME_BYTES = 1 << 20
WRITER_QUEUE_MAX = 16
LIST_CONNECT_BUDGET_S = 1.0
HOST_ID = "stdio"
_BOOTSTRAP_MAX_LEN = 128
_CANCEL_ATTR = "_delegated_mcp_cancel"

_SOCK_NAME = "bridge.sock"
_DUMMY_BOOTSTRAP = secrets.token_urlsafe(32)

_state = threading.Lock()
_conn_lock = threading.Lock()
_worker_lock = threading.Lock()
_refs = 0
_runtime: _Runtime | None = None
_conns: list[_Conn] = []
_children: list[tuple[str, weakref.ref, Any]] = []
_workers: dict[int, _Worker] = {}
_atexit_registered = False
_stdio_client_for_tests: StdioBridgeClient | None = None


class _Runtime:
    def __init__(self, sock: socket.socket, path: Path) -> None:
        self.sock = sock
        self.path = path
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=_demux, args=(self,), name="delegated-mcp-bridge", daemon=True,
        )


class _Conn:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.buf = bytearray()
        self.outbox: queue.Queue[bytes] = queue.Queue(maxsize=WRITER_QUEUE_MAX)
        self._agent: weakref.ref | None = None
        self.ready = False
        self.closed = False
        self.rejected = False
        self.pending: bytes | None = None

    def agent(self) -> Any:
        ref = self._agent
        return None if ref is None else ref()

    def bind(self, agent: Any) -> None:
        self._agent = _agent_ref(agent)
        self.ready = True


class _Worker:
    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.thread = threading.Thread(
            target=_worker_main, args=(self,), name="delegated-mcp-worker", daemon=True,
        )


def bridge_path() -> Path:
    """``<HERMES_HOME>/run/delegated-mcp/bridge.sock``. One socket per process."""
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / "run" / "delegated-mcp" / _SOCK_NAME


def peer_credentials_supported() -> bool:
    """True when this platform can read a Unix-socket peer uid."""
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
    previous = os.umask(0)
    try:
        os.mkdir(path, 0o700)
    finally:
        os.umask(previous)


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


def _clear_stale_socket(dir_fd: int) -> bool:
    """Unlink a stale socket only when ``lstat`` proves ``S_ISSOCK`` and our uid."""
    try:
        st = os.lstat(_SOCK_NAME, dir_fd=dir_fd)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not _socket_owned(st):
        return False
    try:
        os.unlink(_SOCK_NAME, dir_fd=dir_fd)
    except OSError:
        return False
    return True


def _fchmod_socket(dir_fd: int, sock: socket.socket) -> None:
    # Linux open() of a socket pathname returns ENXIO. fchmod the bound fd,
    # which is the same inode the directory-fd bind created.
    try:
        fd = os.open(_SOCK_NAME, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError:
        os.fchmod(sock.fileno(), 0o600)
        return
    try:
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


def _unlink_owned_name(dir_fd: int) -> None:
    try:
        st = os.lstat(_SOCK_NAME, dir_fd=dir_fd)
    except OSError:
        return
    if _socket_owned(st):
        try:
            os.unlink(_SOCK_NAME, dir_fd=dir_fd)
        except OSError:
            pass


def _create_socket(dir_fd: int, path: Path) -> _Runtime | None:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ready = False
    try:
        previous = os.umask(0o177)
        try:
            sock.bind(f"/proc/self/fd/{dir_fd}/{_SOCK_NAME}")
        finally:
            os.umask(previous)
        _fchmod_socket(dir_fd, sock)
        st = os.lstat(_SOCK_NAME, dir_fd=dir_fd)
        if not _socket_mode_ok(st):
            _unlink_owned_name(dir_fd)
            return None
        sock.listen(16)
        sock.setblocking(False)
        ready = True
        return _Runtime(sock, path)
    except OSError:
        _unlink_owned_name(dir_fd)
        return None
    finally:
        if not ready:
            try:
                sock.close()
            except OSError:
                pass


def _bind_listener() -> _Runtime | None:
    path = bridge_path()
    if not _ensure_dir(path.parent.parent, require_mode=False):
        return None
    if not _ensure_dir(path.parent, require_mode=True):
        return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cloexec = getattr(os, "O_CLOEXEC", 0)
    if cloexec:
        flags |= cloexec
    if not (flags & os.O_NOFOLLOW) or not (flags & os.O_DIRECTORY):
        return None
    try:
        dir_fd = os.open(os.fspath(path.parent), flags)
    except OSError:
        return None
    try:
        try:
            st = os.fstat(dir_fd)
        except OSError:
            return None
        euid = _current_euid()
        if (
            euid is None
            or not stat.S_ISDIR(st.st_mode)
            or st.st_uid != euid
            or stat.S_IMODE(st.st_mode) != 0o700
        ):
            return None
        if not _clear_stale_socket(dir_fd):
            return None
        return _create_socket(dir_fd, path)
    finally:
        os.close(dir_fd)


def _unlink_ours(path: Path) -> None:
    try:
        st = os.lstat(path)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        return
    euid = _current_euid()
    if euid is None or st.st_uid != euid:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


def _stop_workers() -> None:
    with _worker_lock:
        workers = list(_workers.values())
        _workers.clear()
    for worker in workers:
        worker.stop.set()
        try:
            worker.queue.put_nowait(None)
        except queue.Full:
            pass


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
        try:
            conn.sock.close()
        except OSError:
            pass
    _unlink_ours(runtime.path)


def _atexit_release() -> None:
    global _refs
    with _state:
        _refs = min(_refs, 1)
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
    """Mint a 256-bit bootstrap secret bound to ``agent``. Not written to environ."""
    secret = secrets.token_urlsafe(32)
    with _state:
        # The registry holds the agent until unregister. The connection itself
        # keeps only a weakref, so a dropped peer does not extend that lifetime.
        _children.append((secret, _agent_ref(agent), agent))
    return secret


def unregister_child(agent: Any) -> None:
    with _state:
        _children[:] = [row for row in _children if row[2] is not agent]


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


def _match_bootstrap(presented: Any) -> Any:
    """Scan every registered secret, then one dummy. No early exit on a hit."""
    with _state:
        snapshot = list(_children)
    valid = _bootstrap_comparable(presented)
    hits: list[weakref.ref] = []
    for secret, ref, _agent in snapshot:
        if valid and isinstance(presented, str):
            if _digest(presented, secret):
                hits.append(ref)
        else:
            _digest(_DUMMY_BOOTSTRAP, secret)
    _digest(_DUMMY_BOOTSTRAP, _DUMMY_BOOTSTRAP)
    if not valid or len(hits) != 1:
        return None
    return hits[0]()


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
    agent = _match_bootstrap(frame.get("bootstrap"))
    if agent is None:
        _error(conn, None, "bootstrap_rejected", direct=True)
        _drop(conn)
        return
    conn.bind(agent)
    _ensure_worker(agent)
    body: dict[str, Any] = {"type": "hello_ok", "server_id": secrets.token_hex(8)}
    lease = getattr(agent, "_delegated_mcp_lease", None)
    token = getattr(lease, "token", None) if lease is not None else None
    if isinstance(token, str) and token:
        body["lease"] = token
    _write_direct(conn, body)


def _ensure_worker(agent: Any) -> _Worker:
    with _worker_lock:
        worker = _workers.get(id(agent))
        if worker is not None and worker.thread.is_alive() and worker.agent is agent:
            return worker
        worker = _Worker(agent)
        _workers[id(agent)] = worker
        worker.thread.start()
        return worker


def _enqueue_call(conn: _Conn, frame: dict) -> None:
    agent = conn.agent()
    if agent is None:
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
    worker = _ensure_worker(agent)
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
    while not runtime.stop.is_set():
        _drain_all()
        if runtime.stop.is_set():
            break
        with _conn_lock:
            conns = [conn for conn in _conns if not conn.closed]
        watching = [runtime.sock, *[conn.sock for conn in conns]]
        try:
            readable, _writeable, _errors = select.select(watching, [], [], 0.05)
        except (OSError, ValueError):
            if runtime.stop.is_set():
                break
            continue
        if runtime.stop.is_set():
            break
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
    while not worker.stop.is_set():
        try:
            item = worker.queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            return
        _run_call(worker.agent, item)


def _run_call(agent: Any, item: dict) -> None:
    lock = _dispatch_lock(agent)
    lock.acquire()
    lease = None
    cancel: threading.Event | None = None
    try:
        conn = item["conn"]
        call_id = item["id"]
        try:
            from agent.delegated_mcp_scope import DelegatedMcpLeaseError, validate_lease

            lease = validate_lease(item["lease"], expected_host_id=HOST_ID)
            lease = validate_lease(item["lease"], expected_host_id=HOST_ID)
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
        # attribute afterward does not unset the Event it already holds.
        _publish_call_cancel(agent, lease, cancel)

        def _body() -> None:
            try:
                if cancel.is_set():
                    return
                box["text"] = _invoke_session_tool(lease, item["name"], item["arguments"])
                if cancel.is_set():
                    return
            except Exception as exc:  # health: allow BLE001 -- worker thread captures exception and converts it to a public error code
                box["error"] = exc
            finally:
                done.set()

        threading.Thread(target=_body, daemon=True).start()
        if not done.wait(DEFAULT_CALL_TIMEOUT_S):
            cancel.set()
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


class StdioBridgeClient:
    """MCP child side. Connects out; never calls ``acquire_listener``."""

    def __init__(self) -> None:
        self.lease_token: str | None = None
        self.frames: list[dict] = []
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self._send_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._waiters: dict[Any, dict] = {}
        self._seq = 0

    def connect(self, timeout: float) -> bool:
        global _stdio_client_for_tests
        path = os.environ.get(SOCKET_ENV) or ""
        secret = os.environ.get(BOOTSTRAP_ENV) or ""
        if not path or not secret:
            return False
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(path)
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
        self.frames.append(frame)
        sock.settimeout(0.2)
        self._reader = threading.Thread(
            target=self._read_loop, name="delegated-mcp-client", daemon=True,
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
            return json.dumps({"error": "session_tool_unavailable", "tool": name})
        if not event.wait(timeout):
            return json.dumps({"error": "tool_timeout", "tool": name})
        with self._wait_lock:
            frame = (self._waiters.get(call_id) or {}).get("frame") or {}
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

    def _on_frame(self, frame: dict) -> None:
        self.frames.append(frame)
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
