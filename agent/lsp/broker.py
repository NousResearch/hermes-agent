"""Shared LSP broker: one real language-server process per ``server_id`` per host.

Why
---
Every Hermes process (the gateway and each ``managed_worker``) runs its own
:class:`agent.lsp.manager.LSPService`, which spawns its own pyright / tsserver /
bash-language-server.  N processes therefore cost N language servers at 0.4–1 GB
each.  The broker owns the servers instead: Hermes clients connect over a unix
socket and multiplex onto one process per ``server_id``.

What it does
------------
* Speaks the same Content-Length framed LSP wire protocol as a real server, so
  :class:`agent.lsp.client.LSPClient` keeps its framing/id/diagnostics logic.
* ``hermes/attach`` (JSON-RPC request) is the only private method: the client
  announces the resolved :class:`agent.lsp.servers.SpawnSpec` for a
  ``(server_id, workspace_root)`` pair and the broker starts the process if it
  is not already running.
* JSON-RPC request ids are rewritten client→broker→server and mapped back, so two
  clients can both use ``id: 1``.
* ``initialize`` reaches the real server exactly once; later clients receive the
  cached result and their workspace root is attached with
  ``workspace/didChangeWorkspaceFolders`` (reference-counted: the folder is
  removed when its last client goes away).
* ``textDocument/didOpen`` / ``didClose`` are reference-counted per URI; the
  server sees one open and one close no matter how many clients hold the file.
* ``publishDiagnostics`` is fanned out to the clients that opened the URI (all
  clients of that server when the URI is unknown, e.g. relatedDocuments
  spillover); ``window/*`` and ``$/progress`` go to every client of the server.
  The echoed ``version`` is stripped so each client credits the push with its
  own current document version (the "versionless server" path the client
  already implements) — with two writers on one URI the diagnostics describe
  the most recent content, which the client's pull + freshness tags treat
  correctly enough for the write-check use case.
* Server→client requests (``workspace/configuration``,
  ``client/registerCapability``, ``workspace/workspaceFolders``,
  ``window/workDoneProgress/create``, ``workspace/diagnostic/refresh``) are
  answered once by the broker from the spawn spec, never proxied to N clients.
* ``shutdown`` from a client is answered locally (and ``exit`` just closes that
  client's connection): one client leaving never tears down a server the others
  use.  Only the broker's own idle timer / SIGTERM does that.
* A client disconnect (socket close, crash) releases its documents and folders.
* A crashed server is reported to its clients as an error (their connection is
  closed, their in-flight requests fail), its process group is reaped, the
  stale entry is dropped and the next attach spawns a fresh process.
* A server none of the connected clients is attached to for ``--idle-timeout``
  seconds is stopped (``shutdown``/``exit``, then SIGTERM/SIGKILL of its process
  group) and dropped; the next attach for its ``server_id`` spawns a fresh one.
  One busy client therefore no longer pins every other idle server in memory.
* With no clients at all for ``--idle-timeout`` seconds (default 600) the broker
  stops every server the same way, writes the final state file and exits.

Security / trust
----------------
The trust decision stays where it already lives: :mod:`agent.lsp.manager`
resolves the :class:`~agent.lsp.servers.SpawnSpec` and refuses to even ask for a
server that would run project code in an untrusted workspace.  The broker adds a
defence-in-depth check — an ``attach`` naming a server outside
:data:`agent.lsp.servers.UNTRUSTED_SAFE_SERVERS` with ``trusted: false`` is
refused — but it cannot re-derive trust for a root it never saw: the
``SpawnSpec`` (command, env, initialization options) comes from the client, and
a process started for one client's root serves every later client of the same
``server_id``.  That is acceptable because only ``UNTRUSTED_SAFE_SERVERS`` may
be started without trust in the first place; the broker never widens that set.
Processes are keyed by trust as well: an untrusted attach uses the internal key
``<server_id>#untrusted``, so an untrusted root never becomes a workspace folder
of a process a trusted client spawned without the untrusted init options.
The socket lives in ``$XDG_RUNTIME_DIR/hermes-lsp/broker.sock`` (fallback
``~/.hermes/run/hermes-lsp/``) with mode ``0600`` inside a ``0700`` directory,
so only the owning uid can connect.

Observability
-------------
An atomically replaced ``broker-state.json`` next to the socket lists connected
clients, open documents, each real server's pid/RSS, uptime and the last error.
Logs go to stderr (journald) at INFO/WARNING.  ``hermes lsp broker status``
reads the state file.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent.lsp.client import file_uri, uri_to_path
from agent.lsp.protocol import (
    ERROR_METHOD_NOT_FOUND, LSPProtocolError, LSPRequestError, classify_message, encode_message,
    make_error_response, make_response, read_message,
)
from agent.lsp.servers import UNTRUSTED_SAFE_SERVERS

logger = logging.getLogger("agent.lsp.broker")

DEFAULT_IDLE_TIMEOUT = 600.0
# Suffix of the internal server key for processes spawned for an untrusted root.
UNTRUSTED_KEY_SUFFIX = "#untrusted"
BROKER_DIR_NAME = "hermes-lsp"
BROKER_SOCKET_NAME = "broker.sock"
BROKER_STATE_NAME = "broker-state.json"
ATTACH_METHOD = "hermes/attach"
ATTACH_UNTRUSTED = -32001
ATTACH_BAD_REQUEST = -32602
SERVER_FAILED = -32000
SHUTDOWN_GRACE = 2.0
STDERR_TAIL_LINES = 30
_STREAM_LIMIT = 16 * 1024 * 1024
_STATE_INTERVAL = 0.5
_IS_WINDOWS = sys.platform == "win32"


# ---- paths ---------------------------------------------------------------


def broker_runtime_dir() -> Path:
    """Directory holding the socket and the state file (``XDG_RUNTIME_DIR`` → ``~/.hermes/run``)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(xdg) if xdg and os.path.isdir(xdg) else Path.home() / ".hermes" / "run"
    return base / BROKER_DIR_NAME


def broker_socket_path() -> Path:
    """Default socket path; ``HERMES_LSP_BROKER_SOCKET`` overrides it (tests, non-default deployments)."""
    override = os.environ.get("HERMES_LSP_BROKER_SOCKET")
    return Path(override).expanduser() if override else broker_runtime_dir() / BROKER_SOCKET_NAME


def broker_state_path(socket_path: Optional[os.PathLike | str] = None) -> Path:
    """State file next to the socket unless ``HERMES_LSP_BROKER_STATE`` says otherwise."""
    if override := os.environ.get("HERMES_LSP_BROKER_STATE"):
        return Path(override).expanduser()
    sock = Path(socket_path) if socket_path is not None else broker_socket_path()
    return sock.parent / BROKER_STATE_NAME


def inherited_socket() -> Optional[socket.socket]:
    """The socket systemd handed us (``LISTEN_FDS``), or ``None`` when started directly."""
    fds = os.environ.get("LISTEN_FDS")
    if not fds or fds == "0":
        return None
    pid = os.environ.get("LISTEN_PID")
    if pid and int(pid) != os.getpid():
        return None
    return socket.socket(fileno=3)


def _socket_is_live(path: Path, timeout: float = 0.2) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(timeout)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def _rss_kb(pid: int) -> int:
    """Resident set size from /proc (0 when unreadable, e.g. the process already exited)."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil

        return int(psutil.Process(pid).memory_info().rss // 1024)
    except Exception:
        return 0


def _folder(root: str) -> dict[str, str]:
    return {"name": os.path.basename(root.rstrip(os.sep)) or root, "uri": file_uri(root)}


def _brokerized_init_params(params: Any) -> Any:
    """The ``initialize`` params as the real server must see them.

    ``vscode-languageserver`` (pyright, tsserver wrappers, ...) turns ``params.processId`` into a
    ~3 s ``setInterval`` that does ``process.kill(processId, 0)`` and calls ``process.exit(1)`` as
    soon as that pid is gone.  The broker forwards the *first* client's ``initialize`` to a server
    that outlives that client, so the client pid it named dies while the server must keep serving
    the others — and the server silently exits code 1 about 2.7 s after the last client detaches.

    Point the watchdog at the broker instead: it is the process that owns the server, so the
    lifetime is correct by construction (server exits when its broker dies) and no per-client pid
    is ever referenced.
    """
    if not isinstance(params, dict):
        return params
    return {**params, "processId": os.getpid()}


def _roots_from_init(params: Any) -> list[str]:
    """Absolute workspace roots named by an ``initialize`` request's params."""
    if not isinstance(params, dict):
        return []
    roots: list[str] = []
    for entry in params.get("workspaceFolders") or []:
        if isinstance(entry, dict) and isinstance(entry.get("uri"), str):
            roots.append(uri_to_path(entry["uri"]))
    if not roots:
        if isinstance(params.get("rootUri"), str):
            roots.append(uri_to_path(params["rootUri"]))
        elif isinstance(params.get("rootPath"), str):
            roots.append(params["rootPath"])
    return [os.path.abspath(r) for r in roots]


# ---- state ---------------------------------------------------------------


@dataclass
class ClientConn:
    """One connected Hermes process."""

    cid: int
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    label: str = ""
    connected_at: float = field(default_factory=time.time)
    server_id: str = ""
    roots: set[str] = field(default_factory=set)
    docs: dict[str, str] = field(default_factory=dict)  # uri -> languageId
    closed: bool = False


@dataclass
class Document:
    """Reference-counted open document."""

    uri: str
    version: int = 0
    clients: set[int] = field(default_factory=set)


@dataclass
class _Pending:
    """An upstream request waiting for its response."""

    conn: Optional[ClientConn] = None  # client-originated: response is routed back
    client_id: Any = None
    future: Optional[asyncio.Future] = None  # broker-internal request (initialize/shutdown)


@dataclass
class ServerProc:
    """One real language-server process owned by the broker."""

    server_id: str
    proc: asyncio.subprocess.Process
    command: list[str]
    env: dict[str, str]
    cwd: str
    init_options: dict[str, Any]
    seed_first_push: bool
    workspace_root: str = ""
    initialized: bool = False
    initialized_sent: bool = False
    configuration_sent: bool = False
    init_result: Optional[dict[str, Any]] = None
    folders: dict[str, set[int]] = field(default_factory=dict)  # root -> client ids
    pending: dict[int, _Pending] = field(default_factory=dict)
    next_id: int = 0
    init_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    reader_task: Optional[asyncio.Task] = None
    stderr_task: Optional[asyncio.Task] = None
    stderr_tail: list[str] = field(default_factory=list)
    # ``stopping``: being stopped on purpose — routed to no client and never reaped again, but the LSP
    # shutdown/exit handshake can still be written.  ``dead``: nothing more is written (the process
    # exited or the handshake is over).
    stopping: bool = False
    dead: bool = False
    started_at: float = field(default_factory=time.time)
    idle_since: Optional[float] = None  # time.monotonic() of the first reaper tick that saw it without clients

    @property
    def serving(self) -> bool:
        """True while clients may be routed to it."""
        return not (self.dead or self.stopping)


class LSPBroker:
    """The asyncio daemon.  :meth:`start` binds the socket, :meth:`serve_forever` runs it."""

    def __init__(
        self,
        *,
        socket_path: Optional[os.PathLike | str] = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        state_path: Optional[os.PathLike | str] = None,
    ) -> None:
        self.socket_path = Path(socket_path) if socket_path is not None else broker_socket_path()
        self.state_path = Path(state_path) if state_path is not None else broker_state_path(self.socket_path)
        self.idle_timeout = float(idle_timeout)
        self.clients: dict[int, ClientConn] = {}
        self.servers: dict[str, ServerProc] = {}
        self.documents: dict[str, Document] = {}
        self.last_error: str = ""
        self.started_at = time.time()
        self._next_cid = 0
        self._sock: Optional[socket.socket] = None
        self._unix_server: Optional[asyncio.AbstractServer] = None
        self._shutdown_event = asyncio.Event()
        self._accept_task: Optional[asyncio.Task] = None
        self._watchdog_task: Optional[asyncio.Task] = None
        self._state_task: Optional[asyncio.Task] = None
        self._idle_since: Optional[float] = None
        self._stopping: set[asyncio.Task] = set()  # idle servers being stopped in the background
        self._dirty = True
        self._accepting = True
        # Two workers attaching for the same server_id at the same instant must not both spawn:
        # the loser would overwrite the winner's ServerProc and leak a whole language server.
        self._spawn_lock = asyncio.Lock()

    # ---- lifecycle ----

    async def start(self, *, inherited: Optional[socket.socket] = None) -> str:
        """Bind (or adopt systemd's) socket and start accepting.  Returns the socket path."""
        if inherited is not None:
            self._sock = inherited
        else:
            self._sock = self._bind_socket()
        with contextlib.suppress(OSError):
            os.chmod(self.socket_path, 0o600)
        self._unix_server = await asyncio.start_unix_server(
            self._handle_client_conn, sock=self._sock, limit=_STREAM_LIMIT
        )
        logger.info(
            "lsp broker listening on %s (idle_timeout=%ss, pid=%s)", self.socket_path, self.idle_timeout, os.getpid()
        )
        return str(self.socket_path)

    def _bind_socket(self) -> socket.socket:
        path = self.socket_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(path.parent, 0o700)
        if path.exists():
            if _socket_is_live(path):
                raise RuntimeError(f"another LSP broker is already listening on {path}")
            path.unlink()  # stale socket from a killed broker
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            sock.bind(str(path))
        finally:
            os.umask(old_umask)
        sock.setblocking(False)
        sock.listen(128)
        return sock

    async def serve_forever(self) -> None:
        """Run until the idle timer, :meth:`close`, or a signal fires."""
        self._watchdog_task = asyncio.create_task(self._idle_watchdog(), name="lsp-broker-idle")
        self._state_task = asyncio.create_task(self._state_loop(), name="lsp-broker-state")
        try:
            await self._shutdown_event.wait()
        finally:
            await self._teardown()

    def close(self) -> None:
        """Ask :meth:`serve_forever` to stop (used by signal handlers and tests)."""
        self._shutdown_event.set()

    async def _teardown(self) -> None:
        self._accepting = False
        if self._unix_server is not None:
            self._unix_server.close()
            self._unix_server = None
        for task in (self._watchdog_task,):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(t for t in (self._watchdog_task,) if t is not None), return_exceptions=True)
        for conn in list(self.clients.values()):
            self._close_conn(conn)
        await asyncio.gather(*(self._stop_server(srv) for srv in list(self.servers.values())), return_exceptions=True)
        await asyncio.gather(*list(self._stopping), return_exceptions=True)
        self.servers.clear()
        self.documents.clear()
        self._dirty = True
        if self._state_task is not None:
            self._state_task.cancel()
            await asyncio.gather(self._state_task, return_exceptions=True)
            self._write_state()
        with contextlib.suppress(OSError):
            if self.socket_path.exists() and not _socket_is_live(self.socket_path):
                self.socket_path.unlink()
        with contextlib.suppress(OSError):
            self._sock and self._sock.close()
        logger.info("lsp broker stopped")

    async def _handle_client_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._next_cid += 1
        conn = ClientConn(cid=self._next_cid, reader=reader, writer=writer)
        self.clients[conn.cid] = conn
        self._idle_since = None
        self._mark_dirty()
        logger.info("client %s connected", conn.cid)
        try:
            while (msg := await read_message(reader)) is not None:
                await self._dispatch_client(conn, msg)
        except (LSPProtocolError, ConnectionResetError, BrokenPipeError, OSError) as e:
            logger.info("client %s connection ended: %s", conn.cid, e)
        finally:
            await self._disconnect(conn)

    # ---- client → broker ----

    async def _dispatch_client(self, conn: ClientConn, msg: dict) -> None:
        kind, _key = classify_message(msg)
        if kind == "response":
            # The broker answers every server→client request itself; a client response is stray.
            return
        if kind == "invalid":
            logger.warning("client %s sent an invalid LSP message: %r", conn.cid, msg)
            return
        if kind == "notification":
            await self._handle_client_notification(conn, msg)
            return
        await self._handle_client_request(conn, msg)

    async def _handle_client_request(self, conn: ClientConn, msg: dict) -> None:
        method, req_id = msg.get("method", ""), msg.get("id")
        if method == ATTACH_METHOD:
            await self._handle_attach(conn, req_id, msg.get("params"))
            return
        srv = self.servers.get(conn.server_id) if conn.server_id else None
        if method == "shutdown":
            # Per-client graceful stop: the shared server must outlive this client.
            await self._reply(conn, req_id, None)
            return
        if srv is None or not srv.serving:
            await self._reply_error(conn, req_id, SERVER_FAILED, f"{method}: no live {conn.server_id or 'LSP'} server")
            return
        if method == "initialize":
            await self._handle_initialize(conn, srv, req_id, msg.get("params"))
            return
        rid = self._register_pending(srv, _Pending(conn=conn, client_id=req_id))
        try:
            await self._send_upstream(srv, {"jsonrpc": "2.0", "id": rid, "method": method,
                                            **({} if "params" not in msg else {"params": msg["params"]})})
        except (LSPProtocolError, OSError) as e:
            srv.pending.pop(rid, None)
            await self._reply_error(conn, req_id, SERVER_FAILED, f"{method} failed: {e}")

    async def _handle_attach(self, conn: ClientConn, req_id: Any, params: Any) -> None:
        if not isinstance(params, dict):
            await self._reply_error(conn, req_id, ATTACH_BAD_REQUEST, "hermes/attach needs an object")
            return
        server_id = params.get("server_id")
        command = params.get("command")
        if not (isinstance(server_id, str) and server_id):
            await self._reply_error(conn, req_id, ATTACH_BAD_REQUEST, "hermes/attach: server_id is required")
            return
        if not (isinstance(command, list) and command and all(isinstance(c, str) and c for c in command)):
            await self._reply_error(conn, req_id, ATTACH_BAD_REQUEST, "hermes/attach: command must be [bin, ...args]")
            return
        trusted = bool(params.get("trusted"))
        if not trusted and server_id not in UNTRUSTED_SAFE_SERVERS:
            # The client owns the trust decision; this only refuses to be used as a bypass.
            await self._reply_error(
                conn, req_id, ATTACH_UNTRUSTED,
                f"{server_id}: refused — it may run project code and the workspace is not trusted",
            )
            return
        # A process keeps the trust its first root spawned it with (e.g. ty drops its uv
        # integration only when initialized with ``untrustedWorkspace``), so untrusted roots
        # get their own process under a separate key and never join a trusted one.
        key = server_id if trusted else f"{server_id}{UNTRUSTED_KEY_SUFFIX}"
        if conn.server_id and conn.server_id != key:
            # Before the lookup: from here to binding ``conn.server_id`` below there must be no await
            # outside the spawn lock, or the idle reaper could claim the server we just picked.
            await self._release_client_from_server(conn)
        srv = self.servers.get(key)
        reused = srv is not None and srv.serving
        if not reused:
            async with self._spawn_lock:
                srv = self.servers.get(key)  # another attach may have won the race
                reused = srv is not None and srv.serving
                if not reused:
                    srv = await self._spawn_server(key, params)
                    if srv is None:
                        await self._reply_error(
                            conn, req_id, SERVER_FAILED, f"{server_id}: could not start the server"
                        )
                        return
        assert srv is not None and srv.serving  # set either from the dict or by the spawn above
        conn.server_id = key  # from now on the idle reaper sees a client on this server
        conn.label = str(params.get("label") or conn.label or f"client-{conn.cid}")
        self._mark_dirty()
        await self._reply(conn, req_id, {"server_pid": srv.proc.pid, "reused": reused, "initialized": srv.initialized})

    async def _handle_initialize(self, conn: ClientConn, srv: ServerProc, req_id: Any, params: Any) -> None:
        roots = _roots_from_init(params)
        async with srv.init_lock:
            if srv.initialized:
                for root in roots:
                    await self._add_root(conn, srv, root, notify=True)
                await self._reply(conn, req_id, srv.init_result)
                return
            pending = _Pending(future=asyncio.get_running_loop().create_future())
            rid = self._register_pending(srv, pending)
            fut = pending.future
            assert fut is not None
            try:
                await self._send_upstream(
                    srv, {"jsonrpc": "2.0", "id": rid, "method": "initialize",
                          "params": _brokerized_init_params(params)}
                )
                result = await asyncio.wait_for(fut, timeout=45.0)
            except (TimeoutError, LSPProtocolError, LSPRequestError, OSError) as e:
                srv.pending.pop(rid, None)
                await self._reply_error(conn, req_id, SERVER_FAILED, f"initialize failed: {e}")
                return
            if not isinstance(result, dict):
                result = {"capabilities": {}}
            srv.init_result = result
            srv.initialized = True
            init_options = params.get("initializationOptions") if isinstance(params, dict) else None
            srv.init_options = init_options if isinstance(init_options, dict) else {}
            for root in roots:
                await self._add_root(conn, srv, root, notify=False)
            self._mark_dirty()
            await self._reply(conn, req_id, result)

    async def _handle_client_notification(self, conn: ClientConn, msg: dict) -> None:
        method = msg.get("method", "")
        srv = self.servers.get(conn.server_id) if conn.server_id else None
        if method == "exit":
            # LSP `exit` closes THIS client's session, not the shared server.
            self._close_conn(conn)
            return
        if srv is None or not srv.serving:
            return
        if method == "initialized":
            if srv.initialized and not srv.initialized_sent:
                srv.initialized_sent = True
                await self._send_upstream(srv, msg)
            return
        if method == "workspace/didChangeConfiguration":
            if not srv.configuration_sent:
                srv.configuration_sent = True
                await self._send_upstream(srv, msg)
            return
        if method == "textDocument/didOpen":
            await self._on_did_open(conn, srv, msg)
            return
        if method == "textDocument/didChange":
            await self._on_did_change(conn, srv, msg)
            return
        if method == "textDocument/didClose":
            await self._on_did_close(conn, srv, msg)
            return
        if method == "workspace/didChangeWorkspaceFolders":
            await self._on_did_change_folders(conn, srv, msg)
            return
        if method == "$/cancelRequest":
            await self._send_upstream(srv, msg)
            return
        await self._send_upstream(srv, msg)

    # ---- documents / folders ----

    async def _on_did_open(self, conn: ClientConn, srv: ServerProc, msg: dict) -> None:
        td = (msg.get("params") or {}).get("textDocument") or {}
        uri = td.get("uri")
        if not isinstance(uri, str):
            return
        doc = self.documents.get(uri)
        first = doc is None or not doc.clients
        if doc is None:
            doc = self.documents[uri] = Document(uri=uri)
        doc.clients.add(conn.cid)
        conn.docs[uri] = str(td.get("languageId") or "plaintext")
        if not first:
            self._mark_dirty()
            return  # server already has it open; this client's text is only in the client
        doc.version = 0
        td["version"] = 0
        await self._send_upstream(srv, msg)
        self._mark_dirty()

    async def _on_did_change(self, conn: ClientConn, srv: ServerProc, msg: dict) -> None:
        params = msg.get("params") or {}
        td = params.get("textDocument") or {}
        uri = td.get("uri")
        if not isinstance(uri, str):
            return
        doc = self.documents.get(uri)
        if doc is None:
            doc = self.documents[uri] = Document(uri=uri)
            doc.clients.add(conn.cid)
            conn.docs[uri] = "plaintext"
        else:
            doc.clients.add(conn.cid)
        doc.version += 1
        td["version"] = doc.version  # one monotonic sequence per URI, whatever the clients' own counters say
        await self._send_upstream(srv, msg)

    async def _on_did_close(self, conn: ClientConn, srv: ServerProc, msg: dict) -> None:
        uri = ((msg.get("params") or {}).get("textDocument") or {}).get("uri")
        if not isinstance(uri, str):
            return
        conn.docs.pop(uri, None)
        doc = self.documents.get(uri)
        if doc is None:
            await self._send_upstream(srv, msg)
            return
        doc.clients.discard(conn.cid)
        if doc.clients:
            self._mark_dirty()
            return  # someone else still holds it open
        self.documents.pop(uri, None)
        await self._send_upstream(srv, msg)
        self._mark_dirty()

    async def _on_did_change_folders(self, conn: ClientConn, srv: ServerProc, msg: dict) -> None:
        event = (msg.get("params") or {}).get("event") or {}
        for folder in event.get("added") or []:
            if isinstance(folder, dict) and isinstance(folder.get("uri"), str):
                await self._add_root(conn, srv, uri_to_path(folder["uri"]), notify=True)
        for folder in event.get("removed") or []:
            if isinstance(folder, dict) and isinstance(folder.get("uri"), str):
                await self._remove_root(conn, srv, uri_to_path(folder["uri"]))

    async def _add_root(self, conn: ClientConn, srv: ServerProc, root: str, *, notify: bool) -> None:
        root = os.path.abspath(root)
        conn.roots.add(root)
        users = srv.folders.setdefault(root, set())
        new = not users
        users.add(conn.cid)
        if new and notify and srv.initialized:
            await self._send_upstream(srv, {
                "jsonrpc": "2.0", "method": "workspace/didChangeWorkspaceFolders",
                "params": {"event": {"added": [_folder(root)], "removed": []}},
            })
        self._mark_dirty()

    async def _remove_root(self, conn: ClientConn, srv: ServerProc, root: str) -> None:
        root = os.path.abspath(root)
        conn.roots.discard(root)
        users = srv.folders.get(root)
        if users is None:
            return
        users.discard(conn.cid)
        if users:
            self._mark_dirty()
            return
        srv.folders.pop(root, None)
        if srv.initialized:
            await self._send_upstream(srv, {
                "jsonrpc": "2.0", "method": "workspace/didChangeWorkspaceFolders",
                "params": {"event": {"added": [], "removed": [_folder(root)]}},
            })
        self._mark_dirty()

    # ---- server → broker ----

    async def _dispatch_upstream(self, srv: ServerProc, msg: dict) -> None:
        kind, key = classify_message(msg)
        if kind == "response":
            pending = srv.pending.pop(key, None)
            if pending is None:
                logger.debug("[%s] dropping response for unknown id %r", srv.server_id, key)
                return
            if pending.future is not None and not pending.future.done():
                if "error" in msg:
                    err = msg.get("error") or {}
                    pending.future.set_exception(
                        LSPRequestError(int(err.get("code", SERVER_FAILED)), str(err.get("message", "server error")),
                                        err.get("data"))
                    )
                else:
                    pending.future.set_result(msg.get("result"))
                return
            if pending.conn is not None:
                reply = dict(msg)
                reply["id"] = pending.client_id
                await self._send_to_client(pending.conn, reply)
            return
        if kind == "request":
            await self._send_upstream(srv, await self._answer_server_request(srv, msg))
            return
        if kind == "notification":
            await self._fanout(srv, msg)

    async def _answer_server_request(self, srv: ServerProc, msg: dict) -> dict:
        method, req_id = msg.get("method", ""), msg.get("id")
        if method == "workspace/configuration":
            items = (msg.get("params") or {}).get("items") or []
            return make_response(req_id, [_config_section(srv.init_options, item) for item in items])
        if method == "workspace/workspaceFolders":
            return make_response(req_id, [_folder(root) for root, users in srv.folders.items() if users])
        if method in {
            "window/workDoneProgress/create", "client/registerCapability", "client/unregisterCapability",
            "workspace/diagnostic/refresh",
        }:
            return make_response(req_id, None)
        logger.debug("[%s] unhandled server→client request %s", srv.server_id, method)
        return make_error_response(req_id, ERROR_METHOD_NOT_FOUND, f"method not found: {method}")

    async def _fanout(self, srv: ServerProc, msg: dict) -> None:
        method = msg.get("method", "")
        params = msg.get("params")
        targets = [c for c in self.clients.values() if c.server_id == srv.server_id]
        if method == "textDocument/publishDiagnostics" and isinstance(params, dict):
            params = dict(params)
            params.pop("version", None)  # each client credits it with its own document version
            msg = {**msg, "params": params}
            doc = self.documents.get(params.get("uri", ""))
            if doc is not None and doc.clients:
                targets = [c for c in targets if c.cid in doc.clients]
        if not targets:
            return
        await asyncio.gather(*(self._send_to_client(c, msg) for c in targets), return_exceptions=True)

    # ---- wire plumbing ----

    def _register_pending(self, srv: ServerProc, pending: _Pending) -> int:
        srv.next_id += 1
        srv.pending[srv.next_id] = pending
        return srv.next_id

    async def _send_upstream(self, srv: ServerProc, msg: dict) -> None:
        async with srv.write_lock:
            stdin = srv.proc.stdin
            if srv.dead or stdin is None or stdin.is_closing():
                raise LSPProtocolError(f"{srv.server_id}: server connection closed")
            stdin.write(encode_message(msg))
            await stdin.drain()

    async def _send_to_client(self, conn: ClientConn, msg: dict) -> None:
        if conn.closed:
            return
        try:
            conn.writer.write(encode_message(msg))
            await conn.writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError):
            self._close_conn(conn)

    async def _reply(self, conn: ClientConn, req_id: Any, result: Any) -> None:
        await self._send_to_client(conn, make_response(req_id, result))

    async def _reply_error(self, conn: ClientConn, req_id: Any, code: int, message: str) -> None:
        await self._send_to_client(conn, make_error_response(req_id, code, message))

    def _close_conn(self, conn: ClientConn) -> None:
        if conn.closed:
            return
        conn.closed = True
        with contextlib.suppress(Exception):
            conn.writer.close()

    # ---- server process lifecycle ----

    async def _spawn_server(self, server_id: str, params: dict) -> Optional[ServerProc]:
        from agent.delegation_context import delegated_child_subprocess_env
        from tools.environments.local import hermes_subprocess_env

        command = [str(c) for c in params["command"]]
        env = hermes_subprocess_env()
        env.update({str(k): str(v) for k, v in (params.get("env") or {}).items()})
        env = delegated_child_subprocess_env(env)
        cwd = str(params.get("cwd") or params.get("workspace_root") or os.getcwd())
        try:
            proc = await asyncio.create_subprocess_exec(
                command[0], *command[1:], limit=_STREAM_LIMIT,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env=env, cwd=cwd, start_new_session=True,
            )
        except (FileNotFoundError, OSError) as e:
            self.last_error = f"{server_id}: spawn failed: {e}"
            logger.warning("lsp broker: %s", self.last_error)
            self._mark_dirty()
            return None
        with contextlib.suppress(Exception):
            from hermes_cli.process_identity import own_process_groups

            own_process_groups([proc.pid])  # broker death kills the server group too
        srv = ServerProc(
            server_id=server_id, proc=proc, command=command, env=env, cwd=cwd,
            init_options=params.get("initializationOptions") or {},
            seed_first_push=bool(params.get("seed_diagnostics_on_first_push")),
            workspace_root=str(params.get("workspace_root") or cwd),
        )
        self.servers[server_id] = srv
        srv.reader_task = asyncio.create_task(self._server_reader(srv), name=f"lsp-broker-{server_id}-out")
        srv.stderr_task = asyncio.create_task(self._drain_stderr(srv), name=f"lsp-broker-{server_id}-err")
        logger.info("spawned %s pid=%s (%s)", server_id, proc.pid, " ".join(command))
        self._mark_dirty()
        return srv

    async def _server_reader(self, srv: ServerProc) -> None:
        stdout = srv.proc.stdout
        assert stdout is not None
        try:
            while (msg := await read_message(stdout)) is not None:
                await self._dispatch_upstream(srv, msg)
            logger.debug("[%s] server closed stdout", srv.server_id)
        except LSPProtocolError as e:
            self.last_error = f"{srv.server_id}: protocol error: {e}"
            logger.warning("lsp broker: %s", self.last_error)
        except (asyncio.CancelledError, OSError):
            return
        await self._server_died(srv)

    async def _drain_stderr(self, srv: ServerProc) -> None:
        stderr = srv.proc.stderr
        assert stderr is not None
        try:
            while True:
                try:
                    line = await stderr.readline()
                except ValueError:
                    continue  # over-limit line was discarded; keep draining so the server cannot block
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    srv.stderr_tail.append(text[:1000])
                    del srv.stderr_tail[:-STDERR_TAIL_LINES]
                    logger.debug("[%s] stderr: %s", srv.server_id, text[:500])
        except (asyncio.CancelledError, OSError):
            pass

    async def _server_died(self, srv: ServerProc) -> None:
        """Fail its clients, reap the process group, drop the entry so the next attach respawns.
        A server exiting while :meth:`_stop_server` stops it is that stop's business, not a crash."""
        if srv.dead or srv.stopping:
            return
        srv.dead = True
        code = srv.proc.returncode
        detail = f"{srv.server_id}: server exited" + (f" with code {code}" if code is not None else "")
        if srv.stderr_tail:
            detail += " | last stderr: " + " | ".join(srv.stderr_tail[-5:])
        self.last_error = detail
        logger.warning("lsp broker: %s", detail)
        # In-flight requests fail; each client's connection then closes (client state -> error).
        for rid, pending in list(srv.pending.items()):
            if pending.future is not None and not pending.future.done():
                pending.future.set_exception(LSPProtocolError(detail))
            elif pending.conn is not None:
                await self._reply_error(pending.conn, pending.client_id, SERVER_FAILED, detail)
        srv.pending.clear()
        for conn in list(self.clients.values()):
            if conn.server_id == srv.server_id:
                self._close_conn(conn)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(srv.proc.wait(), timeout=SHUTDOWN_GRACE)
        if srv.proc.returncode is None:
            self._kill_group(srv.proc, signal.SIGTERM)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(srv.proc.wait(), timeout=SHUTDOWN_GRACE)
            if srv.proc.returncode is None:
                self._kill_group(srv.proc, signal.SIGKILL)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(srv.proc.wait(), timeout=SHUTDOWN_GRACE)
        if srv.stderr_task is not None:
            srv.stderr_task.cancel()
        if self.servers.get(srv.server_id) is srv:
            self.servers.pop(srv.server_id, None)
        self._prune_documents()
        self._mark_dirty()

    async def _stop_server(self, srv: ServerProc) -> None:
        """LSP shutdown/exit, then SIGTERM/SIGKILL the process group if it is still running.

        ``srv.stopping`` keeps clients off it while the handshake is still written; the idle reaper
        sets it synchronously before scheduling this, so no attach can pick the server up meanwhile.

        The whole handshake is bounded by one ``SHUTDOWN_GRACE``: its writes wait on ``write_lock``
        and ``stdin.drain()``, which a hung server (full stdin pipe) or a stuck writer would otherwise
        block forever, so the stop always reaches the bounded SIGTERM/SIGKILL path.
        """
        if srv.dead:
            return
        srv.stopping = True
        try:
            await asyncio.wait_for(self._shutdown_handshake(srv), timeout=SHUTDOWN_GRACE)
        except TimeoutError:
            logger.info("%s: no clean shutdown within %.1fs, terminating", srv.server_id, SHUTDOWN_GRACE)
        except (LSPProtocolError, OSError):
            pass
        srv.dead = True
        if srv.proc.returncode is None:
            self._kill_group(srv.proc, signal.SIGTERM)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(srv.proc.wait(), timeout=SHUTDOWN_GRACE)
        if srv.proc.returncode is None:
            self._kill_group(srv.proc, signal.SIGKILL)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(srv.proc.wait(), timeout=SHUTDOWN_GRACE)
        for task in (srv.reader_task, srv.stderr_task):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(t for t in (srv.reader_task, srv.stderr_task) if t is not None), return_exceptions=True
        )
        logger.info("stopped %s (pid=%s, rc=%s)", srv.server_id, srv.proc.pid, srv.proc.returncode)

    async def _shutdown_handshake(self, srv: ServerProc) -> None:
        """LSP ``shutdown`` request, then ``exit``, then wait for the process.  Unbounded on its own;
        :meth:`_stop_server` runs it under one deadline."""
        pending = _Pending(future=asyncio.get_running_loop().create_future())
        rid = self._register_pending(srv, pending)
        fut = pending.future
        assert fut is not None
        try:
            await self._send_upstream(srv, {"jsonrpc": "2.0", "id": rid, "method": "shutdown"})
            with contextlib.suppress(LSPProtocolError, LSPRequestError):
                await fut  # an error reply still lets us send `exit`
        finally:
            srv.pending.pop(rid, None)
        await self._send_upstream(srv, {"jsonrpc": "2.0", "method": "exit"})
        await srv.proc.wait()

    @staticmethod
    def _kill_group(proc: asyncio.subprocess.Process, sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            if _IS_WINDOWS:
                proc.kill()
            else:
                os.killpg(proc.pid, sig)  # start_new_session=True makes the pid the pgid

    # ---- disconnect ----

    async def _disconnect(self, conn: ClientConn) -> None:
        conn.closed = True
        self.clients.pop(conn.cid, None)
        srv = self.servers.get(conn.server_id) if conn.server_id else None
        # Release this client's holds even when its server is already gone: a stale holder would
        # keep the next didOpen of the URI from reaching a respawned server.
        for uri in list(conn.docs):
            doc = self.documents.get(uri)
            if doc is None:
                continue
            doc.clients.discard(conn.cid)
            if not doc.clients:
                self.documents.pop(uri, None)
                if srv is not None and srv.serving:
                    with contextlib.suppress(LSPProtocolError, OSError):
                        await self._send_upstream(
                            srv, {"jsonrpc": "2.0", "method": "textDocument/didClose",
                                  "params": {"textDocument": {"uri": uri}}}
                        )
        if srv is not None:
            for root in list(conn.roots):
                with contextlib.suppress(LSPProtocolError, OSError):
                    await self._remove_root(conn, srv, root)
        conn.docs.clear()
        conn.roots.clear()
        with contextlib.suppress(Exception):
            conn.writer.close()
            await conn.writer.wait_closed()
        logger.info("client %s disconnected", conn.cid)
        if not self.clients:
            self._idle_since = time.monotonic()
        self._mark_dirty()

    async def _release_client_from_server(self, conn: ClientConn) -> None:
        srv = self.servers.get(conn.server_id)
        if srv is None:
            return
        for root in list(conn.roots):
            with contextlib.suppress(LSPProtocolError, OSError):
                await self._remove_root(conn, srv, root)

    # ---- idle + state ----

    def _prune_documents(self) -> None:
        """Forget document holders that are no longer connected, then documents nobody holds.

        A holder stays while its ``cid`` is in ``self.clients``, even if its connection is already
        closing (``conn.closed`` set, :meth:`_disconnect` not yet run): ``_disconnect`` releases that
        holder's documents itself and sends the didClose the server needs.  Dropping the holder here
        would make ``_disconnect`` find no entry, skip the didClose, and turn the next didOpen of the
        URI into a duplicate open.  An entry with no holders left is never needed (``_on_did_open``
        treats it like a missing one), so it is removed."""
        for uri, doc in list(self.documents.items()):
            doc.clients = {cid for cid in doc.clients if cid in self.clients}
            if not doc.clients:
                del self.documents[uri]

    def _reap_idle_servers(self) -> None:
        """Stop every server that has had no attached client for ``idle_timeout`` seconds.

        The only writer of ``srv.idle_since``: stamped on the first tick that finds the server without
        clients, cleared on the first tick that finds one again.

        Synchronous on purpose: the idle decision, ``srv.stopping = True`` and dropping the entry from
        ``self.servers`` happen with no await in between, so a concurrent ``hermes/attach`` either
        bound its connection before this ran (the server is busy and survives) or finds the entry
        gone/dead and spawns a fresh server — it can never be handed the dying process.
        """
        if self.idle_timeout <= 0:
            return
        now = time.monotonic()
        busy = {c.server_id for c in self.clients.values() if c.server_id}
        for server_id, srv in list(self.servers.items()):
            if not srv.serving:
                continue
            if server_id in busy:
                srv.idle_since = None
                continue
            if srv.idle_since is None:
                srv.idle_since = now
                continue
            idle = now - srv.idle_since
            if idle < self.idle_timeout:
                continue
            logger.info("stopped idle %s (pid=%s, idle %.0fs)", server_id, srv.proc.pid, idle)
            srv.stopping = True  # claim it before any await; _stop_server does the rest
            if self.servers.get(server_id) is srv:
                self.servers.pop(server_id, None)
            self._prune_documents()
            task = asyncio.create_task(self._stop_server(srv), name=f"lsp-broker-{server_id}-stop")
            self._stopping.add(task)
            task.add_done_callback(self._stopping.discard)
            self._mark_dirty()

    async def _idle_watchdog(self) -> None:
        interval = max(0.5, min(5.0, self.idle_timeout / 4)) if self.idle_timeout > 0 else 1.0
        while True:
            await asyncio.sleep(interval)
            self._reap_idle_servers()
            if self.clients:
                self._idle_since = None
                continue
            if self._idle_since is None:
                self._idle_since = time.monotonic()
            if self.idle_timeout > 0 and time.monotonic() - self._idle_since >= self.idle_timeout:
                logger.info("no clients for %.0fs — broker shutting down", time.monotonic() - self._idle_since)
                self._shutdown_event.set()
                return

    def _mark_dirty(self) -> None:
        self._dirty = True

    async def _state_loop(self) -> None:
        while True:
            await asyncio.sleep(_STATE_INTERVAL)
            if self._dirty:
                self._write_state()

    def snapshot(self) -> dict[str, Any]:
        """The status document (also what :func:`read_state` returns from disk)."""
        servers = []
        for srv in self.servers.values():
            servers.append({
                "server_id": srv.server_id, "pid": srv.proc.pid, "rss_kb": _rss_kb(srv.proc.pid),
                "command": srv.command, "cwd": srv.cwd, "initialized": srv.initialized,
                "clients": sorted({cid for users in srv.folders.values() for cid in users}) or
                           sorted(c.cid for c in self.clients.values() if c.server_id == srv.server_id),
                "folders": [root for root, users in srv.folders.items() if users],
                "uptime_seconds": round(time.time() - srv.started_at, 1),
                "idle_seconds": round(time.monotonic() - srv.idle_since, 1) if srv.idle_since is not None else 0,
                "stderr_tail": srv.stderr_tail[-5:],
            })
        return {
            "broker_pid": os.getpid(),
            "socket": str(self.socket_path),
            "state_file": str(self.state_path),
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "idle_timeout": self.idle_timeout,
            "idle_seconds": round(time.monotonic() - self._idle_since, 1) if self._idle_since else 0,
            "clients": [
                {"id": c.cid, "label": c.label, "server_id": c.server_id,
                 "connected_at": round(c.connected_at, 3), "roots": sorted(c.roots),
                 "documents": sorted(c.docs)}
                for c in self.clients.values()
            ],
            "documents": {uri: sorted(doc.clients) for uri, doc in self.documents.items()},
            "servers": servers,
            "last_error": self.last_error,
            "updated_at": round(time.time(), 3),
        }

    def _write_state(self) -> None:
        self._dirty = False
        payload = json.dumps(self.snapshot(), indent=2, sort_keys=True) + "\n"
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(self.state_path.name + f".{os.getpid()}.tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.state_path)  # atomic: a reader never sees a torn document
        except OSError as e:
            logger.debug("lsp broker: state file write failed: %s", e)


def _config_section(init_options: Any, item: Any) -> Any:
    """Walk dotted ``section`` paths through the spawn spec's initializationOptions."""
    if not isinstance(item, dict):
        return None
    section = item.get("section")
    if not section or not init_options:
        return init_options or None
    cur = init_options
    for part in str(section).split("."):
        if not (isinstance(cur, dict) and part in cur):
            return None
        cur = cur[part]
    return cur


def read_state(path: Optional[os.PathLike | str] = None) -> Optional[dict[str, Any]]:
    """Read the state file ``hermes lsp broker status`` renders; ``None`` when absent/corrupt."""
    target = Path(path) if path is not None else broker_state_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---- daemon entry point ----


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.lsp.broker",
        description="Shared LSP broker: one language-server process per server_id for this host.",
    )
    parser.add_argument("--socket", default=None, help="unix socket path (default: XDG_RUNTIME_DIR/hermes-lsp/broker.sock)")
    parser.add_argument("--state-file", default=None, help="status JSON path (default: next to the socket)")
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT,
                        help="seconds without clients before exiting (0 = never)")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


async def _serve(args: argparse.Namespace) -> None:
    broker = LSPBroker(socket_path=args.socket, idle_timeout=args.idle_timeout, state_path=args.state_file)
    await broker.start(inherited=inherited_socket())
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, broker.close)
    await broker.serve_forever()


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        stream=sys.stderr, level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_serve(args))
    except RuntimeError as e:
        # A second broker on the same socket is a config error, not a reason to crash-loop.
        logger.warning("lsp broker: %s", e)
        return 0
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess in tests
    sys.exit(main())


__all__ = [
    "ATTACH_METHOD",
    "BROKER_SOCKET_NAME",
    "DEFAULT_IDLE_TIMEOUT",
    "LSPBroker",
    "broker_runtime_dir",
    "broker_socket_path",
    "broker_state_path",
    "inherited_socket",
    "main",
    "read_state",
]
