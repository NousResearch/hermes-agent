"""WebSocket transport for the tui_gateway JSON-RPC server: reuses :func:`tui_gateway.server.dispatch`
verbatim so every RPC, slash command, approval flow and agent event takes the same handlers as Ink over
stdio. Wire protocol is identical to stdio (newline-delimited JSON-RPC both ways; ``gateway.ready`` right
after accept). Mount as ``@app.websocket("/api/ws") async def ws(ws): await handle_ws(ws)``."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import concurrent.futures
import itertools
import json
import logging
import math
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from tui_gateway import server
from agent.message_sanitization import _sanitize_surrogates
from gateway.session_presence import INPUT_METHODS, ClientPresence, receipt_time as presence_receipt_time
from tui_gateway.event_replay import STREAMING_EVENT_TYPES, replay_epoch
from tui_gateway.transport import MAX_PENDING_BYTES, FanoutBatch, accepts_encoded, serialize_frame
from tui_gateway.ws_legacy_fallback import dispatch_legacy, legacy_fallback_allowed

_log = logging.getLogger(__name__)

# Scale-to-zero: tell the (separate) gateway process a dashboard/desktop/TUI client is attached via
# the mtime of a marker file it reads in its idle predicate (gateway/scale_to_zero.py). Clients ping
# every 15s; one write per 5s per process is plenty.
_DASHBOARD_CLIENT_TOUCH_MIN_INTERVAL_S = 5.0
_dashboard_client_touched_at = 0.0
_dashboard_client_touch_lock = threading.Lock()
# The touch is file I/O and every caller sits on the event loop, where a slow disk stalls every
# connection, managed-worker RPCs included (#139011). It runs on its own single worker so it never
# ties up the pool asyncio.to_thread shares, and at most one write per path waits behind a slow one.
_dashboard_client_touch_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="dashboard-client-touch")
_dashboard_client_touch_pending: set = set()


def _touch_dashboard_client_marker(path) -> None:
    with _dashboard_client_touch_lock:
        # Cleared before the write: activity during a slow write queues exactly one follow-up.
        _dashboard_client_touch_pending.discard(path)
    from gateway.scale_to_zero import touch_dashboard_client_heartbeat
    touch_dashboard_client_heartbeat(path)  # best-effort, never raises


def _note_dashboard_client_activity(*, force: bool = False) -> None:
    """Refresh the dashboard-client liveness marker (throttled, best-effort, never blocks the caller)."""
    global _dashboard_client_touched_at
    now = time.monotonic()
    with _dashboard_client_touch_lock:
        if not force and now - _dashboard_client_touched_at < _DASHBOARD_CLIENT_TOUCH_MIN_INTERVAL_S:
            return
        _dashboard_client_touched_at = now
    path = None
    try:
        from gateway.scale_to_zero import dashboard_client_heartbeat_path
        # The process's own home, whatever profile scope the socket runs in (the watcher reads it).
        path = dashboard_client_heartbeat_path()
        with _dashboard_client_touch_lock:
            if path in _dashboard_client_touch_pending:
                return
            _dashboard_client_touch_pending.add(path)
        _dashboard_client_touch_pool.submit(_touch_dashboard_client_marker, path)
    except Exception:
        _dashboard_client_touch_pending.discard(path)  # a refused submit (shutdown) must not wedge it
        _log.debug("dashboard client heartbeat touch failed", exc_info=True)


def _sanitize_ws_text(text: str) -> str:
    """Return *text* that can be UTF-8 encoded for a WebSocket frame.

    ``json.dumps(..., ensure_ascii=False)`` happily emits lone UTF-16 surrogates; Starlette's
    ``send_text`` then raises ``UnicodeEncodeError``, which used to latch the whole connection
    closed. Same U+FFFD replacement every other Hermes transport applies.

    See #97288.
    """
    return _sanitize_surrogates(text) if text else text


# Max seconds a pool-dispatched handler blocks waiting for the loop to flush a WS frame before we
# give up waiting (the transport is NOT marked dead).
_WS_WRITE_TIMEOUT_S = 10.0
# Max seconds one send_text may await the socket once it is actually running on the loop. A healthy
# socket returns from send_text without waiting (the frame lands in the transport buffer); only kernel
# backpressure parks it, so a GIL/loop stall cannot start this clock. Deliberately 3x the worker wait
# above and under the client's 45s heartbeat deadline (apps/shared json-rpc-gateway): a peer that
# cannot drain ~48 KiB in 30s is gone, and closing here starts its reconnect instead of leaving every
# later frame and RPC reply parked behind it (#106369).
_WS_SEND_DEADLINE_S = 30.0
_WS_LOG_PAYLOAD_PREVIEW = 240
# Frames read ahead of a busy dispatcher. RPCs still start in arrival order (``_place``), but on a
# per-connection task so the read loop keeps answering gateway.ping while a handler blocks (a lock held
# by a long compaction, a GIL-heavy turn): the client's heartbeat deadline measures the transport, not
# handler latency (#108325). A full queue parks the reader — the old serial behaviour.
_WS_DISPATCH_QUEUE_MAX = 256
# The rule: a handler that only projects state (commits nothing, changes no runtime or session state)
# runs beside the serial lane instead of in it. These handlers already run concurrently across
# sockets (Desktop, Ink and a phone on one owner) and take their own locks off the loop, so two of
# them on one socket is nothing new. Under load they take seconds (a large stored transcript, a
# provider's usage API, the command catalog and model list at ~3 s each on a busy gateway), and in
# the serial lane every frame behind them waited too: an interrupt timed out, and the chat's first
# ``prompt.submit`` waited behind Desktop's post-create burst (live: acked 8.2 s after Send).
# A read still leaves the serial queue only when it reaches the head, so it never overtakes a write
# sent before it, and writes keep arrival order among themselves; only the frames AFTER a read stop
# waiting for it. The exception is a manual compress and what queued behind it (``_place``): reads of
# that chat answer from before the summary, which takes minutes.
# ``session.control.read`` is NOT one: the legacy snapshot asks the goal manager whether a loop is
# blocked, which clears an expired wait by saving the whole goal it loaded, and a client applies the
# reply as the loop's state. Beside a later ``/loop pause`` it could undo the persisted pause and
# repaint "active" over the pause push, so it keeps arrival order with the control writes.
_WS_CONCURRENT_READ_METHODS = frozenset({"session.context_breakdown", "session.transcript", "session.account_usage"})
# Desktop's post-create burst. These qualify only on the session authority, whose handlers were read
# as pure projections (gateway/session_ancillary.py, session_config.py, session_discovery.py,
# session_complete_path.py, session_active_list.py); the legacy handlers are a different
# implementation and stay in order. A frame naming a session the authority has not restored yet
# also stays in order: its first dispatch commits that session's compression catch-up
# (``adopt_before_restore``). ``model.options`` qualifies unless ``refresh`` (re-probes providers and
# busts their caches); a normal open reads the disk caches, and the pricing/usage prewarm it starts
# runs in detached threads whichever lane started it. ``setup.status`` reads config, .env and auth.json
# (``_has_any_provider_configured`` never creates or refreshes a credential) and ``inbox.list`` is two
# queries. ``setup.runtime_check`` is NOT one: resolving a runtime can refresh and save a token.
_WS_OWNER_READ_METHODS = frozenset({
    "session.info", "subagent.list", "process.list", "config.get", "commands.catalog", "complete.path",
    "session.active_list", "model.options", "complete.slash", "setup.status", "inbox.list",
})
# What may leave the ordered chain (``_WSDispatchLanes._place``): requests that name one chat this authority
# owns and can neither save a default nor change the connection or another chat, so only that chat's
# frames wait for them. Anything not listed, new methods included, keeps main's order. Besides these: a
# manual compress and a slash command that only reads (``_harmless``). Turns and reopens read the profile's
# settings, so all of them still wait for the chain's newest possible change (``_WS_CHANGES`` in ``last``).
_WS_CHAT_METHODS = frozenset({
    "prompt.submit",  # admits into this chat's queue
    "shell.exec",  # one captured ``!cmd`` in this chat's folder
    "session.resume",  # attaches to a chat already loaded; adopting an unloaded one stays in the chain
    "file.attach", "image.attach_bytes", "media.attach_bytes",  # staged for this chat's next submit
    "rollback.file_restore",  # one file in this chat's folder; may wait for the checkpoint store
})
_WS_CHANGES = object()
# How long a request started on an idle socket holds the frames behind it. Quick requests finish within it,
# so the chats a reconnect reopens still run one at a time and the first (the one on screen) is not
# slowed by the rest; once something slow runs, nothing pays it.
_WS_HEAD_START_S = 0.1
# Running reads per socket (each holds at most one worker thread). Waiting ones sit on a semaphore.
_WS_CONCURRENT_READ_LIMIT = 2
# Reads admitted beyond the running ones; one more parks the reader (as the serial lane did). Sized so
# Desktop's whole post-create burst plus its per-session polls fits: a parked reader would leave the
# ``prompt.submit`` behind that burst unread, which is the wait this lane exists to remove.
_WS_WAITING_READ_LIMIT = 16
# The verbs a person reaches for WHILE a turn runs: Stop, and a mid-thinking correction plus its
# queue edits. They must never wait behind a slow handler on the same socket — a `shell.exec` that
# runs a real command, a cold `session.resume`, a model-list refresh. Parked, the client's request
# deadline expires first: the Desktop answers "Prompt failed: request timed out after 30s:
# session.redirect", its own socket force-close drops the queued frame, and the message the user
# typed never reaches the agent. Leaving the serial lane reorders nothing: the authority fences
# these on the session's ``execution_generation`` under the event-stream lock
# (``gateway/session_busy_controls.py::correct`` → ``check_approval_generation``), so a control
# frame that arrives out of order is refused as stale rather than silently mis-applied.
_WS_CONTROL_METHODS = frozenset({"session.interrupt", "session.redirect", "session.steer",
                                 "prompt.cancel", "prompt.replace_queued", "prompt.steer_queued",
                                 "prompt.send_queued_next",
                                 "client.capabilities", "client.activity"})
# Methods whose server receipt order matters across the serial and control lanes:
# client.activity and INPUT_METHODS share presence ordering; client.hello and client.capabilities
# share transport capability ordering.
_WS_RECEIPT_METHODS = INPUT_METHODS | frozenset({"client.activity", "client.capabilities", "client.hello"})
# Control frames buffered ahead of the control lane; past it the reader parks on
# ``control_pending.put`` (bounded by ``_WS_READER_PARK_DEADLINE_S``), keeping strict arrival order
# among control verbs without spilling onto the serial lane.
_WS_CONTROL_QUEUE_MAX = 8
# How long the control lane may still be answering after the client left, before the authority
# closes the connection out from under it.
_WS_CONTROL_DRAIN_WAIT_S = 5.0
# Max seconds the WS reader (or held-frame admission) may stay parked waiting for lane capacity
# (``pending.put``, ``read_admission.acquire``, ``held_room.acquire``) before the watchdog declares
# the dispatch lane wedged, logs the stuck head, and closes the socket with 1011 so the client can
# reconnect instead of accumulating unread bytes forever (#165300).
_WS_READER_PARK_DEADLINE_S = 60.0
# Max seconds teardown waits after cancelling a stalled lane task.
_WS_STALLED_DRAIN_WAIT_S = 1.0
# What opening a chat needs from its compressing session: an attach and two snapshots, no change. They
# may overtake the running summary (minutes), or a user who leaves the chat and comes back finds it
# refusing to open; behind any other queued frame they keep their place.
_WS_COMPRESS_OVERTAKERS = frozenset({"session.resume", "session.control.read", "approval.pending"})
# A shared socket's frame naming a profile hot-serve is still starting (a chat opened on a profile
# created a moment ago) waits for that start in a lane of its own: on the serial lane every later
# control on the socket, other profiles' prompts and interrupts included, would queue behind it.
# Bounded under the Desktop's 30 s request deadline; a start still running then is refused
# retryably (``runtime_draining``).
_WS_PROFILE_START_WAIT_S = 20.0
# A viewer's answer to an open server→client request (its response frame, a batch clarify's
# ``clarify.lock``) settles in memory and never queues: the serial lane may be running the very handler
# that waits for it (a plugin slash command's ``ctx.ask_choice`` under ``slash.exec``).
_WS_ANSWER_METHODS = frozenset({"clarify.lock"})


def _answers_open_request(req: Any) -> bool:
    from tui_gateway.server_requests import is_response_frame
    return isinstance(req, dict) and (req.get("method") in _WS_ANSWER_METHODS or is_response_frame(req))


@dataclass(slots=True)
class _DesktopCompression:
    params: dict
    task: asyncio.Task
    connection: Any
    resumed: bool = False
    replay_epoch: str | None = None
    disconnected: bool = False


def _compression_destination(connection: Any, req: dict) -> tuple[Any, tuple[int, str]] | None:
    params = req.get("params")
    if connection is None or not isinstance(params, dict):
        return None
    sid, profile = params.get("session_id"), params.get("profile")
    if not isinstance(sid, str) or not sid or (profile is not None and not isinstance(profile, str)):
        return None
    owner = connection.serving_connection(params)
    if owner is None:
        return None
    # Desktop omits profile on the mutation but can spell out "default" on the
    # follow-up snapshot. Resolve both through the same profile router as dispatch.
    return owner, (id(owner.authority), sid)


def _desktop_compression_wait_seconds() -> float:
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    maximum = float(DEFAULT_CONFIG["compression"]["desktop_pending_after_seconds"])
    compression = load_config_readonly().get("compression")
    value = compression.get("desktop_pending_after_seconds") if isinstance(compression, dict) else None
    if type(value) not in (int, float) or value <= 0 or (isinstance(value, float) and not math.isfinite(value)):
        return maximum
    # Leave 30 seconds before the Desktop client's 660-second RPC deadline.
    return float(min(value, maximum))


def _starts_compress(req: Any) -> bool:
    """A manual compress: the one mutation that waits for a model (its summary takes minutes)."""
    params = req.get("params") if isinstance(req, dict) and req.get("method") == "session.mutate" else None
    return isinstance(params, dict) and params.get("operation") == "compress"


def _harmless(req: Any, method: Any, params: dict) -> bool:
    """Listed in ``_WS_CHAT_METHODS``, or as harmless; the caller checks that the chat is owned."""
    if method == "session.resume" and not params.keys().isdisjoint({"title", "latest"}):
        return False  # opens another chat than the one named, maybe an unloaded one
    if method not in ("slash.exec", "command.dispatch"):
        return method in _WS_CHAT_METHODS or _starts_compress(req)
    from gateway.session_commands import _parse, command_verdict
    from hermes_cli.commands import resolve_command
    from persistence.core.errors import AuthorityRefusal
    try:
        name, arg = _parse(params, method == "command.dispatch")
        definition = resolve_command(name)  # None: a skill, plugin or quick command, which may do anything
        return definition is not None and command_verdict(definition.name, arg) == "read"
    except AuthorityRefusal:
        return False


# Per-token streaming frames (STREAMING_EVENT_TYPES) are coalesced: buffered and flushed as a batch on
# a short timer instead of waking the loop once per token (each wakeup competes with the agent turn for
# the GIL). Anything a client must see promptly (tool/approval/status/completion) is non-streaming and
# flushes the buffer ahead of itself, so ordering is preserved. _TOKEN_COALESCE_S: max buffer wait
# (~30 fps; imperceptible). The first token after a quiet window is never held: it flushes on the next
# loop tick, so a turn's first token reaches the client without waiting for the timer.
_TOKEN_COALESCE_S = 0.033

# starlette stays optional at import time; fall back to a generic sentinel.
try:
    from starlette.websockets import WebSocketDisconnect as _WebSocketDisconnect
except ImportError:  # pragma: no cover - starlette is a required install path
    _WebSocketDisconnect = Exception  # type: ignore[assignment]


@dataclass(eq=False)
class _Outgoing:
    """Frames that leave together, and who waits for them."""
    lines: list[str]
    is_current: Callable[[], bool] | None = None
    sent: asyncio.Future[None] | concurrent.futures.Future[None] | None = None
    posted_bytes: int = 0


class WSTransport:
    """Per-connection WS transport. ``write`` is safe from any thread *other than* the loop thread owning the
    socket (pool workers marshal onto the loop and block on the future); from the loop thread itself it would
    deadlock, so it detects that and fires-and-forgets. Loop-thread callers needing completion use ``write_async``."""

    def __init__(self, ws: Any, loop: asyncio.AbstractEventLoop, *, peer: str = "unknown",
                 auth_identity: dict | None = None) -> None:
        self._ws = ws
        self._loop = loop
        self._peer = peer
        #: Server-verified identity from the WS-upgrade credential, stamped by ``web_server_chat._ws_auth_reason``; None
        #: for legacy-token/stdio. RPC params can never populate it: sole identity authority for relay authorship
        #: and for the ``user_id`` the agent is built with (``server._session_auth_user_id``).
        self.auth_identity = auth_identity
        self.desktop_local = False
        #: The client label this peer announced (``client.capabilities`` ``client``, unknown kind removed);
        #: None until it does. Self-declared, attribution only.
        self.client_identity: dict | None = None
        #: Which sessions this peer's user touched lately (gateway/session_presence.py); memory only.
        self.client_presence = ClientPresence()
        #: Bound to a session authority (``handle_ws``): ``client.hello`` is answered by the authority, and
        #: ``gateway.capabilities`` says so (``resumed_handshake``) instead of advertising a fold that
        #: would answer -32601.
        self.has_session_authority = False
        #: That authority's connection: who this peer acts for (``gateway/room_windows.py``).
        self.authority_connection: Any = None
        #: Etag of the skin this socket's ``gateway.ready`` frame carried, so the folded handshake
        #: answers the SAME identity the client compared against (``gateway/session_hello.py``).
        self.skin_etag = ""
        self.host_scoped = False
        #: The served profile home whose skin this peer follows (None = the launch home); see change_watcher.
        self.skin_home: str | None = None
        self._closed = False
        # Everything this client is still to be sent, oldest first, and the one task sending it. The lock guards
        # them and the "armed" flag against worker threads; the timer handle is only touched on the loop thread.
        self._queue_lock = threading.Lock()
        self._queue: collections.deque[_Outgoing] = collections.deque()
        self._sending = False
        self._posted_bytes = 0  # what ``post`` has waiting here
        self._token_flush_handle: asyncio.TimerHandle | None = None
        self._token_flush_armed = False
        self._last_token_flush = float("-inf")
        self._abort_requested = False
        # One socket close per transport: the send-deadline path and abort() both reach for a 1011,
        # and under load both fire — latched on the loop thread so the peer gets a single close frame.
        self._close_scheduled = False

    def _on_loop(self) -> bool:
        try:
            return asyncio.get_running_loop() is self._loop
        except RuntimeError:
            return False

    @accepts_encoded
    def write(self, obj: dict, *, encoded: str | None = None) -> bool:
        if self._closed:
            return False
        line = encoded or serialize_frame(obj, self._peer, _log)
        params = obj.get("params") if isinstance(obj, dict) else None
        if isinstance(params, dict) and params.get("type") in STREAMING_EVENT_TYPES:
            return self._enqueue(_Outgoing([line]), coalesce=True)  # streamed token: the worker returns immediately
        if self._on_loop():
            self._enqueue(_Outgoing([line]))
            return True
        sent: concurrent.futures.Future[None] = concurrent.futures.Future()
        if not self._enqueue(_Outgoing([line], sent=sent)):
            return False
        try:
            sent.result(timeout=_WS_WRITE_TIMEOUT_S)
        except concurrent.futures.TimeoutError:  # builtin TimeoutError on 3.11+
            # The loop is stalled (GIL-heavy turn, delegation), NOT the socket dead: the frame is already
            # queued and goes out once the loop breathes. Latching _closed here permanently silenced
            # live windows after one slow write; the sender latches on a real error.
            _log.warning("ws write slow (loop stalled >%ss) peer=%s — frame left in flight", _WS_WRITE_TIMEOUT_S, self._peer)
        return not self._closed

    def post(self, obj: dict) -> bool:
        """``write`` for a frame every client gets: queue it and return, from any thread. A client that stopped
        reading (asleep, no signal) then delays nobody else. What waits is bounded; past the bound the socket
        closes, as for session events (``FanoutTransport``), and the client reconnects and resyncs."""
        line = serialize_frame(obj, self._peer, _log)
        if self._enqueue(_Outgoing([line], posted_bytes=len(line.encode("utf-8", errors="surrogatepass")))):
            return True
        if not self._closed:
            _log.warning("ws broadcast backlog full peer=%s bytes=%d — closing", self._peer, self._posted_bytes)
            self.abort()
        return False

    def _enqueue(self, batch: _Outgoing, *, coalesce: bool = False) -> bool:
        """The one way out to this client, from any thread: frames reach the socket in the order they got here.
        False when the batch was not taken (closed, or a post past its bound). *coalesce* leaves waking the sender
        to the token timer; whatever is queued behind the token wakes it at once and goes out after it."""
        with self._queue_lock:
            if self._closed or (batch.posted_bytes and self._posted_bytes
                                and self._posted_bytes + batch.posted_bytes > MAX_PENDING_BYTES):
                return False
            self._queue.append(batch)
            self._posted_bytes += batch.posted_bytes
            if not coalesce:
                self._start_sender_locked()
            elif not self._token_flush_armed:
                self._token_flush_armed = True
                # Leading edge: the first token after a quiet window (a turn's first token)
                # flushes on the next loop tick; only the tokens right behind it wait.
                quiet = time.monotonic() - self._last_token_flush >= _TOKEN_COALESCE_S
                self._loop.call_soon_threadsafe(self._arm_token_flush, 0.0 if quiet else _TOKEN_COALESCE_S)
            return not self._closed

    def _start_sender_locked(self) -> None:
        from agent.async_utils import safe_schedule_threadsafe
        if self._sending or not self._queue:
            return
        self._sending = True
        if self._on_loop():
            self._loop.create_task(self._send_queued())
        elif safe_schedule_threadsafe(self._send_queued(), self._loop) is None:
            self._closed = True

    async def _send_queued(self) -> None:
        """The client's only sender; ends when the queue is empty. Once closed it only releases who waits."""
        while True:
            with self._queue_lock:
                if not self._queue:
                    self._sending = False
                    return
                batch = self._queue.popleft()
                self._posted_bytes -= batch.posted_bytes
            try:
                await self._send_batch(batch)
            except asyncio.CancelledError:  # the loop is shutting down
                self._closed = True
            finally:
                if batch.sent is not None and not batch.sent.done():
                    batch.sent.set_result(None)

    def _arm_token_flush(self, delay: float) -> None:  # loop thread
        if not self._closed:
            self._token_flush_handle = self._loop.call_later(delay, self._flush_tokens)

    def _flush_tokens(self) -> None:
        """Timer callback (loop thread): send what the token timer held back."""
        with self._queue_lock:
            self._token_flush_handle = None
            self._token_flush_armed = False
            self._last_token_flush = time.monotonic()
            self._start_sender_locked()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def ws(self) -> Any:
        """The WebSocket this transport writes to (what sign-out tracks a browser tab by)."""
        return self._ws

    async def write_async(self, obj: dict) -> bool:
        """Send from the owning loop; awaits until the frame is on the wire, behind everything queued before it."""
        if self._closed:
            return False
        await self._safe_send_many([serialize_frame(obj, self._peer, _log)])
        return not self._closed

    async def write_many_async(self, frames: list[dict]) -> bool:
        """``write_async`` for an ordered batch: nothing slips between its frames."""
        return await self.write_many_if_current_async(frames, None)

    async def write_many_if_current_async(self, frames: list[dict] | FanoutBatch,
                                          is_current: Callable[[], bool] | None) -> bool:
        """Recheck the batch's owner at each send."""
        if self._closed:
            return False
        lines = frames.lines if isinstance(frames, FanoutBatch) else [
            serialize_frame(frame, self._peer, _log) for frame in frames]
        await self._safe_send_many(lines, is_current=is_current)
        return not self._closed

    async def _safe_send_many(self, lines: list[str], *, is_current: Callable[[], bool] | None = None) -> None:
        """Queue one indivisible batch of pre-serialized frames and wait until it is sent or dropped. A caller
        cancelled meanwhile takes its unsent frames back."""
        sent = self._loop.create_future()
        if self._enqueue(_Outgoing(lines, is_current=is_current, sent=sent)):
            await sent

    async def _send_batch(self, batch: _Outgoing) -> None:
        for line in batch.lines:
            if self._closed or (batch.sent is not None and batch.sent.cancelled()) or (
                    batch.is_current is not None and not batch.is_current()):
                return
            payload = _sanitize_ws_text(line)
            try:
                await asyncio.wait_for(self._ws.send_text(payload), timeout=_WS_SEND_DEADLINE_S)
            except TimeoutError:
                # The loop is responsive (the timer fired) but the socket never drained: unlike the
                # loop-stall wait in write(), this is a dead peer. Latch so queued batches bail,
                # and close the socket so handle_ws's read loop ends and its teardown (session
                # detach/reap, client reconnect) runs. See #106369.
                self._closed = True
                _log.warning("ws send deadline exceeded (socket stalled, loop responsive) peer=%s deadline=%ss — closing",
                             self._peer, _WS_SEND_DEADLINE_S)
                self._loop.create_task(self._close_socket(1011, "send deadline"))
                return
            except UnicodeEncodeError as exc:
                # A single illegal UTF-8 frame (lone surrogate) must not tear down the socket.
                _log.warning("ws send skipped invalid utf-8 frame peer=%s error=%s", self._peer, exc)
                continue
            except Exception as exc:  # health: allow BLE001 -- whatever a send raises, this socket is done
                # Latch before the next batch is taken, so it observes the failure.
                self._closed = True
                _log.warning("ws send failed peer=%s error_type=%s error=%s", self._peer, type(exc).__name__, exc)
                return

    def close(self) -> None:  # loop thread (handle_ws finally), so the TimerHandle is safe
        self._closed = True
        if self._token_flush_handle is not None:
            self._token_flush_handle.cancel()
            self._token_flush_handle = None

    def abort(self) -> None:
        """Close from any thread and drop the socket with 1011 so the client reconnects and replays
        (fanout overflow). One-shot: N mirrored sessions overflowing on this socket schedule one close."""
        self._closed = True
        with self._queue_lock:
            if self._abort_requested:
                return
            self._abort_requested = True
        if self._on_loop():
            self._finish_abort()
            return
        # A loop that already shut down has nothing left to cancel or close.
        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self._finish_abort)

    def _finish_abort(self) -> None:  # loop thread
        self.close()
        self._loop.create_task(self._close_socket(1011, "fanout overflow"))

    async def _close_socket(self, code: int, reason: str) -> None:
        """Close the peer socket so ``handle_ws``'s ``receive_text`` unblocks and its disconnect teardown
        runs. A peer that stopped reading never lets the close frame out (uvicorn's send waits for
        the write buffer to drain); the listener's drain guard aborts that transport instead
        (``hermes_cli.web_server_keepalive.WS_WRITE_STALL_ABORT_S``). One-shot: the
        send-deadline path and ``abort()`` can both schedule this; the first to run on the loop closes,
        the rest return, so the peer never gets a second 1011."""
        if self._close_scheduled:
            return
        self._close_scheduled = True
        try:
            await self._ws.close(code=code)
        except Exception as exc:
            _log.debug("ws close after %s failed peer=%s error=%s", reason, self._peer, exc)


def _ws_peer_label(ws: Any) -> str:
    """``host:port`` when available, else a stable placeholder."""
    client = getattr(ws, "client", None)
    if client is None:
        return "unknown"
    host, port = getattr(client, "host", None) or "unknown", getattr(client, "port", None)
    return f"{host}:{port}" if port is not None else host


def _is_unknown_method(resp) -> bool:
    error = resp.get("error") if isinstance(resp, dict) else None
    return isinstance(error, dict) and error.get("code") == -32601


def _disable_nagle(ws: Any) -> None:
    """Disable Nagle + enable TCP keepalive on the raw socket (best-effort). Without TCP_NODELAY the kernel
    coalesces small per-token frames, so a burst after the model's think-pause lands in one tick and no
    client-side smoothing can recover the cadence. Without keepalive a silently-dropped client (SSH tunnel
    reset, sleep) leaves the leg half-open forever: receive_text() blocks and the disconnect teardown never runs."""
    try:
        scope = getattr(ws, "scope", None) or {}
        transport = (scope.get("extensions") or {}).get("transport") or getattr(ws, "transport", None)
        sock = transport.get_extra_info("socket") if transport is not None else None
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(socket, "TCP_KEEPIDLE"):  # Linux
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
            elif hasattr(socket, "TCP_KEEPALIVE"):  # macOS idle seconds
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 30)
    except Exception as exc:  # pragma: no cover - best-effort tuning
        _log.debug("ws TCP_NODELAY skip: %s", exc)


def _authority_connection(ws: Any, transport: WSTransport, auth_identity: dict | None, operator: bool):
    """The session-authority connection for this socket (route scope, else app state), or None
    when this backend has no authority and requests go to the legacy ``server.dispatch``."""
    authority = (getattr(ws, 'scope', None) or {}).get('hermes.session_authority') or getattr(
        getattr(getattr(ws, 'app', None), 'state', None), 'session_authority', None)
    if authority is None:
        return None
    from tui_gateway.methods_provider_auth import register_session_authority
    register_session_authority(authority)
    from gateway.session_controls import AuthorityConnection
    return AuthorityConnection(authority, transport, auth_identity or {}, operator=operator)


async def _dispatch_request(authority_connection: Any, req: Any, req_method: Any, transport: WSTransport) -> Any:
    """One request through the authority when attached, else the legacy dispatcher. A request from the
    local Desktop runs as work for it (the welcome trial and onboarding key on that), and so do the
    threads it hands off to: ``to_thread`` and the legacy pool copy this context."""
    from hermes_cli.process_identity import serving_local_desktop
    from tui_gateway.server_requests import resolve_pinned_response
    if authority_connection is not None and resolve_pinned_response(req, transport):
        # The answer to a request a sidecar RPC sent back to THIS socket (vault.preview.fill's page
        # scripts); the authority's own registry never holds those ids.
        return None
    with serving_local_desktop(getattr(transport, "desktop_local", False)):
        if authority_connection is None:
            return await asyncio.to_thread(server.dispatch, req, transport)
        from tui_gateway.connection_capabilities import owner_draining
        runner = getattr(getattr(authority_connection, "authority", None), "runner", None)
        with owner_draining(bool(getattr(runner, "_draining", False))):
            return await _dispatch_authority(authority_connection, req, req_method, transport)


async def _dispatch_authority(authority_connection: Any, req: Any, req_method: Any, transport: WSTransport) -> Any:
    """The authority's answer, or the sidecar's for a method only the sidecar registers (inside the
    caller's ``owner_draining``, so a capability declaration there sees the restart wait too)."""
    resp = await authority_connection.dispatch(req)
    actor = authority_connection.actor
    if (_is_unknown_method(resp) and req_method in server._methods
            and legacy_fallback_allowed(actor, req_method)):
        # Session verbs live on the authority; everything else the sidecar still
        # registers (pet, wake word, connectors) keeps its legacy handler. A legacy
        # session writer keeps the authority's -32601 (ws_legacy_fallback), as does a
        # method neither side knows, which the client's capability fallbacks key on.
        resp = await asyncio.to_thread(dispatch_legacy, server, req, transport, actor)
    return resp


def _start_backend_liveness() -> None:
    """Backend heartbeat refresher + startup orphan sweep (idempotent, once per process); a
    failure of either is logged and never blocks the connection."""
    for start, what in (
        (server._start_backend_heartbeat_refresher, "backend heartbeat refresher start"),
        (server._schedule_startup_orphan_sweep, "startup orphan sweep scheduling"),
        (server._start_cache_expiry_compactor, "cache-expiry compactor start"),
    ):
        try:
            start()
        # health: allow BLE001 -- liveness boundary; logs the traceback (exc_info) via _log, a name ruff does not treat as a logger
        except Exception:
            _log.warning("%s failed", what, exc_info=True)


class _SendFailed(Exception):
    """Raised by handle_ws._reply when a reply could not be written: ends the read loop."""


class _LaneStalled(Exception):
    """Raised when a WS reader/held-lane admission wait stays parked past _WS_READER_PARK_DEADLINE_S."""


def _cancelling() -> bool:
    """True when the running task (the connection) is being cancelled: server shutdown."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def _settle(tasks: set[asyncio.Task], *, cancel: bool, bounded: bool) -> None:
    """Teardown's one join rule: optionally cancel *tasks*, then wait for them — bounded by
    ``_WS_STALLED_DRAIN_WAIT_S`` once a lane stalled, since a wedged handler may never finish."""
    if cancel:
        for task in tasks:
            task.cancel()
    if not tasks:
        return
    if bounded:
        await asyncio.wait(set(tasks), timeout=_WS_STALLED_DRAIN_WAIT_S)
    else:
        await asyncio.gather(*tasks, return_exceptions=True)


class _WSDispatchLanes:
    """One connection's dispatch lanes and their teardown.

    * ordered frames: ``dispatcher`` takes ``pending`` in arrival order and gives each frame a task that
      first waits for the frames it must follow (``_place``): the chain, its own chat, or both. Every wait
      points at an earlier frame, so none can deadlock;
    * control lane (``_WS_CONTROL_METHODS``): ``control_pending`` drained by ``control_dispatcher``, so a
      Stop / correction never waits on the serial lane's in-flight handler;
    * concurrent reads (``_WS_CONCURRENT_READ_METHODS``): bounded tasks beside the serial lane;
    * held lanes: frames waiting for a profile's start, one task per start.

    A reply that cannot be written sets ``send_failed`` (ends the reader). A reader park past
    ``_WS_READER_PARK_DEADLINE_S`` trips the watchdog, which sets the permanent ``lane_stalled`` flag
    before any await: a later reply failure may still record its own outcome, but can never turn the
    stalled-lane teardown (cancel everything, bounded waits) back into the drain that would wait
    forever for the wedged handler. ``handle_ws`` owns the handshake, the frame reads and the close.

    Module constants are read at call time so tests can monkeypatch them."""

    def __init__(self, peer: str) -> None:
        self.peer = peer
        self.transport: WSTransport | None = None
        self.authority_connection: Any = None
        self.disconnect_reason = "not_connected"
        self.lane_stalled = False
        self.dispatch_crashes = self.send_failures = 0
        self.pending: asyncio.Queue = asyncio.Queue(maxsize=_WS_DISPATCH_QUEUE_MAX)
        self.control_pending: asyncio.Queue = asyncio.Queue(maxsize=_WS_CONTROL_QUEUE_MAX)
        self.dispatcher: asyncio.Task | None = None
        self.control_dispatcher: asyncio.Task | None = None
        self.active_control_req: tuple[Any, Any] | None = None
        self.concurrent_reads: set[asyncio.Task] = set()
        self.started_reads: set[asyncio.Task] = set()
        self.concurrent_read_slots = asyncio.Semaphore(_WS_CONCURRENT_READ_LIMIT)
        # Running + waiting reads: taken by the reader before a read is queued, so a flood parks it.
        self.read_admission = asyncio.Semaphore(_WS_CONCURRENT_READ_LIMIT + _WS_WAITING_READ_LIMIT)
        # Set when a lane could not send a reply (or the watchdog tripped): ends the reader without
        # cancelling the handler the serial lane is running.
        self.send_failed: asyncio.Future = asyncio.get_running_loop().create_future()
        self.stop = object()  # queue sentinel; a JSON ``null`` frame parses to None, so None can't be it
        # Frames waiting for a profile's start, per start, in arrival order; one lane task drains each.
        self.held: dict[str, collections.deque] = {}
        self.held_lanes: set[asyncio.Task] = set()
        # Ordered and held frames count against one bound: once that many wait, the dispatcher waits
        # for room, the queue fills and the reader parks, as it does behind a busy handler.
        self.held_room = asyncio.Semaphore(_WS_DISPATCH_QUEUE_MAX)
        # Set once the client is gone: frames still waiting for a start are dropped, not run for nobody.
        self.client_gone = asyncio.Event()
        # The start each lane still waits for, and the lanes the disconnect dropped: decided when the
        # client leaves, so a start that ends a moment later (before the lane resumes) cannot run them.
        self.held_waiting: dict[str, asyncio.Event] = {}
        self.held_dropped: set[str] = set()
        # The unfinished ordered frames, oldest first. ``last``: the newest one of each chat, by session id,
        # the chain (None) and what may change a setting (``_WS_CHANGES``). ``compressing``: per chat, its
        # newest unfinished manual compress, and what a read and an open of the chat wait for meanwhile: never
        # for a summary, a repeated compress included. All three also sit in ``held_lanes``.
        self.frames: dict[asyncio.Task, Any] = {}
        self.last: dict[Any, asyncio.Task] = {}
        self.compressing: dict[Any, tuple[asyncio.Task, set[asyncio.Task], set[asyncio.Task]]] = {}
        self.desktop_compressions: dict[tuple[int, str], _DesktopCompression] = {}
        # Own compression before and after the dispatch frame hands back a pending receipt.
        self._desktop_compression_tasks: set[asyncio.Task] = set()
        self._connection_task = asyncio.current_task()
        # Server monotonic receipt stamps ``(received_at, seq)`` for queued cross-lane-ordered frames,
        # keyed by id(req) so the wire dict is never mutated and bare object() transports stay untouched.
        self._received_at: dict[int, tuple[float, int] | float] = {}
        self._receipt_seq = itertools.count(1)

    # -- replies -----------------------------------------------------------------------------------

    def _fail(self) -> None:
        if not self.send_failed.done():
            self.send_failed.set_result(None)

    async def reply(self, frame: dict, reason: str, msg: str, *args: Any) -> None:
        """write_async; on failure record *reason* (never over a stall), log *msg* and raise _SendFailed."""
        assert self.transport is not None
        if not await self.transport.write_async(frame):
            if not self.lane_stalled:
                self.disconnect_reason = reason
            self.send_failures += 1
            _log.warning(msg, *args)
            raise _SendFailed

    @staticmethod
    def error(code: int, message: str, req_id: Any) -> dict:
        return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": req_id}

    async def _dispatch_desktop_compression(self, req: dict, owner: Any, key: tuple[int, str]) -> dict:
        assert self.transport is not None
        params = {name: value for name, value in req["params"].items() if name != "profile"}
        current = self.desktop_compressions.get(key)
        if current is not None and current.params != params and current.task.done():
            # A Desktop that never finished its snapshot read is free to try a new compression.
            current.resumed = True
            self._finish_desktop_compression(key, current)
            current = None
        if current is not None:
            if current.params != params:
                return self.error(4001, "session_busy", req["id"])
        else:
            if len(self.desktop_compressions) >= _WS_DISPATCH_QUEUE_MAX:
                return await _dispatch_request(self.authority_connection, req, "session.mutate", self.transport)
            from gateway.session_authorities import async_owner_scope
            async with async_owner_scope(owner.authority):
                wait_seconds = await asyncio.to_thread(_desktop_compression_wait_seconds)
            if self._stopping_desktop_compressions():
                raise asyncio.CancelledError
            task = asyncio.create_task(_dispatch_request(self.authority_connection, req, "session.mutate", self.transport))
            self._desktop_compression_tasks.add(task)
            task.add_done_callback(self._desktop_compression_tasks.discard)
            try:
                await asyncio.wait({task}, timeout=wait_seconds)
                if self._stopping_desktop_compressions():
                    raise asyncio.CancelledError
            except asyncio.CancelledError:
                await _settle({task}, cancel=not task.cancelling(), bounded=True)
                raise
            if task.done():
                return task.result()
            current = self.desktop_compressions[key] = _DesktopCompression(params, task, owner)
            task.add_done_callback(lambda _: self._finish_desktop_compression(key, current))
        return {"jsonrpc": "2.0", "id": req["id"], "result": {
            "session_id": key[1], "operation": "compress", "status": "pending",
            "message": "compression still running in the background"}}

    def _finish_desktop_compression(self, key: tuple[int, str], pending: _DesktopCompression) -> None:
        task = pending.task
        if not task.done() or task.cancelled():
            return
        error = task.exception()
        if self._stopping_desktop_compressions():
            return
        assert self.transport is not None
        disconnected = pending.disconnected or self.client_gone.is_set() or self.transport.closed
        if (not pending.resumed and not disconnected) or self.desktop_compressions.get(key) is not pending:
            return
        del self.desktop_compressions[key]
        response = task.result() if error is None else {}
        if error is not None:
            _log.error("deferred compression failed peer=%s session=%s", self.peer, key[1], exc_info=error)
        result = response.get("result", {})
        summary = result.get("summary") or {}
        refused = error is not None or "error" in response
        if refused:
            refusal = response.get("error", {})
            detail = (refusal.get("data") or {}).get("detail") or refusal.get("message", "internal error")
            kind, text = "ready", f"Compression failed: {detail}"
        elif result.get("status") == "preview":
            kind, text = "ready", "\n".join(result.get("lines", ())) or "Compression preview ready"
        elif result.get("status") == "noop":
            kind, text = "ready", summary.get("headline") or "No changes from compression"
        else:
            count = result.get("message_count")
            kind = "compacted"
            text = summary.get("headline") or (
                f"Compressed context: {count} messages retained" if count is not None else "Context compression complete")
        _, sid = key
        authority = pending.connection.authority
        live = authority.sessions.get(sid)
        # A successful receipt attests the caller's control grant. Use the owner's sequenced stream
        # for that result, including across reconnects. Keep refusal details on the requesting socket.
        stream = getattr(live, "event_stream", None) if "result" in response else None
        if refused and disconnected and pending.resumed and live is not None:
            from gateway.session_contract import SessionRef
            from persistence.core.errors import AuthorityRefusal
            try:
                authority.authorize(pending.connection.actor, SessionRef(authority.profile_id, sid), "session:control")
            except AuthorityRefusal:
                pass
            else:
                stream = live.event_stream
                text = "Context compression failed"

        def publish(event_type, payload):
            if stream is not None:
                # This manual result belongs to the chat, independent of any turn starting meanwhile.
                stream.publish(sid, payload, event_type=event_type, execution={})
            elif not disconnected:
                event = {"type": event_type, "session_id": sid, "payload": payload}
                if pending.replay_epoch is not None:
                    event["replay_epoch"] = pending.replay_epoch
                self.transport.write({"jsonrpc": "2.0", "method": "event", "params": event})

        publish("status.update", {"kind": kind, "text": text})
        if refused or summary.get("aborted"):
            # The ready edge consumes Desktop's pending state and adds the result to the chat.
            # Replace its generic completion toast with the same result at the error level.
            publish("notification.show", {"key": f"session-compress:{sid}", "level": "error",
                                          "kind": "ttl", "text": text, "ttl_ms": 5000})

    async def dispatch_one(self, req: Any) -> None:
        """Dispatch one request and write its inline reply."""
        req_id = req.get("id") if isinstance(req, dict) else None
        req_method = req.get("method") if isinstance(req, dict) else None
        transport = self.transport
        assert transport is not None  # lanes start only after handle_ws binds the transport
        client = getattr(transport, "client_identity", None) or {}
        desktop_compress = req_id is not None and client.get("kind") == "desktop" and _starts_compress(req)
        # The pending receipt's follow-up read has no open/activation options. An unrelated tab
        # activation overtaking it must not consume the compression's completion event.
        params = req.get("params") if isinstance(req, dict) else None
        snapshot_read = (req_method == "session.resume" and isinstance(params, dict)
                         and params.get("source") == "desktop"
                         and params.keys() <= {"session_id", "profile", "source"})
        destination = (_compression_destination(self.authority_connection, req)
                       if desktop_compress or (snapshot_read and self.desktop_compressions) else None)
        pending = self.desktop_compressions.get(destination[1]) if snapshot_read and destination else None
        # dispatch() may schedule long handlers on the pool; it returns None then and the worker
        # writes the response itself via transport.write (a separate thread, so that is the safe
        # path). Inline handlers return the response dict, written here from the loop.
        received = getattr(self, "_received_at", None)
        stamp = received.pop(id(req), None) if received is not None and isinstance(req, dict) else None
        received_at, receipt_seq = stamp if isinstance(stamp, tuple) else (stamp, 0)
        try:
            with presence_receipt_time(received_at, receipt_seq):
                if desktop_compress and destination is not None:
                    resp = await self._dispatch_desktop_compression(req, *destination)
                else:
                    resp = await _dispatch_request(self.authority_connection, req, req_method, transport)
        # health: allow BLE001 -- dispatch boundary: logs the traceback (_log.exception) and answers -32603
        except Exception:
            self.dispatch_crashes += 1
            _log.exception("ws dispatch crash peer=%s id=%s method=%s", self.peer, req_id, req_method)
            await self.reply(self.error(-32603, "internal error", req_id), "send_failed_after_dispatch_crash",
                             "ws dispatch-crash reply send failed peer=%s id=%s method=%s", self.peer, req_id, req_method)
            return
        if resp is not None:
            await self.reply(resp, "send_failed_after_response",
                             "ws response send failed peer=%s id=%s method=%s", self.peer, req_id, req_method)
            if pending is not None and "result" in resp:
                # The canonical Desktop resumes after the pending receipt, before it arms its UI
                # notice. Send the terminal event only after that reply has gone onto the wire.
                pending.resumed = True
                pending.replay_epoch = resp.get("result", {}).get("replay_epoch")
                self._finish_desktop_compression(destination[1], pending)

    # -- lanes -------------------------------------------------------------------------------------

    def start(self) -> None:
        self.dispatcher = asyncio.create_task(self._dispatch_loop())
        self.control_dispatcher = asyncio.create_task(self._dispatch_control_loop())

    async def _dispatch_concurrent_read(self, req: Any) -> None:
        async with self.concurrent_read_slots:
            self.started_reads.add(asyncio.current_task())
            try:
                await self.dispatch_one(req)
            except _SendFailed:
                # A failed response ends the reader even from the concurrent lane, never by
                # cancelling the serial lane's in-flight handler.
                self._fail()
                raise

    def _start_read(self, req: Any, room: asyncio.Semaphore) -> None:
        """Run *req* beside the lanes; *room* is the admission it already holds."""
        task = asyncio.create_task(self._dispatch_concurrent_read(req))
        self.concurrent_reads.add(task)
        task.add_done_callback(lambda done: self._finish_concurrent_read(done, room))

    def _finish_concurrent_read(self, task: asyncio.Task, room: asyncio.Semaphore) -> None:
        # Here, not in the task: a task cancelled before its first step never runs its body.
        room.release()
        self.concurrent_reads.discard(task)
        self.started_reads.discard(task)
        with contextlib.suppress(asyncio.CancelledError, _SendFailed):
            task.result()

    async def _drain(self, frames: collections.deque) -> None:
        """Dispatch one lane's frames in arrival order, those that join meanwhile included."""
        while frames:
            await self.dispatch_one(frames[0])
            frames.popleft()
            self.held_room.release()

    def _place(self, req: Any, method: Any) -> tuple[set[asyncio.Task], set[Any]]:
        """What *req* waits for, and the keys of ``last`` it takes, so what waits for it.

        Every frame follows its own chat's earlier frames. All but the harmless ones also follow each other,
        in one chain, as every frame of the socket does without a session authority."""
        params = self._params(req)
        sid = params.get("session_id")
        sid = sid if isinstance(sid, str) and sid else None
        harmless = sid and _harmless(req, method, params) and self._owned(req, params)
        # A session list writes nothing; one by title may restore the chat it finds.
        reads = "title" not in params if method == "session.list" else (
            self._concurrent_read(req, method) and self._runs_beside(req, method))
        holds = {sid} if harmless else {sid, None} if reads else {sid, None, _WS_CHANGES}
        waits = {self.last[key] for key in holds | {_WS_CHANGES} if key in self.last}
        summary, read_waits, open_waits = self.compressing.get(sid, (None, set(), set())) if sid else (None, set(), set())
        if summary:
            newest = {self.last.get(sid)}
            if self._concurrent_read(req, method):
                return waits - newest | read_waits, holds - {sid}
            if method in _WS_COMPRESS_OVERTAKERS and newest == {summary}:
                return waits - newest | open_waits, holds - {sid}
        # A manual compress and what queues behind it hold only their own chat: the summary takes minutes.
        return waits, {sid} if summary or _starts_compress(req) else holds

    def _owned(self, req: Any, params: dict) -> bool:
        """The chat *req* names is live on the authority dispatch routes it to: a sibling profile's when
        ``profile`` names one. False while that profile starts, and without an authority."""
        connection = self.authority_connection
        if connection is None or connection.awaits_profile_start(req, self.held) is not None:
            return False
        target = connection.serving_connection(params)
        return target is not None and params.get("session_id") in getattr(target.authority, "sessions", {})

    async def _run_frame(self, req: Any, method: Any, waits: set[asyncio.Task]) -> None:
        """One ordered frame, holding one ``held_room``. A read, or a frame for a profile still starting,
        hands that room on and ends here, so what follows it stops waiting."""
        handed_on = False
        try:
            if waits:
                await asyncio.wait(waits)
            if self.send_failed.done():
                return
            if self._concurrent_read(req, method) and self._runs_beside(req, method):
                if not self.client_gone.is_set():  # else nobody reads the reply
                    self._start_read(req, self.held_room)
                    handed_on = True
            elif self._hold_for_profile_start(req):
                handed_on = True
            else:
                await self.dispatch_one(req)
        except _SendFailed:
            self._fail()
        finally:
            if not handed_on:
                self.held_room.release()

    def _frame_done(self, task: asyncio.Task) -> None:
        del self.frames[task]
        self.held_lanes.discard(task)
        self.last = {key: last for key, last in self.last.items() if last is not task}
        self.compressing = {key: entry for key, entry in self.compressing.items() if entry[0] is not task}

    async def _start_frame(self, req: Any, method: Any) -> None:
        await self.bounded_park(self.held_room.acquire(), "held_room.acquire")
        waits, holds = self._place(req, method)
        task = asyncio.create_task(self._run_frame(req, method, waits))
        self.frames[task] = req
        self.held_lanes.add(task)
        task.add_done_callback(self._frame_done)
        if _starts_compress(req):
            for sid in holds:
                running, read_waits, open_waits = self.compressing.get(sid, (None, waits, waits))
                # Asked for again: reads still answer from before the first summary, and so does an open
                # unless something else was queued in between.
                self.compressing[sid] = (task, read_waits, open_waits if running is self.last.get(sid) else waits)
        self.last.update(dict.fromkeys(holds, task))
        # A client sends ``client.hello`` first and other requests before its answer; those depend on what it
        # declares (capabilities, the replay cursors ``session.resume`` reads), so it runs alone.
        hello = method == "client.hello"
        if hello or len(self.frames) == 1:
            await asyncio.wait({task, self.send_failed}, timeout=None if hello else _WS_HEAD_START_S,
                               return_when=asyncio.FIRST_COMPLETED)

    async def _dispatch_after_start(self, key: str, started: asyncio.Event) -> None:
        """Dispatch the frames held for one start, in arrival order, once it ends or the wait runs out
        (the authority then refuses a profile still starting retryably). A frame for that profile read
        meanwhile joins the queue instead of overtaking it on the serial lane. A client that leaves
        before the start ends drops them: nobody reads those replies."""
        try:
            waits = {asyncio.ensure_future(started.wait()), asyncio.ensure_future(self.client_gone.wait())}
            try:
                await asyncio.wait(waits, timeout=_WS_PROFILE_START_WAIT_S, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()
            del self.held_waiting[key]  # dispatching from here on: a later disconnect lets these frames finish
            frames = self.held[key]
            if key in self.held_dropped:
                for _ in frames:
                    self.held_room.release()
                frames.clear()
            await self._drain(frames)
        except _SendFailed:
            self._fail()
        finally:
            self.held_waiting.pop(key, None)  # cancelled while waiting (server shutdown)
            self.held_dropped.discard(key)
            del self.held[key]

    def _hold_for_profile_start(self, req: Any) -> bool:
        authority = self.authority_connection
        start = authority.awaits_profile_start(req, self.held) if authority is not None else None
        if start is None:
            return False
        key, started = start
        if key in self.held:
            self.held[key].append(req)
            return True
        self.held[key] = collections.deque([req])
        assert started is not None  # a start not held yet comes from the registry, with its event
        self.held_waiting[key] = started
        if self.client_gone.is_set() and not started.is_set():
            self.held_dropped.add(key)  # read before the disconnect, for a start that had not ended by it
        lane = asyncio.create_task(self._dispatch_after_start(key, started))
        self.held_lanes.add(lane)
        lane.add_done_callback(self.held_lanes.discard)
        return True

    async def _next_request(self) -> Any:
        """The next queued frame, or ``stop`` once a lane failed to send a reply."""
        step = asyncio.ensure_future(self.pending.get())
        await asyncio.wait({step, self.send_failed}, return_when=asyncio.FIRST_COMPLETED)
        if step.done():
            return self.stop if self.send_failed.done() else step.result()
        step.cancel()
        return self.stop

    @staticmethod
    def _params(req: Any) -> dict:
        params = req.get("params") if isinstance(req, dict) else None
        return params if isinstance(params, dict) else {}

    @staticmethod
    def _any_socket_read(method: Any, params: dict) -> bool:
        """Reads that run beside the lane on every socket, authority or not (main's set)."""
        return method in _WS_CONCURRENT_READ_METHODS or (method == "model.options" and params.get("picker_usage") is True)

    def _concurrent_read(self, req, method) -> bool:
        """May this frame take a read slot? Fixed per frame, so admission is taken and released once."""
        params = self._params(req)
        if self._any_socket_read(method, params):
            return True
        return (self.authority_connection is not None and method in _WS_OWNER_READ_METHODS
                and params.get("refresh") is not True)

    def _runs_beside(self, req: Any, method: Any) -> bool:
        """At the queue head: an owner projection runs beside the lane only for a session already live
        on this authority (or none): a cold one's first dispatch commits its compression catch-up
        (``adopt_before_restore``), which stays in order. Nothing waits for a profile's start."""
        connection = self.authority_connection
        if connection is not None and connection.awaits_profile_start(req, self.held) is not None:
            return False
        params = self._params(req)
        if self._any_socket_read(method, params):
            return True
        return not params.get("session_id") or self._owned(req, params)

    async def _dispatch_loop(self) -> None:
        """Start frames in arrival order; bounded read-only projections run alongside them."""
        while (req := await self._next_request()) is not self.stop:
            method = req.get("method") if isinstance(req, dict) else None
            if self._concurrent_read(req, method):
                if not self._place(req, method)[0] and self._runs_beside(req, method):
                    self._start_read(req, self.read_admission)
                    continue
                # It waits its turn as an ordered frame, without the admission that keeps the reader moving.
                self.read_admission.release()
            await self._start_frame(req, method)

    async def _dispatch_control_loop(self) -> None:
        """Drain the control lane in its own arrival order, independently of the serial lane.

        Two frames the user sent in sequence (Stop, then a correction) still dispatch in that
        order; what they no longer wait behind is everything else on the socket."""
        while (req := await self.control_pending.get()) is not self.stop:
            req_id = req.get("id") if isinstance(req, dict) else None
            req_method = req.get("method") if isinstance(req, dict) else None
            self.active_control_req = (req_id, req_method)
            try:
                await self.dispatch_one(req)
            except _SendFailed:
                # A control reply that cannot be written ends the reader exactly as the serial
                # lane's or a concurrent read's failure does (see ``_dispatch_concurrent_read``).
                # Without the signal the read loop stays parked in ``receive_text()`` behind a dead
                # dispatcher, and later control frames pile up in a queue nothing drains.
                self._fail()
                return
            finally:
                self.active_control_req = None

    async def queue_request(self, req: Any, *, received_at: float | None = None) -> None:
        """Route one frame read off the socket onto its lane (the reader parks while a lane is full)."""
        if _answers_open_request(req):
            await self.dispatch_one(req)
            return
        method = req.get("method") if isinstance(req, dict) else None
        received = getattr(self, "_received_at", None)
        recorded_at = received is not None and received_at is not None and method in _WS_RECEIPT_METHODS
        if recorded_at:
            seq = getattr(self, "_receipt_seq", None)
            received[id(req)] = (received_at, next(seq) if seq is not None else 0)
        try:
            if method in _WS_CONTROL_METHODS:
                # Sorted onto the control lane by the READER, before the serial queue: a frame parked
                # in ``pending`` behind the handler the serial lane is inside is exactly what the
                # caller's request deadline kills. Past the control bound the reader parks on
                # ``control_pending.put`` (bounded by the stalled-lane watchdog), keeping arrival
                # order among control verbs instead of spilling ahead onto the serial lane.
                await self.bounded_park(self.control_pending.put(req), "control_pending.put")
                return
            if self._concurrent_read(req, method):
                # A read past the waiting cap parks the reader, as the serial lane did; released
                # when its task ends (a read cancelled before it ran releases it too).
                await self.bounded_park(self.read_admission.acquire(), "read_admission.acquire")
            await self.bounded_park(self.pending.put(req), "pending.put")
        except BaseException:
            if recorded_at:
                received.pop(id(req), None)
            raise

    # -- waits -------------------------------------------------------------------------------------

    async def bounded_park(self, aw: Any, stage: str) -> Any:
        """Await lane capacity bounded by ``_WS_READER_PARK_DEADLINE_S``; if wedged, log the stuck
        head, close with 1011, and abort so the socket cannot sit open-but-unread forever (#165300)."""
        assert self.dispatcher is not None
        started_at = time.monotonic()
        step = asyncio.ensure_future(aw)
        waiters: set[asyncio.Future[Any]] = {step, self.send_failed}
        if asyncio.current_task() is not self.dispatcher:
            waiters.add(self.dispatcher)
        try:
            done, _ = await asyncio.wait(waiters, timeout=_WS_READER_PARK_DEADLINE_S,
                                         return_when=asyncio.FIRST_COMPLETED)
            if step in done:
                return step.result()
            if done:
                raise _SendFailed
            await self._trip_watchdog(stage, time.monotonic() - started_at)
            raise _LaneStalled
        finally:
            step.cancel()

    async def _trip_watchdog(self, stage: str, elapsed: float) -> None:
        # Latched before the first await: a reply failing while the socket closes must not undo it.
        self.lane_stalled = True
        self._cancel_desktop_compressions()
        self.disconnect_reason = "dispatch_lane_stalled"
        is_control = stage == "control_pending.put"
        oldest = next(iter(self.frames.values()), None)  # running: it waits for nothing older
        serial_req = (oldest.get("id"), oldest.get("method")) if isinstance(oldest, dict) else None
        active_req = self.active_control_req if is_control else serial_req
        queue_depth = self.control_pending.qsize() if is_control else self.pending.qsize()
        head_id, head_method = active_req if active_req is not None else (None, None)
        _log.warning(
            "ws dispatch lane stalled peer=%s stage=%s elapsed=%.2fs queue_depth=%d "
            "head_method=%s head_id=%s — closing",
            self.peer, stage, elapsed, queue_depth, head_method, head_id,
        )
        self._fail()
        if self.transport is not None:
            self.transport.close()
            await self.transport._close_socket(1011, "dispatch lane stalled")

    async def unless_failed(self, aw: Any) -> Any:
        """Await *aw*, or raise _SendFailed once a reply could not be sent (the dispatcher ended on one,
        or another lane failed one)."""
        assert self.dispatcher is not None
        step = asyncio.ensure_future(aw)
        try:
            await asyncio.wait({step, self.dispatcher, self.send_failed}, return_when=asyncio.FIRST_COMPLETED)
            if step.done():
                return step.result()
            raise _SendFailed
        finally:
            step.cancel()  # no-op once done

    # -- teardown ----------------------------------------------------------------------------------

    def _client_left(self) -> None:
        """At the disconnect, with no yield: drop every held lane whose start has not ended yet. A lane
        that already dispatches keeps going (a viewer leaving never stops a turn)."""
        self.client_gone.set()
        self.held_dropped.update(key for key, started in self.held_waiting.items() if not started.is_set())

    def _stopping_desktop_compressions(self) -> bool:
        # A child or done callback cannot use _cancelling(): only the connection
        # task observes server cancellation, even before its next await unwinds.
        task = self._connection_task
        return self.lane_stalled or (task is not None and task.cancelling() > 0)

    def _cancel_desktop_compressions(self) -> None:
        self.desktop_compressions.clear()
        for task in self._desktop_compression_tasks:
            if not task.cancelling():
                task.cancel()

    async def _settle_desktop_compressions(self) -> None:
        self._cancel_desktop_compressions()
        await _settle(self._desktop_compression_tasks, cancel=False, bounded=self.lane_stalled)

    async def shutdown(self) -> None:
        """End every lane. A normal disconnect lets in-flight work and queued frames finish (a control
        verb the client already sent still gets its answer); server shutdown cancels at once; a stalled
        lane cancels everything with bounded waits so teardown never deadlocks on the wedged handler."""
        self._client_left()
        stalled = self.lane_stalled
        shutting_down = stalled or _cancelling()
        if shutting_down:
            self._cancel_desktop_compressions()
        try:
            await self._end_dispatcher(stalled)
            stalled = self.lane_stalled  # the dispatcher can trip the watchdog while draining
            if stalled and not shutting_down:
                self._cancel_desktop_compressions()
                shutting_down = True
            await self._end_control(stalled)
            for read in self.concurrent_reads:
                if shutting_down or read not in self.started_reads:
                    read.cancel()  # reads that never started are dropped: their client is gone
            await _settle(self.concurrent_reads, cancel=False, bounded=stalled)
            while self.held_lanes:  # again: a frame may have handed its request to a profile's held lane
                await _settle(self.held_lanes, cancel=shutting_down or _cancelling(), bounded=stalled)
                await asyncio.sleep(0)  # a finished lane leaves the set in its callback: without a yield this never ends
                if stalled:
                    break
        finally:
            if self._stopping_desktop_compressions():
                # Cancellation can first arrive while draining an ordinary disconnect.
                await self._settle_desktop_compressions()
            else:
                # The Desktop may reconnect with its pending notice still armed. Let the authoritatively
                # completed mutation publish to the session stream even after this viewer has detached.
                for key, pending in tuple(self.desktop_compressions.items()):
                    pending.disconnected = True
                    self._finish_desktop_compression(key, pending)
        getattr(self, "_received_at", {}).clear()

    async def _end_dispatcher(self, stalled: bool) -> None:
        dispatcher = self.dispatcher
        if dispatcher is None:
            return
        if stalled:
            dispatcher.cancel()
            await asyncio.wait({dispatcher}, timeout=_WS_STALLED_DRAIN_WAIT_S)
        elif _cancelling():
            dispatcher.cancel()
            await asyncio.wait({dispatcher})
        else:
            with contextlib.suppress(_SendFailed):
                await self.unless_failed(self.pending.put(self.stop))
            await asyncio.wait({dispatcher})
        if dispatcher.done():
            failure = None if dispatcher.cancelled() else dispatcher.exception()
            if failure is not None and not isinstance(failure, (_SendFailed, _LaneStalled)):
                _log.error("ws dispatcher failed peer=%s", self.peer, exc_info=failure)

    async def _end_control(self, stalled: bool) -> None:
        control = self.control_dispatcher
        if control is None:
            return
        if stalled or _cancelling():
            control.cancel()
        else:
            with contextlib.suppress(asyncio.QueueFull):
                self.control_pending.put_nowait(self.stop)
            await asyncio.wait({control}, timeout=_WS_CONTROL_DRAIN_WAIT_S)
            if not control.done():
                control.cancel()
        # Joined before any verdict is read: `.exception()` on a task that is cancelling but not yet
        # finished raises InvalidStateError, and that would abort this teardown before the concurrent
        # reads (and the authority close) ever ran.
        await _settle({control}, cancel=False, bounded=stalled)
        if control.done() and not control.cancelled():
            failure = control.exception()
            if failure is not None and not isinstance(failure, _SendFailed):
                _log.error("ws control dispatcher failed peer=%s", self.peer, exc_info=failure)


async def handle_ws(ws: Any, *, auth_identity: dict | None = None, subprotocol: str | None = None,
                    operator: bool = False) -> None:
    """Run one WebSocket session. Wire-compatible with ``tui_gateway.entry``. *auth_identity* is the server-minted
    ``{user_id, provider}`` recorded at WS-upgrade auth, stored as ``WSTransport.auth_identity`` (the only identity
    authority for session ownership and relay authorship); callers that omit it (harnesses, embedded TUI child) get None.
    Dispatch lanes and their teardown live in ``_WSDispatchLanes``; this owns the handshake, the reads and the close."""
    peer, transport = _ws_peer_label(ws), None
    lanes = _WSDispatchLanes(peer)
    messages = parse_errors = 0
    try:
        await (ws.accept(subprotocol=subprotocol) if subprotocol else ws.accept())
        lanes.disconnect_reason = "connected"
        # Mark the client attached before the (possibly slow) ready/skin setup so scale-to-zero sees it.
        _note_dashboard_client_activity(force=True)
        _disable_nagle(ws)
        _log.info("ws accepted peer=%s", peer)
        transport = WSTransport(ws, asyncio.get_running_loop(), peer=peer, auth_identity=auth_identity)
        authority_connection = _authority_connection(ws, transport, auth_identity, operator)
        lanes.transport, lanes.authority_connection = transport, authority_connection
        transport.has_session_authority = authority_connection is not None
        transport.authority_connection = authority_connection
        transport.host_scoped = bool(getattr(authority_connection, "host_scoped", False))
        # resolve_skin() is sync I/O + CPU; pooled so the read loop can drain the frontend's initial RPC burst.
        # Published onto server by change_watcher's bind_module at import, which ty cannot see.
        skin_payload, transport.skin_etag, skin_sig = await asyncio.to_thread(
            server.resolve_skin_snapshot)  # ty: ignore[missing-attribute]
        # change_events: this backend broadcasts pet/cron/sessions.changed, so clients can demote legacy
        # polls to backstops. replay_epoch lets reconnecting clients detect a backend restart and reset
        # their per-session seq watermarks (event_replay). resumed_handshake: this socket's authority
        # answers client.hello, the capabilities call and every session's replay in ONE round trip.
        ready_payload: dict = {
            "skin": skin_payload, "skin_etag": transport.skin_etag, "change_events": True, "heartbeat": True,
            "replay_epoch": replay_epoch(), "hud_origin": True, "resumed_handshake": transport.has_session_authority,
            **({"session_authority": True, "reply_surface": True, "replay_paging": True,
                "automatic_turns": True}
               if authority_connection is not None else {}),
            **({"observe_computer": True} if getattr(authority_connection, "native_owner", False) is True else {}),
        }
        if transport.host_scoped:
            # ``skin`` is the socket's own scope home: the launch home, or a Webapp ticket's profile.
            ready_payload["skin_profile"] = server._profile_name_for_watched_home(  # ty: ignore[missing-attribute]
                server._watcher_home(), server._launch_home())  # ty: ignore[missing-attribute]
            # Always sent, even empty: it is the complete set, so a reconnecting client forgets the skin
            # of a sibling that went back to the stock one while it was away. ``skin_sig`` seeds this
            # scope home's watcher baseline from the same snapshot as ``skin``: a switch after it is
            # sent on the next tick, and one it already carries is never repeated.
            ready_payload["profile_skins"] = await asyncio.to_thread(
                server.resolve_served_profile_skins, skin_sig)  # ty: ignore[missing-attribute]
        ready_ok = await transport.write_async({
            "jsonrpc": "2.0", "method": "event",
            "params": {"type": "gateway.ready", "payload": ready_payload},
        })
        if ready_ok:
            # Live-apply skins Hermes activates mid-conversation, and track this peer for session-less
            # global broadcasts write_json can't route.
            server._ensure_skin_watcher()
            server._ensure_lease_watcher()  # cross-process lease moves → display.lease
            if authority_connection is not None:
                # A served profile's TUI repaints from ITS home's skin, never the launch home's.
                transport.skin_home = server._skin_home_for(authority_connection.actor.profile_id)
            server.register_live_transport(transport)
        # Cross-backend liveness: a heartbeat row lets the startup orphan sweep tell "live but idle
        # backend" from "truly orphaned". Idempotent and once-per-process, like the orphan sweep (the
        # desktop app and web dashboard reach the agent via this sidecar, not entry.main()).
        _start_backend_liveness()
        if not ready_ok:
            lanes.disconnect_reason = "ready_send_failed"
            lanes.send_failures += 1
            _log.error("ws ready frame send failed peer=%s", peer)
            return

        lanes.start()
        while True:
            try:
                raw = await lanes.unless_failed(ws.receive_text())
                received_at = time.monotonic()
                _note_dashboard_client_activity()
            except _SendFailed:
                raise
            except _WebSocketDisconnect as exc:
                lanes.disconnect_reason = f"client_disconnect(code={getattr(exc, 'code', None)},reason={getattr(exc, 'reason', None)})"
                break
            except Exception:
                lanes.disconnect_reason = "receive_failed"
                _log.exception("ws receive failed peer=%s", peer)
                break
            line = raw.strip()
            if not line:
                continue
            messages += 1
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                parse_errors += 1
                _log.warning("ws parse error peer=%s index=%d error=%s payload=%r", peer, messages, exc, line[:_WS_LOG_PAYLOAD_PREVIEW])
                await lanes.reply(lanes.error(-32700, "parse error", None), "send_failed_after_parse_error",
                                  "ws parse-error reply send failed peer=%s", peer)
                continue
            if isinstance(req, dict) and req.get("method") == "gateway.ping":
                req_id = req.get("id")
                await lanes.reply({"jsonrpc": "2.0", "result": {"ok": True}, "id": req_id}, "send_failed_after_heartbeat",
                                  "ws heartbeat reply send failed peer=%s id=%s", peer, req_id)
                continue
            await lanes.queue_request(req, received_at=received_at)
    except (_SendFailed, _LaneStalled):
        pass
    finally:
        try:
            await lanes.shutdown()
            if lanes.authority_connection is not None:
                # After the dispatcher drained: an in-flight authority call must not see its connection closed.
                await lanes.authority_connection.close()
            reaped_sessions = detached_sessions = 0
            if transport is not None:
                server.unregister_live_transport(transport)
                transport.close()
                try:
                    await asyncio.to_thread(server._release_wake_for_transport, transport)
                except Exception:
                    _log.exception("ws wake-word teardown failed peer=%s", peer)
                # The single WS-disconnect teardown path: reap sessions this transport owned (close_on_disconnect
                # sidecars) or detach the rest to the drop sentinel so later emits don't hit a closed socket; detached
                # ones go to the grace-windowed orphan reaper (a quick resume cancels it). Offloaded: worker.close()
                # blocks (terminate + waits) plus a sync DB write, which inline would freeze the loop for every peer.
                try:
                    reaped_sessions, detached_sessions = await asyncio.to_thread(
                        server._close_sessions_for_transport, transport, end_reason="ws_disconnect"
                    )
                except Exception:
                    _log.exception("ws transport teardown failed peer=%s", peer)
            if transport is None or not transport._close_scheduled:
                try:
                    await ws.close()
                except Exception as exc:
                    _log.debug("ws close failed peer=%s error=%s", peer, exc)
            _log.info(
                "ws closed peer=%s reason=%s messages=%d parse_errors=%d "
                "dispatch_crashes=%d send_failures=%d reaped_sessions=%d detached_sessions=%d",
                peer, lanes.disconnect_reason, messages, parse_errors, lanes.dispatch_crashes, lanes.send_failures,
                reaped_sessions, detached_sessions,
            )
        except asyncio.CancelledError:
            # The viewer may have left before server shutdown reached this connection.
            await lanes._settle_desktop_compressions()
            raise
