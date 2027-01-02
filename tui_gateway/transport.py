"""Transport abstraction for the tui_gateway JSON-RPC server.

A :class:`Transport` forwards a JSON-serialisable dict to its peer, so one dispatcher runs over stdio
(``tui_gateway.entry``) or WebSocket (``tui_gateway.ws``). The request's transport lives in a
``ContextVar`` so pool-dispatched handlers write to the right peer; with nothing bound
``server.write_json`` falls back to the module-level :class:`StdioTransport`, which resolves
``_real_stdout`` lazily so tests that monkey-patch it keep working.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import contextlib
import contextvars
import errno
import json
import logging
import os
import threading
from typing import Any, Callable, Optional, Protocol, runtime_checkable

# Errno values that mean "the peer is gone" rather than "the host has a real I/O problem". Anything
# outside this set re-raises so it surfaces in the crash log instead of looking like a clean disconnect.
_PEER_GONE_ERRNOS = frozenset({
    errno.EPIPE, errno.ECONNRESET, errno.EBADF, errno.ESHUTDOWN,
    getattr(errno, "WSAECONNRESET", -1), getattr(errno, "WSAESHUTDOWN", -1),  # win32 (no-op on POSIX)
} - {-1})

logger = logging.getLogger(__name__)

LINE_SEPARATOR_ESCAPES = str.maketrans({"\u2028": "\\u2028", "\u2029": "\\u2029"})

# When true, StdioTransport skips ``stream.flush`` after writing: on a half-closed pipe (TUI Node parent quit
# while the gateway still emits) flush can block long enough to starve the worker pool. Python text stdout is
# fully buffered on a pipe, so this ONLY makes sense with ``-u``/``PYTHONUNBUFFERED=1``; otherwise the TUI hangs.
_DISABLE_FLUSH = (os.environ.get("HERMES_TUI_GATEWAY_NO_FLUSH", "") or "").strip().lower() in {"1", "true", "yes", "on"}

@runtime_checkable
class Transport(Protocol):
    """Minimal interface every transport implements."""

    def write(self, obj: dict) -> bool:
        """Emit one JSON frame. Return ``False`` when the peer is gone."""

    def close(self) -> None:
        """Release any resources owned by this transport."""


_current_transport: contextvars.ContextVar[Optional[Transport]] = contextvars.ContextVar(
    "hermes_gateway_transport", default=None
)


def current_transport() -> Optional[Transport]:
    return _current_transport.get()


def bind_transport(transport: Optional[Transport]):
    """Bind *transport* for the current context; returns a token for :func:`reset_transport`."""
    return _current_transport.set(transport)


def reset_transport(token) -> None:
    _current_transport.reset(token)


def _raise_unless_peer_gone(exc: Exception, what: str) -> None:
    """Return when *exc* from a stream write/flush means the peer is gone; re-raise anything else.
    ``False`` from :meth:`StdioTransport.write` is the dispatcher's "broken stdout pipe" signal (``entry.py``
    exits cleanly on it), so programming errors and real host I/O bugs (UnicodeEncodeError from a misconfigured
    locale, ENOSPC, EACCES, ...) MUST re-raise so the crash log records them instead of masquerading as a clean
    disconnect. Peer-gone: BrokenPipeError, ValueError("...closed file..."), OSError errno in _PEER_GONE_ERRNOS."""
    if isinstance(exc, BrokenPipeError):
        return
    if isinstance(exc, ValueError):
        if isinstance(exc, UnicodeEncodeError) or "closed file" not in str(exc):
            raise exc
        return
    if not isinstance(exc, OSError) or exc.errno not in _PEER_GONE_ERRNOS:
        raise exc
    logger.debug("StdioTransport %s peer gone: %s", what, exc)


def serialize_frame(obj: dict, peer: str, log: logging.Logger) -> str:
    """``json.dumps`` the frame; an unserializable payload becomes a JSON-RPC error frame carrying
    the original id. Shared by every transport: without it the TypeError escaped from a pool
    worker (the executor swallows it), so the client waited forever with no log line (#92506)."""
    try:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).translate(LINE_SEPARATOR_ESCAPES)
    except (TypeError, ValueError) as exc:
        rid = obj.get("id") if isinstance(obj, dict) else None
        log.error("frame serialization failed peer=%s id=%s error_type=%s error=%s",
                  peer, rid, type(exc).__name__, exc)
        fallback = {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32603, "message": f"response serialization error: {exc}"}}
        return json.dumps(fallback, ensure_ascii=False, separators=(",", ":")).translate(LINE_SEPARATOR_ESCAPES)


def accepts_encoded(write):
    """Opt in on the method, not the class: subclasses can replace the object sink."""
    write.accepts_encoded = True
    return write


def write_stamped(transport: Transport, obj: dict, line: str | None) -> bool:
    write = transport.write
    if line is not None and getattr(write, "accepts_encoded", False) is True:
        return write(obj, encoded=line)
    return write(obj)


def post_frame(transport: Transport, obj: dict) -> bool:
    """Send a frame that goes to every client without waiting for this one's socket, when it can queue."""
    post = getattr(type(transport), "post", None)
    return post(transport, obj) if post is not None else transport.write(obj)


# How far one client may fall behind before it is cut off to reconnect and resync.
MAX_PENDING_BYTES = 4 * 1024 * 1024


class StdioTransport:
    """Writes JSON frames to a stream (usually ``sys.stdout``) resolved via a callable, so runtime
    monkey-patches of the stream keep working. ``has_client`` says whether a client reads the stream.
    In ``hermes serve`` and the dashboard nobody does: stdout is the service log. Events and server requests
    hold the chat or the whole system prompt, so they are dropped there."""

    __slots__ = ("_has_client", "_lock", "_stream_getter")

    def __init__(self, stream_getter: Callable[[], Any], lock: threading.Lock,
                 has_client: Callable[[], bool] = lambda: True) -> None:
        self._stream_getter = stream_getter
        self._lock = lock
        self._has_client = has_client

    @accepts_encoded
    def write(self, obj: dict, *, encoded: str | None = None) -> bool:
        """Return ``True`` on success, ``False`` ONLY when the peer is gone (see :func:`_raise_unless_peer_gone`)
        or was never there (an event or server request without a client)."""
        if "method" in obj and not self._has_client():
            return False
        # Serialization is OUTSIDE the lock so a large payload can't block other threads' frames.
        line = (encoded or serialize_frame(obj, "stdio", logger)) + "\n"
        with self._lock:
            stream = self._stream_getter()
            try:
                stream.write(line)
            except Exception as e:
                _raise_unless_peer_gone(e, "write")
                return False
            # A flush that *raises* peer-gone means the dispatcher should exit cleanly; one that *hangs*
            # on a half-closed pipe holds the lock until it returns — ``_DISABLE_FLUSH`` skips it entirely.
            if not _DISABLE_FLUSH:
                try:
                    stream.flush()
                except Exception as e:
                    _raise_unless_peer_gone(e, "flush")
                    return False
        return True

    def close(self) -> None:
        return None


_COALESCEABLE_DELTA_TYPES = frozenset({"reasoning.delta", "message.delta"})


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def _extract_optional_int(mapping: dict[str, Any], key: str) -> tuple[bool, int | None]:
    if key not in mapping:
        return True, None
    raw = mapping[key]
    return (_is_strict_int(raw), raw if _is_strict_int(raw) else None)


def _extract_optional_str(mapping: dict[str, Any], key: str) -> tuple[bool, str | None]:
    if key not in mapping:
        return True, None
    raw = mapping[key]
    return (isinstance(raw, str), raw if isinstance(raw, str) else None)


@dataclass
class _ParsedDelta:
    frame: dict[str, Any]
    key: str
    text: str
    rendered: str | None
    offset: int | None
    seq: int | None


@dataclass
class _DeltaRun:
    first_line: str
    frame: dict[str, Any]
    key: str
    texts: list[str]
    rendered: list[str] | None
    next_offset: int | None
    last_seq: int | None
    count: int = 1


def _decode_delta_envelope(line: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str] | None:
    if not isinstance(line, str) or ('"reasoning.delta"' not in line and '"message.delta"' not in line):
        return None
    try:
        frame = json.loads(line)
    except (ValueError, TypeError):
        return None
    if (not isinstance(frame, dict) or len(frame) != 3
            or frame.get("jsonrpc") != "2.0" or frame.get("method") != "event"):
        return None
    params = frame.get("params")
    payload = params.get("payload") if isinstance(params, dict) else None
    if not isinstance(payload, dict):
        return None
    etype = params.get("type")
    sid = params.get("session_id")
    text = payload.get("text")
    if (not isinstance(etype, str) or etype not in _COALESCEABLE_DELTA_TYPES
            or not isinstance(sid, str) or not sid or not isinstance(text, str)):
        return None
    return frame, params, payload, text


def _parse_coalesceable_delta(line: str) -> _ParsedDelta | None:
    decoded = _decode_delta_envelope(line)
    if decoded is None:
        return None
    frame, params, payload, text = decoded
    seq_ok, seq = _extract_optional_int(params, "seq")
    rendered_ok, rendered = _extract_optional_str(payload, "rendered")
    offset_ok, offset = _extract_optional_int(payload, "offset")
    if not (seq_ok and rendered_ok and offset_ok):
        return None
    envelope = {k: v for k, v in params.items() if k not in ("payload", "seq")}
    block = {k: v for k, v in payload.items() if k not in ("text", "rendered", "offset")}
    key = json.dumps(
        [envelope, block, seq is not None, rendered is not None, offset is not None],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _ParsedDelta(frame=frame, key=key, text=text, rendered=rendered, offset=offset, seq=seq)


def _can_extend_delta_run(run: _DeltaRun, delta: _ParsedDelta) -> bool:
    if delta.key != run.key or delta.offset != run.next_offset:
        return False
    return run.last_seq is None or (delta.seq is not None and delta.seq > run.last_seq)


def _start_delta_run(line: str, delta: _ParsedDelta) -> _DeltaRun:
    return _DeltaRun(
        first_line=line,
        frame=delta.frame,
        key=delta.key,
        texts=[delta.text],
        rendered=[delta.rendered] if delta.rendered is not None else None,
        next_offset=None if delta.offset is None else delta.offset + _utf16_len(delta.text),
        last_seq=delta.seq,
    )


def _flush_delta_run(run: _DeltaRun) -> str:
    if run.count == 1:
        return run.first_line
    payload = run.frame["params"]["payload"]
    payload["text"] = "".join(run.texts)
    if run.rendered is not None:
        payload["rendered"] = "".join(run.rendered)
    if run.last_seq is not None:
        run.frame["params"]["seq"] = run.last_seq
    return json.dumps(run.frame, ensure_ascii=False, separators=(",", ":")).translate(LINE_SEPARATOR_ESCAPES)


def coalesce_delta_lines(lines: list[str]) -> list[str]:
    """Merge consecutive ``reasoning.delta`` / ``message.delta`` frames sharing identical
    envelope and payload metadata while preserving order relative to all other frames."""
    if len(lines) < 2:
        return lines
    out: list[str] = []
    run: _DeltaRun | None = None
    for line in lines:
        delta = _parse_coalesceable_delta(line)
        if delta is None:
            if run is not None:
                out.append(_flush_delta_run(run))
                run = None
            out.append(line)
            continue
        if run is not None and _can_extend_delta_run(run, delta):
            run.count += 1
            run.texts.append(delta.text)
            if run.rendered is not None and delta.rendered is not None:
                run.rendered.append(delta.rendered)
            if run.next_offset is not None:
                run.next_offset += _utf16_len(delta.text)
            if delta.seq is not None:
                run.last_seq = delta.seq
            continue
        if run is not None:
            out.append(_flush_delta_run(run))
        run = _start_delta_run(line, delta)
    if run is not None:
        out.append(_flush_delta_run(run))
    return out


@dataclass
class FanoutBatch:
    """WS sends lines directly. Object consumers decode only the frames they read."""
    lines: list[str]

    def __post_init__(self) -> None:
        self.lines = coalesce_delta_lines(self.lines)

    def __iter__(self):
        return map(json.loads, self.lines)


@dataclass(eq=False)
class _FanoutPeer:
    transport: Transport
    pending: deque[str] = field(default_factory=deque)
    pending_bytes: int = 0
    writing: bool = False
    attached: bool = True
    generation: int = 0


class FanoutTransport:
    """Ordered, bounded session-event mailboxes; RPC replies remain request-local.

    One slow socket must not stop the emitting turn or any healthy subscriber.
    Each peer has at most one daemon writer and a bounded backlog. On overflow
    it loses its subscription; unless the writer supplies a resume notice for a
    still-healthy socket, that peer's transport is closed so the client
    notices, reconnects and replays history. Closing the socket also drops any
    other sessions multiplexed on it; the same reconnect + replay recovers them.
    Other sockets are unaffected. A write already in the OS cannot be revoked.
    """

    # The byte cap is what bounds a slow viewer; the frame cap only backstops a flood of empty
    # frames. Streamed text is a few hundred bytes per frame, so a 256-frame cap dropped a viewer
    # that fell ~95 KB behind on a loaded host (a `chat -q` turn then ended `session_replay_gap`)
    # while the 4 MB budget was 2% used.
    _MAX_PENDING_FRAMES = 16384
    _MAX_PENDING_BYTES = MAX_PENDING_BYTES

    def __init__(self, *transports: Transport) -> None:
        self._lock = threading.Lock()
        self._peers: list[_FanoutPeer] = []
        for transport in transports:
            self.attach(transport)

    def attach(self, transport: Transport) -> bool:
        if transport is None or transport is self:
            return False
        with self._lock:
            for peer in self._peers:
                if peer.transport is transport:
                    if peer.attached:
                        return False
                    # Reuse the in-flight writer: reconnect cannot spawn more
                    # threads or overtake a write already inside this socket.
                    peer.pending.clear()
                    peer.pending_bytes = 0
                    peer.attached = True
                    peer.generation += 1
                    return True
            self._peers.append(_FanoutPeer(transport))
            return True

    def _remove(self, peer: _FanoutPeer) -> None:
        # Revoke captured batches as well as the queue. Failure cleanup must not
        # remove a later attachment of this same transport.
        peer.attached = False
        peer.generation += 1
        peer.pending.clear()
        peer.pending_bytes = 0
        if not peer.writing and peer in self._peers:
            self._peers.remove(peer)

    def detach(self, transport: Transport) -> bool:
        with self._lock:
            for peer in self._peers:
                if peer.transport is transport:
                    attached = peer.attached
                    self._remove(peer)
                    return attached
        return False

    def contains(self, transport: Transport) -> bool:
        with self._lock:
            return any(peer.attached and peer.transport is transport for peer in self._peers)

    def transports(self) -> list[Transport]:
        with self._lock:
            return [peer.transport for peer in self._peers if peer.attached]

    def has_transports(self, *, excluding: Transport | None = None) -> bool:
        return any(peer is not excluding for peer in self.transports())

    def _is_current(self, peer: _FanoutPeer, generation: int) -> bool:
        # Overflow notices may send while detached, but only for their own generation.
        with self._lock:
            return peer.generation == generation

    def _drain(self, peer: _FanoutPeer) -> None:
        while True:
            with self._lock:
                # A detached peer's mailbox is empty except for the one overflow
                # notice ``write`` leaves behind; deliver it, then let go.
                if not peer.pending:
                    peer.writing = False
                    if not peer.attached:
                        self._remove(peer)
                    return
                generation = peer.generation
                # Everything queued so far goes out as ONE batch: a producer with no per-frame I/O
                # (an in-process turn streaming tokens) otherwise outruns one cross-thread round trip
                # per frame and overflows a healthy socket's mailbox. In flight stays bounded: the
                # next batch is taken only after this one is on the wire.
                pending_lines = list(peer.pending)
                peer.pending.clear()
                peer.pending_bytes = 0
            # Coalesce outside the membership lock so parsing a backlog never blocks attach/write.
            batch = FanoutBatch(pending_lines)
            try:
                # Duck-typed on purpose: importing ``tui_gateway.ws`` here would pull
                # ``tui_gateway.server`` in on this drain thread, racing any concurrent
                # importer with a partially initialized module.
                write_current = getattr(peer.transport, "write_many_if_current_async", None)
                write_many = write_current or getattr(peer.transport, "write_many_async", None)
                loop = getattr(peer.transport, "_loop", None)
                if write_many is not None and loop is not None:
                    # write() acknowledges buffered tokens/timeouts, not socket
                    # progress. Await the real send so WS cannot move an
                    # unbounded backlog underneath this bounded mailbox.
                    from agent.async_utils import safe_schedule_threadsafe
                    if write_current is not None:
                        send = write_current(batch, lambda generation=generation: self._is_current(peer, generation))
                    elif self._is_current(peer, generation):
                        send = write_many(list(batch))
                    else:
                        continue
                    future = safe_schedule_threadsafe(send, loop)
                    ok = future is not None and future.result()
                else:
                    ok = all(not self._is_current(peer, generation) or peer.transport.write(frame)
                             for frame in batch)
            except Exception:
                logger.debug("fanout write failed; pruning peer", exc_info=True)
                ok = False
            if not ok:
                with self._lock:
                    if peer.generation != generation:
                        continue
                    peer.writing = False
                    self._remove(peer)
                return

    def _signal_overflow_detach(self, transport: Transport) -> None:
        # Outside the fanout lock: abort()/close() may re-enter contains/detach, and
        # a WS close must not stall the emit turn or other subscribers. WSTransport
        # aborts (1011 socket close, off-loop safe); other transports just close.
        try:
            abort = getattr(transport, "abort", None)
            (abort or transport.close)()
        except Exception:
            logger.debug("fanout overflow close failed; membership already dropped", exc_info=True)

    @accepts_encoded
    def write(self, obj: dict, *, overflow: Callable[[Transport], Optional[dict]] | None = None,
              encoded: str | None = None) -> bool:
        """Fan *obj* out. A peer whose bounded backlog is full loses its subscription; *overflow*
        (called with its transport, under the membership lock) may return one final frame that
        replaces the dropped backlog, so a socket that is still healthy learns it must resume
        rather than silently continuing with partial history. Without such a notice the peer's
        transport is closed so the client notices, reconnects and replays."""
        # Freeze the queued frame so a caller cannot mutate it after admission. Same serialization
        # guard as the single-peer transports: an unserializable frame reaches every peer as -32603.
        encoded = encoded or serialize_frame(obj, "fanout", logger)
        size = len(encoded.encode("utf-8", errors="surrogatepass"))
        overflowed: list[Transport] = []
        with self._lock:
            for peer in list(self._peers):
                if not peer.attached:
                    continue
                if (len(peer.pending) >= self._MAX_PENDING_FRAMES
                        or peer.pending_bytes + size > self._MAX_PENDING_BYTES):
                    logger.warning("fanout subscriber backlog full; detaching peer")
                    self._remove(peer)
                    notice = overflow(peer.transport) if overflow is not None else None
                    if notice is None:
                        overflowed.append(peer.transport)
                    else:
                        peer.pending.append(serialize_frame(notice, "fanout", logger))
                        if peer not in self._peers:
                            self._peers.append(peer)
                        if not peer.writing:
                            peer.writing = True
                            threading.Thread(target=self._drain, args=(peer,),
                                             name="tui-fanout", daemon=True).start()
                    continue
                peer.pending.append(encoded)
                peer.pending_bytes += size
                if not peer.writing:
                    peer.writing = True
                    threading.Thread(target=self._drain, args=(peer,),
                                     name="tui-fanout", daemon=True).start()
            remaining = any(peer.attached for peer in self._peers)
        for transport in overflowed:
            self._signal_overflow_detach(transport)
        return remaining

    def close(self) -> None:
        """Detach without closing sockets owned by the connection handlers."""
        with self._lock:
            for peer in list(self._peers):
                self._remove(peer)


class TeeTransport:
    """Mirrors writes to one primary plus N best-effort secondaries. The primary's return value (and
    exceptions) determine the result; secondaries swallow failures so a wedged sidecar never stalls the
    main IO path. Used by the PTY child: every emit lands on stdio (Ink) AND a back-WS for the dashboard."""

    __slots__ = ("_primary", "_secondaries")

    def __init__(self, primary: Transport, *secondaries: Transport) -> None:
        self._primary = primary
        self._secondaries = secondaries

    def write(self, obj: dict) -> bool:
        # Primary first so a slow sidecar (WS publisher) never delays Ink/stdio.
        ok = self._primary.write(obj)
        for sec in self._secondaries:
            with contextlib.suppress(Exception):
                sec.write(obj)
        return ok

    def close(self) -> None:
        try:
            self._primary.close()
        finally:
            for sec in self._secondaries:
                with contextlib.suppress(Exception):
                    sec.close()
