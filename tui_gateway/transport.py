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
import functools
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Optional, Protocol, runtime_checkable

# Errno values that mean "the peer is gone" rather than "the host has a real I/O problem". Anything
# outside this set re-raises so it surfaces in the crash log instead of looking like a clean disconnect.
_PEER_GONE_ERRNOS = frozenset({
    errno.EPIPE, errno.ECONNRESET, errno.EBADF, errno.ESHUTDOWN,
    getattr(errno, "WSAECONNRESET", -1), getattr(errno, "WSAESHUTDOWN", -1),  # win32 (no-op on POSIX)
} - {-1})

logger = logging.getLogger(__name__)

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
        return json.dumps(obj, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        rid = obj.get("id") if isinstance(obj, dict) else None
        log.error("frame serialization failed peer=%s id=%s error_type=%s error=%s",
                  peer, rid, type(exc).__name__, exc)
        fallback = {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32603, "message": f"response serialization error: {exc}"}}
        return json.dumps(fallback, ensure_ascii=False)


#: A result holding a list this long is packed by ``pack_frame`` in a worker, not on the loop.
LONG_LIST = 64
#: Rows encoded per slice: the encoder holds the GIL, so the loop runs between slices.
_PACK_ROWS = 256


def carries_long_list(obj: Any) -> bool:
    result = obj.get("result") if isinstance(obj, dict) else None
    return isinstance(result, dict) and any(isinstance(v, list) and len(v) >= LONG_LIST for v in result.values())


def _same_float(value: float) -> float:
    if value and -1e-4 < value < 1e-4:
        raise ValueError("json.dumps writes this exponent differently")
    return value


def _same_key(key: str) -> str:
    if key is None:
        raise ValueError("json.dumps writes a None key as null")
    return key


@functools.cache
def _json_encoder() -> Any:
    """An encoder for exactly the values it writes as compact ``json.dumps(ensure_ascii=False)`` does.

    Anything else (a datetime, a tuple, a lone surrogate, a non-string key) raises, so ``_json_bytes``
    hands it to ``json.dumps``: ``pydantic_core.to_json`` alone would turn a datetime into a string where
    clients are owed the -32603 error frame (#92506)."""
    from pydantic_core import SchemaSerializer, core_schema as cs
    value = cs.definition_reference_schema("json")
    key = cs.str_schema(serialization=cs.plain_serializer_function_ser_schema(
        _same_key, return_schema=cs.str_schema(), when_used="json"))
    number = cs.float_schema(serialization=cs.plain_serializer_function_ser_schema(
        _same_float, return_schema=cs.float_schema(), when_used="json"))
    return SchemaSerializer(cs.definitions_schema(value, [cs.union_schema([
        cs.str_schema(), cs.none_schema(), cs.bool_schema(), cs.int_schema(), number,  # bool before int
        cs.dict_schema(key, value), cs.list_schema(value)], ref="json")]), cs.CoreConfig(ser_json_inf_nan="constants"))


def _json_bytes(value: Any) -> bytes:
    try:
        return _json_encoder().to_json(value, warnings="error")
    except ValueError:  # PydanticSerializationError included
        from agent.message_sanitization import _sanitize_surrogates
        return _sanitize_surrogates(json.dumps(value, ensure_ascii=False, separators=(",", ":"))).encode()


def _pack_into(value: Any, out: list[bytes], depth: int = 2) -> None:
    if depth and isinstance(value, dict) and value and all(isinstance(key, str) for key in value):
        opener = b"{"
        for key, item in value.items():
            out += (opener, _json_bytes(key), b":")
            _pack_into(item, out, depth - 1)
            opener = b","
        out.append(b"}")
    elif isinstance(value, list) and len(value) >= LONG_LIST:
        opener = b"["
        for start in range(0, len(value), _PACK_ROWS):
            out += (opener, _json_bytes(value[start:start + _PACK_ROWS])[1:-1])
            opener = b","
            time.sleep(0)  # let the event loop take the GIL
        out.append(b"]")
    else:
        out.append(_json_bytes(value))


def pack_frame(obj: dict, peer: str, log: logging.Logger) -> bytes:
    """``serialize_frame`` for a long reply: the same JSON as compact, surrogate-free UTF-8."""
    parts: list[bytes] = []
    try:
        _pack_into(obj, parts)
    except (TypeError, ValueError):
        from agent.message_sanitization import _sanitize_surrogates
        return _sanitize_surrogates(serialize_frame(obj, peer, log)).encode()
    return b"".join(parts)


def accepts_encoded(write):
    """Opt in on the method, not the class: subclasses can replace the object sink."""
    write.accepts_encoded = True
    return write


def write_stamped(transport: Transport, obj: dict, line: str | None) -> bool:
    write = transport.write
    if line is not None and getattr(write, "accepts_encoded", False) is True:
        return write(obj, encoded=line)
    return write(obj)


class StdioTransport:
    """Writes JSON frames to a stream (usually ``sys.stdout``) resolved via a callable, so runtime
    monkey-patches of the stream keep working."""

    __slots__ = ("_lock", "_stream_getter")

    def __init__(self, stream_getter: Callable[[], Any], lock: threading.Lock) -> None:
        self._stream_getter = stream_getter
        self._lock = lock

    @accepts_encoded
    def write(self, obj: dict, *, encoded: str | None = None) -> bool:
        """Return ``True`` on success, ``False`` ONLY when the peer is gone (see :func:`_raise_unless_peer_gone`)."""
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


@dataclass
class FanoutBatch:
    """WS sends lines directly. Object consumers decode only the frames they read."""
    lines: list[str]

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
    _MAX_PENDING_BYTES = 4 * 1024 * 1024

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
                batch = FanoutBatch(list(peer.pending))
                peer.pending.clear()
                peer.pending_bytes = 0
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
