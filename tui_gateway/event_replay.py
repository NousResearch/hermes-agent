"""Per-session event sequencing + bounded replay for WS reconnects.

Every event frame through :func:`server.write_json` (hence ``_emit``) gets a per-session monotonic
``seq`` and lands in a small ring per session; a reconnecting client calls ``session.events.since``
with its last seen seq and gets everything newer. Invariants: stdio TUI unaffected (``seq`` only on
event frames; Ink ignores unknown keys); one lock guards counters + buffers, and write_json already
serializes per-transport writes so stamping cannot reorder frames; memory bound =
_REPLAY_BUFFER_MAX events AND _REPLAY_BUFFER_BYTES_MAX frozen UTF-8 payload bytes per session,
_REPLAY_PROCESS_BYTES_MAX frozen UTF-8 payload bytes across at most _REPLAY_SESSIONS_MAX sessions,
oldest evicted FIFO (their seq/truncation counters are retained so a revisited session stays
monotonic within the epoch, #100122). Evicted or never-retained (oversized) frames leave a truncation watermark so a
reconnecting client refetches instead of trusting a replay with holes. A torn-down session's ring is freed at
teardown (``forget_session``) and never rebuilt by late frames.

With ``dashboard.replay_coalesce_deltas`` on (:func:`configure`, set once when the listener is built),
streamed deltas fold into one entry per open text block / tool tail (:mod:`tui_gateway.event_replay_deltas`):
each still gets its own seq on the wire, but the ring holds records plus one run per block, so a long
streamed turn no longer pushes its own ``message.start`` and tool frames out of the window.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict, deque

from tui_gateway.event_replay_deltas import DeltaRun, catch_up, delta_key
from tui_gateway.transport import LINE_SEPARATOR_ESCAPES

# Seq counters live in-process, so a restart resets them to 1 while clients hold high
# watermarks — events_since(sid, 97) would return [] with truncated=False forever. The
# epoch lets clients detect the restart and reset their watermarks.
_REPLAY_EPOCH = uuid.uuid4().hex

# Per-frame, a long turn's ~hundreds of token events fill 512 within minutes; with coalesced deltas the
# entries are records plus one per streamed block. Desktop users rarely exceed a dozen live chats.
_REPLAY_BUFFER_MAX = 512
_REPLAY_SESSIONS_MAX = 64
# A ring may legitimately hold many bounded 64 KiB tool results (512 of them ≈ 32 MiB per
# session, ×64 sessions before any cap); bound the frozen serialized payload so replay memory
# cannot scale with mutable Python object graphs after admission.
_REPLAY_BUFFER_BYTES_MAX = 4 * 1024 * 1024
_REPLAY_PROCESS_BYTES_MAX = 64 * 1024 * 1024

# Per-token frames: high-frequency and display-only, so no durable state changes with one. The WS
# transport coalesces them; a resume snapshot stays valid across them (``SessionEvents.durable_watermark``).
STREAMING_EVENT_TYPES = frozenset({"message.delta", "reasoning.delta", "thinking.delta"})

_replay_lock = threading.Lock()
# dashboard.replay_coalesce_deltas: one process-wide ring, so one listener-level setting (like ws_ping_*).
_coalesce_deltas = False
# sid -> deque of (seq, entry, retained bytes, event type). A record's entry is its frozen params JSON bytes
# without the server-owned seq: bytes detach the ring from the live event object, so later caller
# mutation cannot grow or rewrite an already-accounted cache entry. A delta run's entry is its
# DeltaRun (detached text chunks) and its seq is the run's newest chunk.
_replay_buffers: OrderedDict[str, deque] = OrderedDict()
_replay_buffer_bytes: dict[str, int] = {}
_replay_evicted_through: dict[str, int] = {}
_replay_total_bytes = 0
_replay_next_seq: dict[str, int] = {}
# Torn-down sids (forget_session). A frame stamped later (a turn thread that outlived the teardown join, a
# compute-host bridge echo) still gets a seq and a watermark but is never retained, so it cannot rebuild a
# ring that nothing would free until FIFO eviction. One str per closed session, like _replay_next_seq.
_replay_forgotten: set[str] = set()


def replay_epoch() -> str:
    """Opaque token identifying this server process's seq numbering."""
    return _REPLAY_EPOCH


def configure(*, coalesce_deltas: bool) -> None:
    """Apply the listener's ``dashboard.replay_coalesce_deltas``; frames already recorded keep their shape."""
    global _coalesce_deltas
    _coalesce_deltas = bool(coalesce_deltas)


def _thaw_params(payload: bytes, seq: int) -> dict:
    """Rebuild a client event object and restore the server-owned sequence number."""
    event = json.loads(payload.decode("utf-8", errors="surrogatepass"))
    event["seq"] = seq
    return event


def _stamp_event(obj: dict, *, replay_key: str | None = None) -> str | None:
    """Stamp in place and return the wire line for a standard event notification.

    An authority indexes by a private key, never by the public session id on the wire.
    """
    if obj.get("method") != "event":
        return
    params = obj.get("params")
    if not isinstance(params, dict):
        return
    sid = replay_key or params.get("session_id") or ""
    if not sid:
        # Session-less global events (skin.changed etc.) are re-fetchable via their own RPCs.
        return
    # Freeze OUTSIDE the lock (same rule as transport.write) so one large payload cannot stall
    # other threads' frames. The server-owned seq is restored when replaying, so the snapshot can
    # be serialized before sequence assignment without retaining the mutable params dict.
    params.pop("seq", None)
    frozen = json.dumps(params, ensure_ascii=False, separators=(",", ":"))
    _record_event(sid, params, frozen.encode("utf-8", errors="surrogatepass"))
    if len(obj) == 3 and obj.get("jsonrpc") == "2.0":
        # Only the fixed envelope and the server-assigned integer are outside the encoder.
        frozen = frozen.translate(LINE_SEPARATOR_ESCAPES)
        return '{"jsonrpc":"2.0","method":"event","params":' + frozen[:-1] + ',"seq":' + str(params["seq"]) + '}}'
    return None


_OPEN_TEXT_DELTA_TYPES = frozenset({"message.delta", "reasoning.delta"})
_OPEN_TEXT_CLOSING_TYPES = frozenset({"message.complete"})
_TERMINAL_OUTPUT_TYPE = "agent.terminal.output"


def _record_event(sid: str, params: dict, payload: bytes) -> None:
    size = len(payload)
    etype = str(params.get("type") or "")
    # Built outside the lock, like the frozen payload: one large chunk cannot stall other threads' frames.
    key = delta_key(params) if _coalesce_deltas else None
    fresh_run = DeltaRun.start(key, etype) if key is not None else None
    with _replay_lock:
        global _replay_total_bytes
        _drain_released_locked()
        seq = _replay_next_seq.get(sid, 0) + 1
        _replay_next_seq[sid] = seq
        params["seq"] = seq
        if sid in _replay_forgotten:
            _replay_evicted_through[sid] = seq
            return
        buf = _replay_buffers.get(sid)
        if buf is None:
            buf = _replay_buffers[sid] = deque()
            _replay_buffer_bytes[sid] = 0
            while len(_replay_buffers) > _REPLAY_SESSIONS_MAX:
                _drop_ring_locked(next(iter(_replay_buffers)))
        if size > _REPLAY_BUFFER_BYTES_MAX or size > _REPLAY_PROCESS_BYTES_MAX:
            _replay_evicted_through[sid] = seq
            return
        size = _admit_locked(buf, seq, params, payload, size, key, fresh_run, etype)
        _replay_buffer_bytes[sid] += size
        _replay_total_bytes += size
        while len(buf) > _REPLAY_BUFFER_MAX or _replay_buffer_bytes[sid] > _REPLAY_BUFFER_BYTES_MAX:
            evicted_seq, _event, evicted_size, _etype = buf.popleft()
            _replay_buffer_bytes[sid] -= evicted_size
            _replay_total_bytes -= evicted_size
            _replay_evicted_through[sid] = max(_replay_evicted_through.get(sid, 0), evicted_seq)
        while _replay_total_bytes > _REPLAY_PROCESS_BYTES_MAX:
            for evict_sid, evict_buf in _replay_buffers.items():
                if evict_buf:
                    evicted_seq, _event, evicted_size, _etype = evict_buf.popleft()
                    _replay_buffer_bytes[evict_sid] -= evicted_size
                    _replay_total_bytes -= evicted_size
                    _replay_evicted_through[evict_sid] = max(
                        _replay_evicted_through.get(evict_sid, 0), evicted_seq
                    )
                    break


def _admit_locked(buf: deque, seq: int, params: dict, payload: bytes, size: int,
                  key: str | None, fresh_run: DeltaRun | None, etype: str) -> int:
    """Append one stamped frame to *buf*; returns the retained bytes it added. A delta that
    continues the newest entry's run folds into it; any other frame (records) closes that run."""
    if fresh_run is None:
        buf.append((seq, payload, size, etype))
        return size
    last = buf[-1] if buf else None
    if last is not None and isinstance(last[1], DeltaRun) and last[1].key == key \
            and last[1].continues(params):
        run = last[1]
        grown = run.add(seq, params)
        buf[-1] = (seq, run, last[2] + grown, etype)
        return grown
    fresh_run.add(seq, params)
    buf.append((seq, fresh_run, fresh_run.size, etype))
    return fresh_run.size


def _drop_ring_locked(sid: str) -> None:
    """Free one session's retained frames (FIFO cap eviction and teardown). Caller holds ``_replay_lock``.

    The ring goes, the session's seq numbering stays (#100122): a revisited session continues from its high
    seq instead of restarting at 1 under clients' still-held watermarks (a reset seq is invisible to
    dispatchIfNewer, so replay AND live frames silently vanish). The truncation watermark is raised to the
    latest stamped seq: a client holding any older watermark has a gap and must refetch history instead of
    trusting the new tail. Both counters are one int per session id seen this process."""
    global _replay_total_bytes
    if _replay_buffers.pop(sid, None) is None:
        return
    _replay_total_bytes -= _replay_buffer_bytes.pop(sid, 0)
    _replay_evicted_through[sid] = max(_replay_evicted_through.get(sid, 0), _replay_next_seq.get(sid, 0))


def forget_session(sid: str) -> None:
    """Release a torn-down session's replay ring. A runtime sid is never reattached after teardown
    (resume mints a new one), so its frames can only be replayed to nobody."""
    if not sid:
        return
    with _replay_lock:
        _replay_forgotten.add(sid)
        _drop_ring_locked(sid)


# Private keys whose owner is gone (release_key from a GC finalizer that could not take the lock),
# purged by the next lock holder. list.append/pop are atomic, so a finalizer never needs the lock.
_released_keys: list[str] = []


def _purge_key_locked(key: str) -> None:
    global _replay_total_bytes
    if _replay_buffers.pop(key, None) is not None:
        _replay_total_bytes -= _replay_buffer_bytes.pop(key, 0)
    _replay_evicted_through.pop(key, None)
    _replay_next_seq.pop(key, None)
    _replay_forgotten.discard(key)


def _drain_released_locked() -> None:
    while _released_keys:
        _purge_key_locked(_released_keys.pop())


def release_key(key: str, *, blocking: bool = True) -> None:
    """Drop everything recorded under a PRIVATE lookup key (ring AND counters) once its session ended.

    Unlike :func:`forget_session` (a public sid that late frames and #100122's monotonic numbering
    still name), a private key is only ever stamped and read through its owner
    (``gateway.session_events.SessionEvents``): that owner re-reads :func:`latest_seq` before every
    publish and starts a new epoch when it finds 0, exactly as after FIFO eviction, so nothing needs
    the old counters. ``blocking=False`` is for GC finalizers, which can run on a thread that already
    holds ``_replay_lock``: the key is queued and the next lock holder purges it."""
    if not key:
        return
    _released_keys.append(key)
    if _replay_lock.acquire(blocking=blocking):
        try:
            _drain_released_locked()
        finally:
            _replay_lock.release()


def events_since(sid: str, last_seen: int) -> list[dict]:
    """Recorded EVENT OBJECTS (each frame's ``params`` dict) with seq > last_seen for *sid*.

    Returning the full JSON-RPC envelope would make every replayed event fail the
    client's ``event.type`` gate and be silently dropped.
    """
    return read_since(sid, last_seen)[0]


def replay_snapshot(sid: str, last_seen: int) -> tuple[list[dict], int, bool]:
    """Return all unseen events, the latest seq and truncation status from the same ring snapshot."""
    events, latest, truncated, _more = _read_since(sid, last_seen, None)
    return events, latest, truncated


def _wire_size(entry: bytes | DeltaRun, size: int, last_seen: int) -> int:
    return entry.unseen_wire_bytes(last_seen) if isinstance(entry, DeltaRun) else size


def read_since(sid: str, last_seen: int, max_bytes: int | None = None) -> tuple[list[dict], bool]:
    """``events_since`` up to about *max_bytes*, and whether newer events were left for the next read.

    The next read starts at the last returned seq. A positive limit always yields at least one event, so
    a reader that pages always advances; ``0`` only asks whether anything is there. Decoded after
    releasing the ring lock so a large replay cannot block concurrent event stamping.
    """
    events, _latest, _truncated, more = _read_since(sid, last_seen, max_bytes)
    return events, more


def _read_since(sid: str, last_seen: int, max_bytes: int | None) -> tuple[list[dict], int, bool, bool]:
    more, taken = False, 0
    with _replay_lock:
        buf = _replay_buffers.get(sid or "")
        # Decoding can race a new stamp or eviction. Report only the watermarks we observed here.
        latest = _replay_next_seq.get(sid or "", 0)
        truncated = last_seen < _replay_evicted_through.get(sid or "", 0)
        snapshots = []
        for seq, entry, size, _etype in buf or ():
            if seq <= last_seen:
                continue
            entry_bytes = _wire_size(entry, size, last_seen)
            if max_bytes is not None and (max_bytes <= 0 or (snapshots and taken + entry_bytes > max_bytes)):
                more = True
                break
            taken += entry_bytes
            # A run is still growing: take its unseen chunks now, join them after releasing the lock.
            snapshots.append((seq, entry.unseen(last_seen) if isinstance(entry, DeltaRun) else entry))
    events = []
    for seq, entry in snapshots:
        if isinstance(entry, bytes):
            events.append(_thaw_params(entry, seq))
        elif (built := catch_up(*entry)) is not None:
            events.append({**built[1], "seq": built[0]})
    return events, latest, truncated, more


def unseen_bytes(sid: str, last_seen: int) -> int:
    """Compact UTF-8 JSON bytes of retained entries (and unseen suffixes of delta runs) newer than *last_seen*."""
    with _replay_lock:
        return sum(_wire_size(entry, size, last_seen) for seq, entry, size, _etype in _replay_buffers.get(sid or "") or ()
                   if seq > last_seen)


def reload_state(sid: str, last_seen: int) -> tuple[int, bool]:
    """Return ``(unseen_wire_bytes, has_unrestorable)`` for entries newer than *last_seen*.

    A transcript reload restores stored messages and finished tool calls, not an open
    ``message.delta``/``reasoning.delta`` block (no subsequent ``message.complete``) or
    ``agent.terminal.output`` (which lives outside the transcript and only keeps 32 KiB in the
    process snapshot). Callers must not replace a replay with ``snapshot_required`` solely on byte
    size when ``has_unrestorable`` is True.
    """
    total = 0
    open_text = False
    has_terminal = False
    with _replay_lock:
        for seq, entry, size, etype in _replay_buffers.get(sid or "") or ():
            if seq <= last_seen:
                continue
            total += _wire_size(entry, size, last_seen)
            if etype in _OPEN_TEXT_DELTA_TYPES:
                open_text = True
            elif etype in _OPEN_TEXT_CLOSING_TYPES:
                open_text = False
            elif etype == _TERMINAL_OUTPUT_TYPE:
                has_terminal = True
    return total, open_text or has_terminal


def is_truncated(sid: str, last_seen: int) -> bool:
    """True when events between *last_seen* and the ring's oldest retained seq were
    evicted — the client must refetch history instead of trusting the replay."""
    with _replay_lock:
        return last_seen < _replay_evicted_through.get(sid or "", 0)


def latest_seq(sid: str) -> int:
    """Current highest stamped seq for *sid* (0 when unknown)."""
    with _replay_lock:
        return _replay_next_seq.get(sid or "", 0)


def reset_replay_state() -> None:
    """Test hook."""
    with _replay_lock:
        global _replay_total_bytes
        _replay_buffers.clear()
        _replay_buffer_bytes.clear()
        _replay_evicted_through.clear()
        _replay_next_seq.clear()
        _replay_forgotten.clear()
        _released_keys.clear()
        _replay_total_bytes = 0


def replay_stats() -> dict:
    """Telemetry: buffer occupancy for the ops/debug surface."""
    with _replay_lock:
        _drain_released_locked()
        return {
            "sessions": len(_replay_buffers),
            "events": sum(len(buffer) for buffer in _replay_buffers.values()),
            "bytes": _replay_total_bytes,
            "max_per_session": _REPLAY_BUFFER_MAX,
            "max_bytes_per_session": _REPLAY_BUFFER_BYTES_MAX,
            "max_bytes_process": _REPLAY_PROCESS_BYTES_MAX,
        }
