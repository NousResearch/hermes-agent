"""Delta frames in the replay ring: one entry per open text block or tool tail, not one per token.

A streamed turn is mostly ``message.delta`` / ``reasoning.delta`` chunks, so a ring that kept each
one as its own entry covered only minutes of a long turn: a reconnecting client got ``truncated``
and had to refetch the transcript while its reply was still streaming. Deltas still get a seq each
(the live wire is unchanged), but a delta that continues the ring's newest entry folds into it.
Records (``message.start``, ``tool.*``, ``message.interim``, ``message.complete``…) are kept one per
entry, and any record closes the open run, so frame order is preserved.

On replay a run yields ONE catch-up delta holding every chunk newer than the client's watermark,
stamped with the seq of its last chunk and the ``offset`` of its first: exactly the text the client
would have received chunk by chunk, so append-only clients (Ink) and the desktop's upsert by
``turn_id``/``segment``/``offset`` both see the same reply. Every text run is closed by a record
carrying the full text (``message.interim`` / ``message.complete``), so a client that never saw a
delta still ends with the complete reply. An agent terminal's stream splits into runs of at most
:data:`TOOL_TAIL_BYTES` without discarding older chunks; earlier runs stay in the ring until normal
eviction raises the truncation watermark.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field

#: Event type -> payload field holding the appended text. ``thinking.delta`` is absent on purpose:
#: its frames REPLACE a status line (spinner verbs, provider waits), so concatenating them is wrong.
TEXT_FIELDS: dict[str, str] = {
    "message.delta": "text",
    "reasoning.delta": "text",
    "agent.terminal.output": "chunk",
}
#: Tool output runs split into a new entry once adding a chunk would exceed this byte size.
TOOL_TAIL_BYTES = 4096
_SPLIT_BY_BYTES = frozenset({"agent.terminal.output"})
# Per-chunk fields that describe the chunk, not the block: they never decide run identity.
_CHUNK_FIELDS = ("rendered", "offset")
# Retained cost of one chunk beyond its text (tuple, seq int, str headers): counted against the ring's
# byte caps so a stream of empty or one-character chunks cannot grow a run past them for free.
CHUNK_OVERHEAD_BYTES = 128


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))


def _json_str_utf8_len(text: str) -> int:
    """Compact UTF-8 byte length of *text*'s JSON-encoded body (excluding surrounding quotes)."""
    return _utf8_len(json.dumps(text, ensure_ascii=False)) - 2


def delta_key(params: dict) -> str | None:
    """The block identity of a delta frame (consecutive frames with one key form a run), else None."""
    field_name = TEXT_FIELDS.get(str(params.get("type") or ""))
    payload = params.get("payload")
    if field_name is None or not isinstance(payload, dict) or not isinstance(payload.get(field_name), str):
        return None
    block = {k: v for k, v in payload.items() if k != field_name and k not in _CHUNK_FIELDS}
    envelope = {k: v for k, v in params.items() if k not in ("payload", "seq")}
    return json.dumps([envelope, block], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def _chunk_offset(payload: dict) -> int | None:
    offset = payload.get("offset")
    return offset if isinstance(offset, int) else None


@dataclass
class DeltaRun:
    """One open block's chunks, in seq order: ``(seq, text, rendered, offset)``.

    ``key`` already is the block's frozen envelope (:func:`delta_key`), so a run keeps no second copy
    and starting one costs a token nothing; :func:`catch_up` thaws it when a client reconnects."""

    key: str
    chunks: list[tuple[int, str, str | None, int | None]] = field(default_factory=list)
    size: int = 0
    #: Raw UTF-8 text bytes accumulated in this run (caps per-run splitting for ``_SPLIT_BY_BYTES``).
    tail_bytes: int = 0
    #: Fixed compact-JSON envelope bytes for a non-empty catch-up frame (key + wrapper + optional keys).
    base_wire: int = 0
    #: Prefix sums of compact-JSON escaped UTF-8 text/rendered bytes per chunk (``len == len(chunks) + 1``).
    wire_prefix: list[int] = field(default_factory=lambda: [0])
    has_rendered: bool = False
    has_offset: bool = False
    #: Where the next chunk of this text must start (UTF-16 units, as the wire counts); None = unnumbered.
    next_offset: int | None = None

    @classmethod
    def start(cls, key: str, event_type: str = "") -> DeltaRun:
        key_bytes = _utf8_len(key)
        field_len = len(TEXT_FIELDS.get(event_type, "text"))
        # Account for compact envelope keys added by catch_up (``payload``, ``field_name``, ``seq``).
        return cls(key=key, size=key_bytes, base_wire=key_bytes + field_len + 32)

    def unseen_wire_bytes(self, last_seen: int) -> int:
        """Compact UTF-8 JSON bytes of the coalesced frame for chunks with ``seq > last_seen``."""
        if not self.chunks:
            return 0
        idx = bisect.bisect_right(self.chunks, last_seen, key=lambda chunk: chunk[0])
        if idx >= len(self.chunks):
            return 0
        return self.base_wire + (self.wire_prefix[-1] - self.wire_prefix[idx])

    @property
    def wire_bytes(self) -> int:
        """Compact UTF-8 JSON bytes of the whole coalesced replay frame."""
        return self.unseen_wire_bytes(0)

    def continues(self, params: dict) -> bool:
        """Whether this chunk continues this run. A repeated offset stays its own frame so clients can
        dedupe it; a terminal run splits once adding this chunk would exceed ``TOOL_TAIL_BYTES``."""
        if _chunk_offset(params["payload"]) != self.next_offset:
            return False
        if params["type"] in _SPLIT_BY_BYTES:
            text = params["payload"][TEXT_FIELDS[params["type"]]]
            return self.tail_bytes + _utf8_len(text) <= TOOL_TAIL_BYTES
        return True

    def add(self, seq: int, params: dict) -> int:
        """Append one chunk; returns the change in retained memory bytes."""
        payload = params["payload"]
        text = payload[TEXT_FIELDS[params["type"]]]
        rendered = payload.get("rendered") if isinstance(payload.get("rendered"), str) else None
        offset = _chunk_offset(payload)
        self.next_offset = None if offset is None else offset + _utf16_len(text)
        text_bytes = _utf8_len(text)
        grown = CHUNK_OVERHEAD_BYTES + text_bytes + (_utf8_len(rendered) if rendered else 0)
        self.chunks.append((seq, text, rendered, offset))
        self.size += grown
        self.tail_bytes += text_bytes
        if rendered is not None and not self.has_rendered:
            self.base_wire += 14  # ,"rendered":""
            self.has_rendered = True
        if offset is not None and not self.has_offset:
            self.base_wire += 16  # ,"offset":<digits>
            self.has_offset = True
        wire_delta = _json_str_utf8_len(text) + (_json_str_utf8_len(rendered) if rendered is not None else 0)
        self.wire_prefix.append(self.wire_prefix[-1] + wire_delta)
        return grown

    def unseen(self, last_seen: int) -> tuple[str, list]:
        """The block's key and its chunks newer than *last_seen* (a slice of immutable tuples). Cheap
        enough for the ring lock; :func:`catch_up` does the rest outside it."""
        return self.key, self.chunks[bisect.bisect_right(self.chunks, last_seen, key=lambda chunk: chunk[0]):]


def catch_up(key: str, fresh: list) -> tuple[int, dict] | None:
    """``(seq, params)`` of the one delta that carries every chunk in *fresh* (:meth:`DeltaRun.unseen`)."""
    if not fresh:
        return None
    params, payload = json.loads(key)
    field_name = TEXT_FIELDS[params["type"]]
    payload[field_name] = "".join(text for _seq, text, _rendered, _offset in fresh)
    rendered = [r for _seq, _text, r, _offset in fresh if r is not None]
    if len(rendered) == len(fresh):
        payload["rendered"] = "".join(rendered)
    if fresh[0][3] is not None:
        payload["offset"] = fresh[0][3]
    return fresh[-1][0], {**params, "payload": payload}
