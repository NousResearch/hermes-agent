"""Rolling chunked output buffer descriptor for ProcessSession."""

from __future__ import annotations

from collections import deque
from typing import Any


class RollingOutputBuffer:
    """Lazy-joined rolling tail backed by a chunk deque on ProcessSession.

    Avoids O(max_output_chars) string re-copying on every chunk once the
    rolling buffer is full, while preserving string read/write/dataclass
    semantics for session.output_buffer.
    """

    def __get__(self, obj: Any, owner: Any = None) -> str:
        if obj is None:
            return ""
        chunks: deque[str] | None = obj.__dict__.get("_output_chunks")
        if not chunks:
            return ""
        if len(chunks) > 1:
            joined = "".join(chunks)
            chunks.clear()
            chunks.append(joined)
        return chunks[0]

    def __set__(self, obj: Any, value: str) -> None:
        chunks: deque[str] | None = obj.__dict__.get("_output_chunks")
        if chunks is None:
            chunks = deque()
            obj.__dict__["_output_chunks"] = chunks
        else:
            chunks.clear()
        if value:
            chunks.append(value)
            obj.__dict__["_output_len"] = len(value)
        else:
            obj.__dict__["_output_len"] = 0


def append_rolling_chunk(
    session: Any,
    text: str,
    dropped_limit: int,
) -> None:
    """Append *text* into *session*'s chunk deque and trim overflow into output_dropped."""
    if not text:
        return
    d = session.__dict__
    chunks: deque[str] | None = d.get("_output_chunks")
    if chunks is None:
        chunks = deque()
        d["_output_chunks"] = chunks
        d["_output_len"] = 0
    chunks.append(text)
    new_len = d["_output_len"] + len(text)
    session.total_output_chars += len(text)
    overflow = new_len - session.max_output_chars
    if overflow > 0:
        dropped_parts: list[str] = []
        remaining = overflow
        while remaining > 0 and chunks:
            head = chunks[0]
            if len(head) <= remaining:
                chunks.popleft()
                remaining -= len(head)
                dropped_parts.append(head)
            else:
                dropped_parts.append(head[:remaining])
                chunks[0] = head[remaining:]
                remaining = 0
        new_len -= overflow
        dropped_tail = "".join(dropped_parts)
        if len(dropped_tail) >= dropped_limit:
            session.output_dropped = dropped_tail[-dropped_limit:]
        else:
            session.output_dropped = (session.output_dropped + dropped_tail)[-dropped_limit:]
    d["_output_len"] = new_len
