"""Markdown-aware message chunking behind ``BasePlatformAdapter.truncate_message``, and the partial-delivery
contract a split send reports when only some of its chunks landed."""

from typing import Any, Callable, Optional

from gateway.platforms.helpers import (
    after_carried_fence_close, before_trailing_fence_open, fence_opener_after, fence_run, is_table_row,
    longest_fence_run, table_header_to_repeat, table_rollback_point, table_row_start)


def _next_table_header(body, chunk, mid_line, carried, remaining, limit, measure):
    """Ignore a cut line's tail without joining the old separator to a new row."""
    if mid_line:
        chunk = body.partition("\n")[2]
        if (carried and is_table_row(remaining.partition("\n")[0])
                and all(is_table_row(line) for line in chunk.splitlines())):
            return carried
    return table_header_to_repeat(chunk, remaining, limit, measure)


def _before_trailing_opener(text: str, split_at: int, carry: Optional[str]) -> int:
    """*split_at*, moved before a fence that opens on the chunk's last line: it goes to the next chunk whole."""
    head = before_trailing_fence_open(text[:split_at], carry)
    return split_at if head is None else len(head)


def _skip_carried_closer(carry: Optional[str], rest: str, mid_line: bool) -> tuple[Optional[str], str]:
    """Drop the closer of a carried fence when *rest* starts with it: the chunk just emitted already closed
    the block. Backticks after a *mid_line* cut are code, not a closer."""
    after = after_carried_fence_close(rest, carry) if carry is not None and not mid_line else None
    return (carry, rest) if after is None else (None, after)


def _open_link_bracket(text: str) -> int:
    """Index of the ``[`` opening a Markdown link still unclosed at *text* end, else -1.

    Escaped brackets are plain text: platform formatters (Telegram MarkdownV2) escape
    literal ``[]()`` in prose, so an unescaped ``[...](…)`` run really is a link.
    """
    if "[" not in text:
        return -1
    i, open_at, in_dest = 0, -1, False
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2  # skip the escaped char (or an escaped backslash)
            continue
        if in_dest:
            if ch == ")":
                in_dest = False
                open_at = -1
        elif ch == "[":
            if open_at < 0:
                open_at = i
        elif ch == "]":
            if open_at >= 0 and text.startswith("(", i + 1):
                in_dest = True
                i += 1
            else:
                open_at = -1  # lone "]" without "(" — not a link start
        i += 1
    return open_at


def chunk_markdown_message(content: str, max_length: int = 4096,
                           len_fn: Optional[Callable[[str], int]] = None) -> list[str]:
    """Split *content* into chunks of at most *max_length* ``len_fn`` units (``utf16_len`` for
    Telegram). A split inside a fence closes it and reopens it (same language tag) in the next
    chunk; splits retreat out of inline code spans and Markdown links; a pipe table moves whole
    to the next chunk when it fits, else splits between rows and repeats its header. Multi-chunk
    output gets ``(1/3)`` indicators."""
    from gateway.platforms.base import _custom_unit_to_cp  # base imports this module lazily
    _len = len_fn or len
    if _len(content) <= max_length:
        return [content]
    INDICATOR_RESERVE = 12   # room for " (XXX/XXX)" once MarkdownV2-escaped to " \(XXX/XXX\)"
    CLOSE_RESERVE = 1 + longest_fence_run(content)  # "\n" + the longest run a chunk may have to close
    chunks: list[str] = []
    remaining = content
    carry: Optional[str] = None  # open fence (run + language tag) when previous chunk ended mid-fence
    carry_header: Optional[str] = None  # table header + separator when it ended mid-table
    mid_line = False  # ``remaining`` opens with the tail of a line cut by the previous split
    while remaining:
        prefix = f"{carry}\n" if carry is not None else ""
        if carry_header:
            prefix = f"{carry_header}\n"
        # Body budget after prefix/fence/indicator; floored so a tiny max_length can't stall.
        headroom = max_length - INDICATOR_RESERVE - _len(prefix) - CLOSE_RESERVE
        if headroom < 1:
            headroom = max(1, max_length // 2)
        # Remainder fits in one final chunk; close the fence still open after a reopened one.
        if _len(prefix) + _len(remaining) <= max_length - INDICATOR_RESERVE:
            still_open = fence_opener_after(remaining, carry) if carry is not None else None
            close = f"\n{fence_run(still_open)}" if still_open is not None else ""
            if not close or _len(prefix) + _len(remaining) + len(close) <= max_length - INDICATOR_RESERVE:
                chunks.append(prefix + remaining + close)
                break
        # Natural split (newline, then space); a custom _len budget maps to a codepoint offset.
        _cp_limit = (
            _custom_unit_to_cp(remaining, headroom, _len) if _len is not len else headroom)
        region = remaining[:_cp_limit]
        split_at = region.rfind("\n")
        if split_at < _cp_limit // 2:
            split_at = region.rfind(" ")
        if split_at < 1:
            # Floor at one codepoint: a zero _cp_limit (max_length 0/1, or a surrogate pair
            # wider than the utf16 budget) would never shrink ``remaining``; overshooting beats
            # a hang.
            split_at = max(1, _cp_limit)
        # Don't split inside an inline code span or an open Markdown link:
        # an unpaired backtick breaks MarkdownV2, and a cut between "[" and
        # its closing ")" strands a half link in each chunk. One guard's
        # retreat can re-expose the other's hazard in the shorter candidate
        # (retreating past the "[" may also cross a backtick), so the guards
        # settle split_at to a fixed point; it strictly decreases per move,
        # which guarantees termination.
        while True:
            candidate = remaining[:split_at]
            moved = False
            backtick_count = candidate.count("`") - candidate.count("\\`")
            if backtick_count % 2 == 1:
                last_bt = candidate.rfind("`")
                while last_bt > 0 and candidate[last_bt - 1] == "\\":
                    last_bt = candidate.rfind("`", 0, last_bt)
                if last_bt > 0:
                    safe_split = max(
                        candidate.rfind(" ", 0, last_bt), candidate.rfind("\n", 0, last_bt))
                    if safe_split > _cp_limit // 4:
                        split_at = safe_split
                        moved = True
            link_lb = _open_link_bracket(candidate)
            if link_lb > 0:
                safe_split = max(
                    candidate.rfind(" ", 0, link_lb), candidate.rfind("\n", 0, link_lb))
                if safe_split > _cp_limit // 4:
                    split_at = safe_split
                    moved = True
            if not moved:
                break
        # Pipe tables: move a split that lands mid-table to before the header when the
        # whole table fits a fresh chunk; a larger table splits between rows and the next
        # chunk repeats its header (``carry_header``). Fenced pipes are not tables.
        if fence_opener_after(remaining[:split_at], carry) is None:
            # A continuation chunk's header lives only in ``prefix``; let the row check see it.
            if carry_header:
                row_start = table_row_start(prefix + remaining, len(prefix) + split_at) - len(prefix)
                split_at = row_start if row_start >= 1 else split_at  # first row of remaining: oversized
            else:
                split_at = table_row_start(remaining, split_at)
            split_at = table_rollback_point(
                remaining, split_at, lambda t: _len(t) <= max_length - INDICATOR_RESERVE)
        split_at = _before_trailing_opener(remaining, split_at, carry)
        chunk_body = remaining[:split_at]
        rest = remaining[split_at:]
        remaining = rest.lstrip()
        full_chunk = prefix + chunk_body
        # Walk only chunk_body (not the prepended prefix) for the fence state.
        carry = fence_opener_after(chunk_body, carry)
        # A blank line ends the table, even when the split falls between its two newlines.
        boundary = rest[:len(rest) - len(remaining)]
        breaks = boundary.count("\n") + chunk_body.endswith("\n")
        carry_header = None if carry is not None or breaks > 1 else _next_table_header(
            chunk_body, full_chunk, mid_line, carry_header, remaining, max_length // 4, _len)
        mid_line = not breaks
        # Close the orphaned fence (with its own backtick run) so the chunk stands alone.
        chunks.append(f"{full_chunk}\n{fence_run(carry)}" if carry is not None else full_chunk)
        carry, remaining = _skip_carried_closer(carry, remaining, mid_line)
    if len(chunks) > 1:
        chunks = [f"{chunk} ({i + 1}/{len(chunks)})" for i, chunk in enumerate(chunks)]
    return chunks


def is_partial_delivery(result: Any) -> bool:
    """True when a split payload was PARTLY delivered (``raw_response["partial_overflow"]``, the
    contract split-sending adapters set via :func:`with_partial_send` and the stream consumer reads): the visible
    head must never be sent again."""
    raw = getattr(result, "raw_response", None)
    return isinstance(raw, dict) and bool(raw.get("partial_overflow"))


def with_partial_send(result: Any, undelivered: list[str], delivered: list[str], *, tail_certain: bool = True) -> Any:
    """Mark a split-send failure after earlier chunks landed with the ``partial_overflow`` contract (the key
    ``_edit_overflow_split`` sets and the stream consumer reads; every split-sending adapter shares it), so
    no caller re-sends the visible head; ``undelivered`` (for ``_resume_partial_send``) is attached
    only when ``tail_certain``. An uncertain failure reports ``unattempted_chunks``: the messages after
    the one in flight, which never left."""
    raw = dict(result.raw_response) if isinstance(result.raw_response, dict) else {}
    if not tail_certain and len(undelivered) > 1:
        raw["unattempted_chunks"] = tuple(undelivered[1:])
    if delivered:
        raw.update({
            "partial_overflow": True, "delivered_chunks": len(delivered), "total_chunks": len(delivered) + len(undelivered),
            "last_message_id": delivered[-1], "continuation_message_ids": tuple(delivered[1:])})
        if tail_certain and undelivered:
            raw["undelivered_chunks"], raw["delivered_message_ids"] = tuple(undelivered), tuple(delivered)
    result.raw_response = raw or result.raw_response
    return result
