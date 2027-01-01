"""Full JSON entries on the existing progress queue and editable-bubble state."""
from __future__ import annotations

import asyncio
import json
import logging
import queue
from contextlib import suppress
from gateway.platforms.base import BasePlatformAdapter
from gateway.relay.egress import declined_send

from gateway.full_progress_redaction import _redact_full_progress_args, _redact_full_progress_string


def enabled(ctx):
    # The latest-action view intentionally hides all arguments, even in diagnostic modes.
    return getattr(ctx, "progress_mode", None) == "full" and ctx.progress_grouping != "latest"


def make_edit_state(self, adapter, accepts_keyword):
    ctx = self._ctx
    len_fn = adapter.message_len_fn if isinstance(adapter, BasePlatformAdapter) else len
    try:
        raw_limit = int(getattr(adapter, "MAX_MESSAGE_LENGTH", 4000) or 4000)
    except Exception:
        logging.getLogger(__name__).debug("Invalid progress adapter cap", exc_info=True)
        raw_limit = 4000
    # Per-chat resolution (relay adapter fronting N platforms): cap and length unit follow the
    # chat's underlying platform; native adapters return their scalar/property unchanged.
    if isinstance(adapter, BasePlatformAdapter):
        with suppress(Exception):
            raw_limit = int(adapter.max_message_length_for_chat(ctx.source.chat_id) or 4000)
            len_fn = adapter.message_len_fn_for_chat(ctx.source.chat_id)
    if enabled(ctx):
        len_fn = measured_length(adapter, len_fn)
    return self._ProgressEditState(
        adapter=adapter, progress_lines=[], progress_msg_id=None,
        # "separate" = one message per tool (pre-v0.9 behavior)
        can_edit=ctx.progress_grouping != "separate",
        _progress_len_fn=len_fn,
        # Leave room for platform quirks / formatting; tiny test adapters keep a usable limit.
        _PROGRESS_TEXT_LIMIT=max(1, raw_limit - (64 if raw_limit > 128 else 0)),
        # Overflow edits pass metadata (Telegram topic/thread routing) only when edit_message takes it.
        _edit_accepts_metadata=(bool(ctx._progress_metadata) or enabled(ctx)) and accepts_keyword(adapter.edit_message, "metadata"),
    )


async def edit_progress_message(self, st, message_id: str, content: str):
    ctx = self._ctx
    kwargs = {"chat_id": ctx.source.chat_id, "message_id": message_id, "content": content}
    if getattr(st.adapter, "REQUIRES_EDIT_FINALIZE", False):
        kwargs["finalize"] = True
    if st._edit_accepts_metadata:
        kwargs["metadata"] = egress_metadata(ctx) if enabled(ctx) else ctx._progress_metadata
    return await st.adapter.edit_message(**kwargs)


def enqueue_full(ctx, tool_name, args, emoji):
    safe = _redact_full_progress_args(args if isinstance(args, dict) else {})
    name = _redact_full_progress_string(str(tool_name))
    ctx.last_was_terminal_block[0] = False
    ctx.progress_queue.put(("__full__", f"{emoji} {name}\n{json.dumps(safe, ensure_ascii=False)}"))


def egress_metadata(ctx):
    return {**(ctx._progress_metadata or {}), "_interim_send": True,
            "_literal_text": True, "_suppress_mentions": True}


def measured_length(adapter, raw_len):
    formatter = getattr(adapter, "format_literal_message", adapter.format_message)
    return lambda text: max(raw_len(text), raw_len(formatter(text)))


def result_ids(result):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    ids = (*raw.get("message_ids", ()), *raw.get("delivered_message_ids", ()),
           *getattr(result, "continuation_message_ids", ()), result.message_id)
    return tuple(dict.fromkeys(str(mid) for mid in ids if mid is not None))


def track(turn, result):
    if declined_send(result):
        turn._ctx._progress_decline_result = result
    if turn._ctx._cleanup_progress:
        for mid in result_ids(result):
            if mid not in turn._ctx._cleanup_msg_ids:
                turn._ctx._cleanup_msg_ids.append(mid)


def current(turn):
    return turn._ctx._run_still_current() and not turn._agent_interrupted()


def split_entry(st, text):
    """Split source bytes losslessly within both raw and formatted budgets."""
    chunks = []
    while text:
        # A partial escape (e.g. a trailing '<' before a digit) can cost more than the whole entry.
        if len(text) <= st._PROGRESS_TEXT_LIMIT and st._progress_len_fn(text) <= st._PROGRESS_TEXT_LIMIT:
            chunks.append(text)
            break
        low, high, best = 1, len(text), 0
        while low <= high:
            mid = (low + high) // 2
            if st._progress_len_fn(text[:mid]) <= st._PROGRESS_TEXT_LIMIT:
                best, low = mid, mid + 1
            else:
                high = mid - 1
        if not best:
            raise ValueError("Full progress adapter cannot fit one character")
        chunks.append(text[:best])
        text = text[best:]
    return chunks


def reset(st):
    st.progress_msg_id, st.progress_lines, st.pending_full_edit = None, [], False
    st.full_unconfirmed.clear()
    st.last_full_edit_skipped = False


def edit_confirmed(result):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return result.success and not raw.get("skipped")


async def flush_pending(turn, st):
    if st.pending_full_edit and st.progress_msg_id and not st.full_suppressed and current(turn):
        result = await turn._edit_progress_message(st, st.progress_msg_id, turn._progress_text(st.progress_lines))
        track(turn, result)
        from gateway.run_turn_progress_lifecycle import note_edit
        note_edit(st, result)
        if declined_send(result):
            # A refusal during a retry is as terminal as one on the first edit.
            st.full_suppressed = True
            reset(st)
        elif multipart(result) or (not result.success and not result.retryable):
            # Retire only this bubble. Its prefix was sent and the earlier edit
            # may have landed; only the queued entries are safe to send fresh.
            reset(st)
        elif edit_confirmed(result):
            st.pending_full_edit = False


async def reset_after_flush(turn, st):
    await flush_pending(turn, st)
    await send_entry(turn, st, None)
    if st.pending_full_edit or st.full_pending_entries:
        return False
    reset(st)
    return True


async def send_text(turn, st, text):
    ctx = turn._ctx
    result = await st.adapter.send(chat_id=ctx.source.chat_id, content=text,
                                   reply_to=ctx._progress_reply_to, metadata=egress_metadata(ctx))
    track(turn, result)
    st.full_suppressed = declined_send(result)
    return result


def multipart(result):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return bool(len(result_ids(result)) > 1 or raw.get("partial_delivery") or raw.get("partial_overflow")
                or getattr(result, "continuation_message_ids", ()))


def uncertain_or_multipart(result):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return bool(multipart(result) or raw.get("delivery_unknown") or raw.get("delivery_uncertain"))


async def edit_entry(turn, st, entry, combined):
    """True when the edit settles the entry; False permits a new-entry-only fallback."""
    result = await turn._edit_progress_message(st, st.progress_msg_id, combined)
    track(turn, result)
    if declined_send(result):
        st.full_suppressed = True
        reset(st)
        return True
    # Retryable single-message edits are idempotent even when their receipt is
    # uncertain. Keep their ID and complete content; multipart sends cannot replay.
    if multipart(result) or (uncertain_or_multipart(result) and not result.retryable):
        reset(st)
        return True
    if result.success or result.retryable:
        from gateway.run_turn_progress_lifecycle import note_edit
        note_edit(st, result, entry)
        st.progress_lines.append(entry)
        st.pending_full_edit = not edit_confirmed(result)
        return True
    reset(st)
    st.can_edit = False
    return False


async def deliver_entry(turn, st, entry):
    """Return False only when an older pending edit still blocks this entry."""
    if st.full_suppressed or not current(turn):
        return
    chunks = split_entry(st, entry)
    if len(chunks) > 1:
        await flush_pending(turn, st)
        # Never discard a retryable edit that owns an entry not yet confirmed.
        if st.pending_full_edit:
            return False
        reset(st)
        for chunk in chunks:
            if st.full_suppressed or not current(turn):
                break
            result = await send_text(turn, st, chunk)
            if not result.success:
                break  # An ambiguous/partial receipt never authorizes replay.
        reset(st)
        return
    combined = turn._progress_text(st.progress_lines + [entry])
    if st.progress_lines and st._progress_len_fn(combined) > st._PROGRESS_TEXT_LIMIT:
        if any(getattr(line, "key", None) is not None for line in st.progress_lines):
            from gateway.run_turn_progress_lifecycle import roll_keyed
            return await roll_keyed(turn, st, entry)
        await flush_pending(turn, st)
        if st.pending_full_edit:
            return False
        reset(st)
        combined = entry
    if st.can_edit and st.progress_msg_id is not None:
        if await edit_entry(turn, st, entry, combined):
            return
    # An awaited edit (including rollover) can outlive the run that owned it.
    if st.full_suppressed or not current(turn):
        return
    result = await send_text(turn, st, entry)
    if st.can_edit and result.success and result.message_id and not uncertain_or_multipart(result):
        st.progress_msg_id, st.progress_lines = result.message_id, [entry]
    else:
        reset(st)


async def retry_pending_entries(turn, st):
    """Keep later queue items behind a blocked entry without spinning on retry."""
    while st.full_pending_entries:
        await send_entry(turn, st, None)
        if st.full_pending_entries:
            await asyncio.sleep(0.3)


async def deliver_pending_entries(turn, st):
    while st.full_pending_entries:
        entry = st.full_pending_entries.pop(0)
        if await deliver_entry(turn, st, entry) is False:
            st.full_pending_entries.insert(0, entry)
            return


async def send_entry(turn, st, entry, *, draining=False):
    """Retain entries in order and reconcile in-flight work through cancellation."""
    if entry is not None:
        st.full_pending_entries.append(entry)
    child = asyncio.create_task(deliver_pending_entries(turn, st))
    cancelled = False
    while True:
        try:
            await asyncio.shield(child)
            break
        except asyncio.CancelledError:
            if child.cancelled():
                raise
            cancelled = True
        except Exception:
            if cancelled:
                raise asyncio.CancelledError from None
            raise
    if cancelled and not draining:
        raise asyncio.CancelledError


def entry_text(raw):
    if isinstance(raw, tuple) and len(raw) == 2 and raw[0] == "__full__":
        return raw[1]
    return str(raw)


async def drain(turn, st):
    while True:
        try:
            raw = turn._ctx.progress_queue.get_nowait()
        except queue.Empty:
            break
        from gateway import run_turn_progress_lifecycle as lifecycle
        if not current(turn):
            lifecycle.resolve_ack(raw)
            continue
        if lifecycle.is_marker(raw):
            await lifecycle.send_marker(turn, st, raw, draining=True)
        elif turn._is_reset_marker(raw):
            await reset_after_flush(turn, st)
        else:
            await send_entry(turn, st, entry_text(raw), draining=True)
    await flush_pending(turn, st)
    await send_entry(turn, st, None, draining=True)
