"""Acknowledged lifecycle entries on the turn's existing editable progress rail.

The full-tool sender remains the owner of retry/order/literal delivery. Lifecycle
entries add keyed heartbeat replacement, terminal receipts and a fenced close.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import queue
import threading
from contextlib import suppress

from gateway.platforms.base import BasePlatformAdapter
from gateway.relay.egress import declined_send
from gateway import run_turn_progress_full as full

logger = logging.getLogger("gateway.run")


class LifecycleLine(str):
    key: str | None

    def __new__(cls, text, key=None):
        line = super().__new__(cls, text)
        line.key = key
        return line


def enabled(adapter, source, grouping, native_cards=False):
    from gateway.run import _gateway_surface_passes_raw_text
    from gateway.bot_peer_notices import automatic_notices_allowed
    from gateway.session_detached import detached_route_of
    return bool(
        adapter is not None and grouping not in ("separate", "latest") and not native_cards
        and automatic_notices_allowed(source) and not detached_route_of(source)
        and not _gateway_surface_passes_raw_text(source.platform)
        and getattr(adapter, "SUPPORTS_MESSAGE_EDITING", True)
        and getattr(type(adapter), "edit_message", None) not in (None, BasePlatformAdapter.edit_message)
    )


async def await_exact(task):
    """Reconcile one child even through repeated parent cancellation."""
    cancelled = False
    while True:
        try:
            return await asyncio.shield(task), cancelled
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True
        except Exception:
            if cancelled:
                raise asyncio.CancelledError from None
            raise


def is_marker(raw):
    return isinstance(raw, tuple) and raw and raw[0] in {
        "__append__", "__upsert__", "__terminal__", "__flush__",
    }


def completion_for(result):
    """The queued turn owns its completion until the caller has accepted the result."""
    complete = result.get("_complete_lifecycle_progress") if isinstance(result, dict) else None
    return complete if callable(complete) else None


async def settle_completion(complete):
    """Join optional progress without replacing the final result or cancellation."""
    try:
        await complete()
    except Exception:
        logger.debug("Progress completion failed during settlement", exc_info=True)


def resolve_ack(raw, result=False):
    if is_marker(raw) and raw[0] in {"__terminal__", "__flush__"}:
        ack = raw[-1]
        if not ack.done():
            ack.set_result(result)


class LifecycleProgress:
    def __init__(self, turn):
        self.turn = turn
        self.lock = threading.RLock()
        self.open = True
        self.started = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.close_task: asyncio.Task | None = None

    def close_ingress(self):
        with self.lock:
            self.open = False

    def enqueue(self, raw):
        with self.lock:
            ctx = self.turn._ctx
            if self.open and ctx.progress_queue is not None:
                ctx.progress_queue.put(raw)
            else:
                resolve_ack(raw)

    async def complete(self, terminal_text=None):
        if self.close_task is None:
            self.close_task = asyncio.create_task(self.close(terminal_text))
        result, cancelled = await await_exact(self.close_task)
        if cancelled:
            raise asyncio.CancelledError
        return result

    async def close(self, terminal_text):
        task, ack = self.task, None
        try:
            if task is not None and not task.done():
                started = asyncio.create_task(self.started.wait())
                try:
                    await asyncio.wait({task, started}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    started.cancel()
                    with suppress(asyncio.CancelledError):
                        await started
                if terminal_text and not task.done():
                    ack = asyncio.get_running_loop().create_future()
                    self.turn._ctx.progress_queue.put(("__terminal__", terminal_text, ack))
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(ack), 5)
        finally:
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await await_exact(task)
            self.turn._drain_progress_queue()
            if ack is not None and not ack.done():
                ack.set_result(False)
        result = ack.result() if ack is not None and not ack.cancelled() else False
        refusal = self.turn._ctx._progress_decline_result
        if refusal is not None:
            return refusal
        return result if declined_send(result) else result is True


def needs_queue(disp, source, adapter, params):
    from gateway.run import _float_env, _gateway_compression_progress_notices_enabled
    from gateway.warning_notifications import diagnostic_turn_muted
    quiet = params.get("scheduled_heartbeat", False) or diagnostic_turn_muted(
        params.get("persist_user_display_metadata"), source.platform, disp.user_config)
    producers = (
        _gateway_compression_progress_notices_enabled()
        or params.get("defer_terminal_lifecycle_progress", False)
        or (_float_env("HERMES_AGENT_NOTIFY_INTERVAL", 180) > 0
            and disp._display_surface_mode("long_running_notifications", default=True, allow_generic=True) != "off")
    )
    return disp.needs_progress_queue or (not quiet and producers and enabled(
        adapter, source, disp.progress_grouping, disp._native_slack_task_cards))


def terminal_ids(result):
    """A failed edit's attempted primary target is not a delivery receipt."""
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    if raw.get("skipped"):
        return ()
    if confirmed(result):
        return full.result_ids(result)
    # A plugin may set partial_overflow for an ambiguous edit with no delivery at all.
    ids = (*raw.get("message_ids", ()), *raw.get("delivered_message_ids", ()),
           *getattr(result, "continuation_message_ids", ()))
    return tuple(dict.fromkeys(str(mid) for mid in ids if mid is not None))


def track(turn, st, result, terminal=False):
    full.track(turn, result)
    if terminal:
        turn._ctx._terminal_progress_msg_ids.update(terminal_ids(result))
    if declined_send(result):
        st.full_suppressed = True


def confirmed(result):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    return bool(result.success and not any(raw.get(k) for k in (
        "skipped", "partial_delivery", "partial_overflow", "delivery_unknown", "delivery_uncertain")))


async def send_text(turn, st, text, terminal=False):
    if st.full_suppressed or not full.current(turn):
        return None
    ctx = turn._ctx
    metadata = full.egress_metadata(ctx) if full.enabled(ctx) else {
        **(ctx._progress_metadata or {}), "_interim_send": True,
    }
    result = await st.adapter.send(chat_id=ctx.source.chat_id, content=str(text),
                                   reply_to=ctx._progress_reply_to, metadata=metadata)
    track(turn, st, result, terminal)
    return result


def note_edit(st, result, entry=None):
    """Only explicitly skipped edits leave entries safe for a fresh continuation."""
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    st.last_full_edit_skipped = bool(raw.get("skipped"))
    if full.edit_confirmed(result):
        st.full_unconfirmed.clear()
    else:
        if not st.last_full_edit_skipped:
            st.full_unconfirmed = [(line, False) for line, _ in st.full_unconfirmed]
        if entry is not None:
            st.full_unconfirmed.append((entry, st.last_full_edit_skipped))


async def settle_cancel(turn, st):
    await turn._drain_progress_on_cancel(st)
    if full.enabled(turn._ctx):
        await finish_buffer(turn, st)


async def finish_buffer(turn, st):
    """At close, continue only definitely unseen entries, never an uncertain edit."""
    await full.flush_pending(turn, st)
    pending = list(st.full_unconfirmed) if st.last_full_edit_skipped else []
    # A reset here is final, unlike a running full-tool reset which must keep retrying.
    full.reset(st)
    for entry, safe in pending:
        if safe:
            for chunk in full.split_entry(st, entry):
                result = await send_text(turn, st, chunk)
                if result is None or not confirmed(result):
                    return
    await full.send_entry(turn, st, None, draining=True)
    await full.flush_pending(turn, st)


def keyed_groups(turn, st, entry):
    """Keep the mutable singleton in the last bubble when an append rolls over."""
    keys = [line for line in st.progress_lines if getattr(line, "key", None) is not None]
    lines = [line for line in st.progress_lines if getattr(line, "key", None) is None]
    return turn._split_progress_groups(st, lines + [entry] + keys)


async def failed_keyed_edit(turn, st, group, entry, result, terminal):
    raw = result.raw_response if isinstance(result.raw_response, dict) else {}
    if not terminal and (raw.get("skipped") or result.retryable) and not full.multipart(result):
        includes_entry = any(line is entry for line in group)
        note_edit(st, result, entry if includes_entry else None)
        st.progress_lines, st.pending_full_edit = group, True
        return None if includes_entry else False
    if result.retryable or full.uncertain_or_multipart(result) or raw.get("skipped"):
        full.reset(st)
        return None
    full.reset(st)
    st.can_edit = False
    outcome = await deliver_line(turn, st, entry, terminal)
    return None if outcome is False else outcome


async def roll_keyed(turn, st, entry, terminal=False):
    if st.pending_full_edit:
        await full.flush_pending(turn, st)
        if st.pending_full_edit:
            return False
    groups = keyed_groups(turn, st, entry)
    for index, group in enumerate(groups):
        if st.full_suppressed or not full.current(turn):
            return False
        text = turn._progress_text(group)
        carries_terminal = terminal and any(line is entry for line in group)
        editing = index == 0 and st.progress_msg_id is not None
        if editing:
            result = await turn._edit_progress_message(st, st.progress_msg_id, text)
            track(turn, st, result, carries_terminal)
        else:
            result = await send_text(turn, st, text, carries_terminal)
        if result is None or not confirmed(result):
            if declined_send(result):
                return result
            if editing:
                return await failed_keyed_edit(turn, st, group, entry, result, terminal)
            # A fresh-send attempt is never replayable, even when the prefix edit
            # succeeded. False is reserved for an older edit blocking the entry.
            full.reset(st)
            return None
        st.progress_msg_id = result.message_id if not full.multipart(result) else None
        st.progress_lines = group if st.progress_msg_id else []
    return True


async def deliver_line(turn, st, entry, terminal=False):
    if st.full_suppressed or not full.current(turn):
        return False
    chunks = full.split_entry(st, entry)
    if len(chunks) > 1:
        await finish_buffer(turn, st)
        for chunk in chunks:
            result = await send_text(turn, st, chunk, terminal)
            if result is None or not confirmed(result):
                return result if declined_send(result) else False
        full.reset(st)
        return True
    combined = turn._progress_text(st.progress_lines + [entry])
    if st.progress_lines and st._progress_len_fn(combined) > st._PROGRESS_TEXT_LIMIT:
        if any(getattr(line, "key", None) is not None for line in st.progress_lines):
            return await roll_keyed(turn, st, entry, terminal)
        await finish_buffer(turn, st)
        combined = entry
    if st.can_edit and st.progress_msg_id is not None:
        result = await turn._edit_progress_message(st, st.progress_msg_id, combined)
        track(turn, st, result, terminal)
        if confirmed(result):
            st.progress_lines.append(entry)
            st.pending_full_edit = False
            st.full_unconfirmed.clear()
            if full.multipart(result):
                full.reset(st)
            return True
        if declined_send(result):
            return result
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        if not terminal and (raw.get("skipped") or result.retryable) and not full.multipart(result):
            note_edit(st, result, entry)
            st.progress_lines.append(entry)
            st.pending_full_edit = True
            return False
        if terminal and raw.get("skipped"):
            await finish_buffer(turn, st)
            return False
        if result.retryable or full.uncertain_or_multipart(result):
            return False
        full.reset(st)
        st.can_edit = False
    result = await send_text(turn, st, entry, terminal)
    if result is None:
        return False
    if confirmed(result) and st.can_edit and result.message_id and not full.multipart(result):
        st.progress_msg_id, st.progress_lines = result.message_id, [entry]
    else:
        full.reset(st)
    return result if declined_send(result) else confirmed(result)


async def deliver(turn, st, raw):
    result = turn._ctx._progress_decline_result or False
    try:
        if not full.current(turn) or st.full_suppressed:
            return result
        if st.full_pending_entries:
            await full.send_entry(turn, st, None)
            if st.full_pending_entries:
                # Cancellation drains bypass the normal retry gate. Leave the
                # terminal unacknowledged rather than overtaking older tools.
                return result
        if raw[0] == "__flush__":
            await full.flush_pending(turn, st)
            if not full.enabled(turn._ctx) and st.progress_msg_id and st.progress_lines:
                receipt = await turn._edit_progress_message(st, st.progress_msg_id, turn._progress_text(st.progress_lines))
                track(turn, st, receipt)
                result = receipt if declined_send(receipt) else confirmed(receipt)
            else:
                result = not st.pending_full_edit and not st.full_pending_entries
        else:
            st.skip_final_progress_edit = raw[0] == "__terminal__"
            key = raw[1] if raw[0] == "__upsert__" else None
            if key is not None:
                st.progress_lines = [line for line in st.progress_lines if getattr(line, "key", None) != key]
                st.full_unconfirmed = [(line, safe) for line, safe in st.full_unconfirmed
                                       if getattr(line, "key", None) != key]
            entry = LifecycleLine(raw[2] if key is not None else raw[1], key)
            result = await deliver_line(turn, st, entry, raw[0] == "__terminal__")
        refusal = turn._ctx._progress_decline_result
        if refusal is not None:
            result = refusal
        elif not declined_send(result):
            result = result is True and full.current(turn)
        return result
    finally:
        resolve_ack(raw, result)


async def send_marker(turn, st, raw, *, draining=False):
    _, cancelled = await await_exact(asyncio.create_task(deliver(turn, st, raw)))
    if cancelled and not draining:
        raise asyncio.CancelledError


def register_cleanup(response, ctx):
    from gateway.run_turn_bubble_cleanup import register_bubble_cleanup
    register_bubble_cleanup(response, dataclasses.replace(
        ctx, _cleanup_msg_ids=[mid for mid in ctx._cleanup_msg_ids if mid not in ctx._terminal_progress_msg_ids]))


async def handoff(response, turn):
    ctx = turn._ctx
    try:
        await turn._runner._run_agent_mark_streamed_delivery(response, ctx)
        if ctx._defer_progress_completion:
            registered = False
            async def complete(text=None):
                nonlocal registered
                try:
                    return await turn.lifecycle.complete(text)
                finally:
                    if not registered:
                        registered = True
                        register_cleanup(response, ctx)
            response["_complete_lifecycle_progress"] = complete
        else:
            register_cleanup(response, ctx)
        await turn._runner._hmwa_persist_unrun_turn(ctx, response)
        return response
    except BaseException:
        await settle_completion(turn.lifecycle.complete)
        raise


async def cleanup(owner, ctx, *, aborted=False, **tasks):
    if tasks.get("abandoned_context") is not None:
        # A coroutine being closed (possibly off-loop) must not suspend or spawn a task.
        await owner._run_agent_settle_turn_tasks(ctx, **tasks)
        return
    child = asyncio.create_task(owner._run_agent_settle_turn_tasks(ctx, **tasks))
    cancelled = False
    try:
        _, cancelled = await await_exact(child)
    except BaseException:
        aborted = True
        raise
    finally:
        if aborted or cancelled:
            async def close_all():
                try:
                    if ctx._complete_lifecycle_progress is not None:
                        await settle_completion(ctx._complete_lifecycle_progress)
                finally:
                    if ctx._descendant_progress_completion is not None:
                        await settle_completion(ctx._descendant_progress_completion)
            await await_exact(asyncio.create_task(close_all()))
    if cancelled:
        raise asyncio.CancelledError
