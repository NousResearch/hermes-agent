"""The adapter processing lifecycle of producer-admitted turns and process notices.

A chat message an adapter hands to ``handle_message`` is bracketed by
``BasePlatformAdapter._process_message_background``: the typing refresh, ``on_processing_start``,
and ``on_processing_complete`` once its reply was sent. A producer delivery is only committed at
ingress (off the transport reader, acknowledged on the commit) and the authority's drain runs it, so
no adapter task brackets it; neither does one a messaging follow-up sent while its chat was busy
(``dispatch_shared_busy``). The executor does, for those admissions only (any other messaging
admission's own adapter task already brackets it):

- opened when the admission starts executing, not when it commits: a delivery queued behind a
  running turn is acknowledged when it runs, as the in-band queue's are (``run_turn_followup_ack``);
- the foreground typing refresh ends with execution, before the reply is sent (#117300 pauses it
  there); worker-aware adapters may retain typing until the session's background work finishes;
- the outcome is reported once: an interrupted turn as CANCELLED and a failed one as FAILURE when
  execution ends; a completed one after its settlement, by the reply's send (``deliver_settled``),
  or as FAILURE when settlement dropped the reply (``drop_producer_turn``). A busy follow-up's reply
  is sent by its observer after settlement, so the observer reports it, by that send's result
  (``close_observed_turn``): a failed send never shows success.
"""
import asyncio
from contextlib import asynccontextmanager

from gateway.platforms.base_activity import supports_automation_typing
from gateway.platforms.event import ProcessingOutcome
from gateway.session_results import settled_outcome

_HOOK_OUTCOMES = {
    'interrupted': ProcessingOutcome.CANCELLED,
    'failed': ProcessingOutcome.FAILURE,
    'completed': ProcessingOutcome.SUCCESS,
}


def _turns(authority):
    """admission id -> None (committed by a producer, not started) or its open ``_Bracket``."""
    turns = getattr(authority, 'producer_turns', None)
    if turns is None:
        turns = authority.producer_turns = {}
    return turns


def mark_producer_admission(authority, event, row):
    """``SessionAuthority._admitted``, in the commit's own tracked task: a producer's freshly queued
    row is the executor's to bracket. A re-send of a row already running or settled is not marked."""
    if getattr(event, '_producer_delivery', False) and row['status'] == 'queued':
        _turns(authority).setdefault(row['admission_id'], None)
        if getattr(event, '_busy_observed', False):
            _observed(authority).add(row['admission_id'])
            event._observed_turn = (authority, row['admission_id'])


def _observed(authority):
    """Admissions whose busy observer sends the reply, and so reports the completed outcome."""
    observed = getattr(authority, 'observed_producer_turns', None)
    if observed is None:
        observed = authority.observed_producer_turns = set()
    return observed


class _Bracket:
    def __init__(self, adapter, event, hooks):
        from gateway.platforms.base import _reply_anchor_for_event, _thread_metadata_for_event
        from gateway.platforms.helpers import typing_metadata_for_turn
        self.adapter, self.event, self.hooks = adapter, event, hooks
        # The status anchor is this turn's: a message that reaches the chat later must not move it.
        self.metadata = typing_metadata_for_turn(
            adapter, event.source.chat_id, _reply_anchor_for_event(event), _thread_metadata_for_event(event))
        self.stop = asyncio.Event()
        self.typing = None
        self.closed = False

    async def stop_typing(self, *, interrupted=False):
        task, self.typing = self.typing, None
        if interrupted:
            self.stop.set()
        # Cancelling the foreground refresh is not an interruption: an adapter may
        # still have completion-producing workers owned by this session. A later
        # failed delivery must also retire that owner, after the refresh is gone.
        if task is not None or interrupted:
            await self.adapter._stop_typing_refresh(self.event.source.chat_id, task, metadata=self.metadata)

    async def close(self, outcome):
        if self.closed:
            return
        self.closed = True
        await self.stop_typing(interrupted=outcome is not ProcessingOutcome.SUCCESS)
        if self.hooks:
            await self.adapter._run_processing_hook('on_processing_complete', self.event, outcome)


async def _open(authority, row, event):
    """The bracket of a producer-admitted row starting to execute, else None: an adapter that
    renders neither typing nor the processing hooks (a webhook) is left alone."""
    turns = _turns(authority)
    recovering = row['admission_id'] not in turns
    # Recovery validates the persisted route, but cannot retain admission-time markers.
    if recovering and 'automation' not in row['payload'].get('native_text_v1', {}):
        return None
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.profile_scope_prefetch import prefetched_delivery_scopes
    from gateway.run_turn_followup_ack import _followup_processing_hooks_apply
    adapter = authority.runner._adapter_for_source(event.source)
    if recovering and not supports_automation_typing(adapter):
        return None
    typing = adapter is not None and type(adapter).send_typing is not BasePlatformAdapter.send_typing
    hooks = _followup_processing_hooks_apply(adapter, event)
    if not (typing or hooks):
        turns.pop(row['admission_id'], None)
        return None
    bracket = None
    try:
        async with prefetched_delivery_scopes(adapter, event):  # the activity probe reads no file on the loop
            bracket = turns[row['admission_id']] = _Bracket(adapter, event, hooks)
            if typing:
                # None for a heartbeat or ``typing_indicator: false``, as on the adapter path.
                bracket.typing = adapter._start_typing_refresh(event, bracket.stop, bracket.metadata)
            if hooks:
                await adapter._run_processing_hook('on_processing_start', event)
    except BaseException:
        # Cancelled before ``producer_turn``'s finally exists: release what was opened here.
        if bracket is not None:
            bracket.stop.set()
            if bracket.typing is not None:
                bracket.typing.cancel()
        turns.pop(row['admission_id'], None)
        raise
    return bracket


def _executed_outcome(captured):
    """The outcome settlement will commit, as a hook outcome."""
    return _HOOK_OUTCOMES[settled_outcome(captured.get('terminal_result', captured.get('result')) or {})]


@asynccontextmanager
async def producer_turn(authority, row, event, captured):
    """Around ``execute_admission``'s run of *row*: ``captured`` is its ``execution_result``."""
    bracket = await _open(authority, row, event)
    if bracket is None:
        yield
        return
    outcome = ProcessingOutcome.FAILURE
    try:
        yield
        outcome = _executed_outcome(captured)
    finally:
        await bracket.stop_typing()
        if outcome is not ProcessingOutcome.SUCCESS:
            await close_producer_turn(authority, row['admission_id'], outcome)


async def close_producer_turn(authority, admission_id, outcome):
    """Report a settled producer turn's outcome (once; a no-op for any other admission)."""
    bracket = _turns(authority).pop(admission_id, None)
    if bracket is not None:
        await bracket.close(outcome)


async def close_settled_turn(authority, admission_id):
    """Settled with nothing left for the drain to send: SUCCESS, unless a busy observer still owes
    the send (``close_observed_turn`` reports it then)."""
    if admission_id not in _observed(authority):
        await close_producer_turn(authority, admission_id, ProcessingOutcome.SUCCESS)


async def close_observed_turn(event, delivered):
    """A busy follow-up's observer finished: report its turn by whether the reply was delivered (a
    turn that failed or was cancelled while executing was already reported; this is a no-op then).
    An observer released before its turn started (a pause notice: the row stays queued) gives up
    only the send; the entry stays, so the resumed turn still opens its lifecycle and the drain's
    send reports it."""
    authority, admission_id = getattr(event, '_observed_turn', (None, None))
    if authority is None:
        return
    _observed(authority).discard(admission_id)
    if _turns(authority).get(admission_id) is None:
        return
    await close_producer_turn(
        authority, admission_id, ProcessingOutcome.SUCCESS if delivered else ProcessingOutcome.FAILURE)


def drop_producer_turn(authority, admission_id):
    """The admission settled without its reply (unknown, discarded) or was cancelled before it ran:
    a started turn reports FAILURE, off the caller's path."""
    bracket = _turns(authority).pop(admission_id, None)
    if bracket is None or bracket.closed:
        return
    task = asyncio.get_running_loop().create_task(bracket.close(ProcessingOutcome.FAILURE))
    bracket.adapter._background_tasks.add(task)
    task.add_done_callback(bracket.adapter._background_tasks.discard)
