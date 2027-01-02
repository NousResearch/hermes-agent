"""Fence an unsettled claim in a live owner without inventing a terminal result."""
import asyncio
import logging

from gateway.session_persistence import authority_persistence
from gateway.session_producer_lifecycle import drop_producer_turn
from gateway.session_worker_return import clear_worker_returned
from persistence.authority.admissions import SteerTransfers
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal
from storage_errors import is_disk_full_error

logger = logging.getLogger(__name__)


def _mark_unknown(authority, row):
    # A steer it carried is never replayed: interrupted if delivered, else queued again.
    transfers = _transfers(authority, authority.sessions.get(row['target_session_id']), row)
    return authority_persistence(authority).admissions.mark_unknown(
        epoch=authority.epoch, admission_id=row['admission_id'], generation=row['generation'], transfers=transfers)


def _transfers(authority, live, row) -> SteerTransfers | None:
    """The steers handed to this claim (``prompt.steer_queued``), read once its execution returned."""
    if live is None:
        return None
    from gateway.session_queued_controls import steer_transfers
    with live.event_stream.lock:
        return steer_transfers(authority, row['target_session_id'], row['generation'])


async def recover_failed_settlement(authority, row):
    # A full disk or held SQLite writer may also block the recovery stamp. Retain this owner
    # and its captured result until the storage fence can commit; never manufacture a reply.
    # A full disk does not clear on its own: double the wait per attempt up to the cap and say so
    # once, so hours of outage cost neither a spinning retry loop nor a warning per attempt.
    wait, warned = _FULL_DISK_RETRY_S, False
    while True:
        try:
            from gateway.session_runtime_workers import track_mutation
            writer = track_mutation(authority, asyncio.to_thread(_mark_unknown, authority, row))
            return await asyncio.shield(writer)
        except (OSError, *STORE_FAILURES) as exc:
            if not is_disk_full_error(exc):
                await asyncio.sleep(1)
                continue
            if not warned:
                warned = True
                logger.warning('Admission %s: the disk is full; the recovery stamp retries with backoff '
                               'up to %.0fs until space is freed', row['admission_id'], _FULL_DISK_RETRY_MAX_S)
            else:
                logger.debug('Admission %s: the disk is still full; the recovery stamp retries in %.0fs',
                             row['admission_id'], wait)
            await asyncio.sleep(wait)
            wait = _next_disk_full_wait(wait)


def _local_viewer_streamed_final(response, captured_result):
    """Final reply text for a streamed local-viewer turn whose handler returned ``None`` to
    suppress messaging-adapter resend, matching tui_gateway's ``message.complete`` contract."""
    if (response is not None or captured_result.get('_notification_reply_muted')
            or captured_result.get('silenced') is True):
        return None
    final = captured_result.get('final_response')
    if not isinstance(final, str) or not final:
        return None
    from gateway.response_filters import is_intentional_silence_agent_result
    return None if is_intentional_silence_agent_result(captured_result, final) else final


def _add_runtime_footer(complete, captured_result):
    """Name the runtime footer the reply's stored row keeps. ``text`` ends with it too, streamed or not:
    the CLI, the TUI and an app that predates the field show it from there."""
    footer, text = captured_result.get('runtime_footer'), complete.get('text')
    if not isinstance(footer, str) or not footer or not isinstance(text, str) or not text:
        return
    if not text.endswith(f'\n\n{footer}'):
        complete['text'] = complete['content'] = f'{text}\n\n{footer}'
    complete['runtime_footer'] = footer


def _limit_stop_reason(outcome, captured_result):
    """The limit that ended the turn short of an answer, in ACP's words, else None."""
    from agent.turn_failure_copy import is_max_iteration_handoff
    if outcome == 'interrupted':
        return None
    if captured_result.get('output_capped') is True:
        return 'max_tokens'
    return 'max_turn_requests' if is_max_iteration_handoff(captured_result) else None


def completion_payload(row, settled, response, captured):
    # ``status`` is the message.complete contract's TurnStatus: the Desktop
    # extends a Stopped bubble to the persisted partial only on 'interrupted'.
    complete = {
        'text': response, 'content': response, 'admission_id': row['admission_id'],
        'outcome': 'cancelled' if settled['outcome'] == 'interrupted' else settled['outcome'],
        'status': {'completed': 'complete', 'interrupted': 'interrupted'}.get(
            settled['outcome'], 'error')}
    # Only the agent's reuse site sets this (never inferred from equal text): the
    # final repeats a reply the viewer already painted, so it settles in place.
    captured_result = (captured or {}).get('result') or {}
    if captured_result.get('silenced') is True:
        complete['text'] = complete['content'] = ''
        complete['silent'] = True
    # A gateway-owned refusal brings its own descriptor (``session_cron.execute``); every other failed
    # turn gets the one the TUI path builds from the same result, so the viewer shows the right card.
    if stop_reason := _limit_stop_reason(settled['outcome'], captured_result):
        complete['stop_reason'] = stop_reason
    surface = captured_result.get('error_surface')
    if not isinstance(surface, dict) and complete['status'] == 'error':
        from agent.error_surface import build_error_surface_from_result
        surface = build_error_surface_from_result(
            captured_result, provider=str(captured_result.get('provider') or ''),
            model=str(captured_result.get('model') or ''))
    if isinstance(surface, dict):
        complete['error_surface'] = surface
    # A reply typed into a scheduled job's chat runs in a new one (``session_cron_fork``): a viewer opens it.
    if captured_result.get('continued_session_id'):
        complete['continued_session_id'] = captured_result['continued_session_id']
    if captured_result.get('local_viewer'):
        if (final := _local_viewer_streamed_final(response, captured_result)) is not None:
            complete['text'] = complete['content'] = final
        if captured_result.get('response_previewed'):
            complete['response_previewed'] = True
        if captured_result.get('response_transformed'):
            complete['response_transformed'] = True
        if isinstance(captured_result.get('warning'), str) and captured_result['warning']:
            complete['warning'] = captured_result['warning']
        if isinstance(captured_result.get('unsaved'), str):
            complete['unsaved'] = captured_result['unsaved']
        if isinstance(captured_result.get('billing_block'), dict):
            complete['billing'] = captured_result['billing_block']
        if isinstance(captured_result.get('failure_reason'), str) and captured_result['failure_reason']:
            complete['failure_reason'] = captured_result['failure_reason']
        if isinstance(captured_result.get('last_reasoning'), str) and captured_result['last_reasoning'].strip():
            complete['reasoning'] = captured_result['last_reasoning'].strip()
        _add_runtime_footer(complete, captured_result)
    if complete.get('text') and complete['text'] == captured_result.get('stored_notice'):
        # The chat already holds this line as its own row; as the turn's reply it would show twice.
        complete['text'] = complete['content'] = ''
    if complete.get('text') and captured_result.get('response_reused'):
        complete['response_reused'] = True
    # The committed row addresses of the turn: a viewer binds the streamed reply to
    # its stored row, so a transcript read racing this frame never paints it twice.
    # ``submission_id`` names whose turn it is: the sending viewer binds its optimistic
    # prompt (``user-<submission_id>``), which the queued admission ack could not name.
    # The turn end recorded the session-cumulative stats (``session_usage.publish_usage``):
    # main's TUI read ``message.complete.usage`` for its status bar and ``/usage`` totals.
    if isinstance((captured or {}).get('session_usage'), dict):
        from gateway.session_usage import tui_usage
        complete['usage'] = tui_usage(captured['session_usage'])
    if isinstance(captured_result.get('persisted_turn'), dict):
        complete['persisted_turn'] = {**captured_result['persisted_turn'],
                                      'submission_id': (row.get('submission_ids') or [row['request_id']])[0]}
    return complete


def _publish_completion(authority, live, ref, row, settled, response, captured, unsaved=None):
    """Thread-safe half of terminal publication; the caller holds the stream lock. No SQLite write
    happens here: loop-side readers wait on this lock, so it never spans storage I/O. ``unsaved`` is
    the notice of a reply the full disk would not let settlement store (``_settle_when_space_returns``)."""
    try:
        live.controls.snapshot(ref.session_id, None)
    except Exception:
        logger.exception('Terminal control cleanup failed for admission %s', row['admission_id'])
    complete = completion_payload(row, settled, response, captured)
    if unsaved:
        complete.update(warning=unsaved, failure_reason='disk_full')
    notice = owner_stop_notice(captured, settled['outcome'], row)
    if notice and not complete.get('warning'):
        # ``warning`` is the slot every surface already renders on message.complete (Ink activity
        # line, Desktop toast), so a turn the owner's stop cut short says why (#134889 F1).
        complete['warning'] = notice
    live.event_stream.publish(ref.session_id, complete)


RESTART_INTERRUPT_NOTICE = ('Gateway restarting: this turn was interrupted and will not be run again. '
                            'Send your message again once Hermes reconnects.')
SHUTDOWN_INTERRUPT_NOTICE = ('Gateway shutting down: this turn was interrupted and will not be run again. '
                             'Send your message again once Hermes is back.')


def owner_stop_notice(captured, outcome, row=None):
    """The named notice for a turn the owner's restart/stop interrupted, or None. With the default
    ``agent.restart_drain_timeout: 0`` a restart interrupts in-flight turns at once; the admission
    settles ``interrupted`` and is never replayed, so the viewer is told the restart did it.
    An unattended ``row`` (cron, automation, webhook) has nobody to resend it, so it gets the
    neutral automation copy instead of resend advice (#134889 GW-20, GW-10's rule)."""
    # The cause is the one the turn recorded when it was interrupted (stop() interrupts with these
    # reasons), never the runner's flags at publication: a user Stop whose settlement was delayed
    # until after shutdown began is still the user's Stop.
    from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
    cause = ((captured or {}).get('result') or {}).get('interrupt_message') if outcome == 'interrupted' else None
    notice = {_INTERRUPT_REASON_GATEWAY_RESTART: RESTART_INTERRUPT_NOTICE,
              _INTERRUPT_REASON_GATEWAY_SHUTDOWN: SHUTDOWN_INTERRUPT_NOTICE}.get(cause)
    if notice is not None and row is not None:
        from gateway.session_unattended_unknown import is_unattended
        if is_unattended(row):
            from agent.turn_failure_copy import AUTOMATION_INTERRUPTED_NOTICE
            return AUTOMATION_INTERRUPTED_NOTICE
    return notice


def gateway_refusal_boundary(captured, outcome):
    """``(notice, display_metadata)`` for a failed turn the gateway itself refused with a renderable
    descriptor (``result.error_surface``: ``session_cron.execute``, ``session_policy.refused_turn_result``), else None."""
    value = (captured or {}).get('result') or {}
    surface, error = value.get('error_surface'), value.get('error')
    if outcome != 'failed' or not isinstance(surface, dict) or not isinstance(error, str) or not error:
        return None
    return error, {'error': error, 'error_surface': dict(surface)}


def _release_media(authority, admission_id):
    """Terminal media cleanup: its own write txn after publication, never under the stream lock."""
    try:
        from gateway.session_ingress_media import release_admission_media
        release_admission_media(authority_persistence(authority), admission_id)
    except Exception:
        logger.exception('Terminal media cleanup failed for admission %s', admission_id)


def commit_and_publish(authority, live, ref, row, response, outcome, captured, settlement):
    """Worker-thread settlement: redaction, encoding and the SQLite write never stall the owner loop.

    The write runs OUTSIDE ``event_stream.lock``: attach, replay, receipts and pending publication
    take that lock on the loop, and a writer held by another process (up to ``_WRITE_PATIENCE_S``)
    would stall every session behind it. Ordering is kept by ``live.settling``: from before the
    write until the completion frame is published, lock holders read this claim as still started,
    so none sees the terminal row without its completion. ``settlement`` receives the committed
    ``(settled, response)`` before publication, so a publish failure is not a lost commit.
    The caller publishes idle ``session.info`` on the loop afterwards (bot receipt wakeups are tasks).
    """
    from gateway.session_results import finish_result, prepare_result
    # Compaction, redaction and outcome flags are CPU-only; a retried write reuses them.
    prepared = settlement.get('prepared') or prepare_result(row, response, outcome, captured)
    settlement['prepared'] = prepared
    admission_id = row['admission_id']
    # ``live`` is the drain's own entry: a delete committing on the loop after this write may
    # already have dropped it from ``authority.sessions``.
    with live.event_stream.lock:
        live.settling.update((r['admission_id'], r) for r in (row, *row.get('batch_rows', ())))
    transfers = _transfers(authority, live, row)
    try:
        settlement['settled'], settlement['response'] = finish_result(
            authority_persistence(authority), epoch=authority.epoch, row=row, response=response, outcome=outcome,
            result=captured, prepared=prepared, transfers=transfers)
        with live.event_stream.lock:
            for member in (admission_id, *row.get('batch_ids', ())):
                live.settling.pop(member, None)
                live.shown.pop(member, None)  # the committed rows answer readers from here on
            if not settlement.get('shown'):  # a full disk already ended the turn for its viewers
                _publish_completion(authority, live, ref, row, settlement['settled'], settlement['response'], captured)
    finally:
        with live.event_stream.lock:
            for member in (admission_id, *row.get('batch_ids', ())):
                live.settling.pop(member, None)


# Pauses between settlement attempts after a transient storage error (held writer past its
# patience, full disk). Bounded: the attempts after the last one fall back to the unknown fence,
# except on a full disk (``_settle_when_space_returns``).
_SETTLE_RETRY_DELAYS_S = (0.5, 2.0)
# The wait before the first retry while the disk stays full, and the cap it doubles up to: how soon
# a freed disk lets the FIFO move on, without spinning a core or flooding the log for hours.
_FULL_DISK_RETRY_S = 2.0
_FULL_DISK_RETRY_MAX_S = 30.0


def _next_disk_full_wait(wait: float) -> float:
    """The wait after another disk-full failure: double, never below the first wait, capped at 30 s."""
    return min(max(wait * 2, _FULL_DISK_RETRY_S), _FULL_DISK_RETRY_MAX_S)


def _attempt(authority, live, ref, row, response, outcome, captured, settlement):
    from gateway.session_runtime_workers import track_mutation
    return asyncio.shield(track_mutation(authority, asyncio.to_thread(
        commit_and_publish, authority, live, ref, row, response, outcome, captured, settlement)))


async def settle_with_retry(authority, live, ref, row, response, outcome, captured, settlement):
    """Commit the captured result, retrying a transient storage failure a bounded number of times.

    One locked or full write must not turn a finished answer into an ``unknown`` turn whose result
    lives only in memory. Retrying is exact: a write that committed before reporting failure is
    read back by ``finish_result``, and a failure after the commit (``settled`` set) never retries.
    A fence refusal (``AuthorityRefusal``) is not transient and is raised at once."""
    for delay in (*_SETTLE_RETRY_DELAYS_S, None):
        try:
            return await _attempt(authority, live, ref, row, response, outcome, captured, settlement)
        except (OSError, *STORE_FAILURES) as exc:
            if 'settled' in settlement or (delay is None and not is_disk_full_error(exc)):
                raise
            if delay is None:
                break
            logger.warning('Settlement of admission %s deferred by storage (%r); retrying in %.1fs',
                           row['admission_id'], exc, delay)
            await asyncio.sleep(delay)
    await _settle_when_space_returns(authority, live, ref, row, response, outcome, captured, settlement)


def _reply_row_committed(captured) -> bool:
    """The agent's own flush committed the reply's transcript row (``persisted_turn`` names it
    only once that row committed)."""
    persisted = ((captured or {}).get('result') or {}).get('persisted_turn')
    return isinstance(persisted, dict) and persisted.get('final_assistant_row_id') is not None


def full_disk_notice(authority, captured):
    """What the full disk cost this reply. Only the settlement write is known to have failed: the
    agent's own flush may already have committed the reply's transcript row."""
    from hermes_constants import display_hermes_home
    home = display_hermes_home(authority_persistence(authority).scope.profile_dir)
    if _reply_row_committed(captured):
        return (f'The disk holding {home} is full, so Hermes could not record how this turn ended. '
                'The reply is in the session history; Hermes will record the rest once some disk space is free.')
    return (f'The disk holding {home} is full, so this reply was not saved to the session history. '
            'Free some disk space before you send another message.')


async def _settle_when_space_returns(authority, live, ref, row, response, outcome, captured, settlement):
    """The disk is full: every write, the unknown fence's stamp included, fails until space is freed.

    Waiting on a write here kept the viewer's turn running with no end (its ``message.complete``
    follows the commit). The viewers get the reply's terminal frame now, saying it is not saved,
    while this owner keeps the claim started and retries the exact settlement: once space is freed
    it commits ``completed`` and the FIFO moves on, so the next message runs with no ``/discard``.
    External delivery and the waiter still follow the commit (``settle_and_deliver``).

    A viewer that missed that frame (a replay gap, a resume while the disk is still full) recovers
    the turn from its receipt: ``live.shown`` answers receipt and pending readers with the outcome and
    the stored-to-be result until the commit lands, so it never waits on a frame that is not coming
    and its exit code still reads the result (``completed: False`` of a ``--max-turns`` stop)."""
    logger.warning('Admission %s: the disk is full; its reply is shown unsaved and settlement retries '
                   'with backoff up to %.0fs until space is freed', row['admission_id'], _FULL_DISK_RETRY_MAX_S)
    shown_outcome, stored = settlement['prepared']
    notice = full_disk_notice(authority, captured)
    # The receipt's result carries it too: a viewer that recovers the turn from its receipt prints
    # what its peers read on the frame. The stored result keeps it only for a reply that is lost
    # for good; "will record the rest" is stale once the settlement lands.
    shown = {**stored, 'result': {**stored['result'], 'storage_warning': notice}}
    if not _reply_row_committed(captured):
        stored['result']['storage_warning'] = notice
    with live.event_stream.lock:
        _publish_completion(authority, live, ref, row, {'outcome': shown_outcome}, response,
                            captured, unsaved=notice)
        settlement['shown'] = True
        for member in (row, *row.get('batch_rows', ())):
            live.shown[member['admission_id']] = ({**member, 'status': 'terminal', 'outcome': shown_outcome}, shown)
    if authority.sessions.get(ref.session_id) is live:
        authority._publish_pending(ref)  # attached viewers stop listing it as running
    # Its viewers were shown this end: any storage error now (a held writer, the disk still full)
    # waits for the exact settlement, never the unknown fence, which would revoke that end.
    wait = _FULL_DISK_RETRY_S
    while True:
        await asyncio.sleep(wait)
        try:
            return await _attempt(authority, live, ref, row, response, outcome, captured, settlement)
        except (OSError, *STORE_FAILURES) as exc:
            if 'settled' in settlement:
                raise
            wait = _next_disk_full_wait(wait)
            logger.debug('Settlement of admission %s still deferred by storage (%r); retrying in %.0fs',
                         row['admission_id'], exc, wait)


def publish_terminal(authority, ref, row, settled, response, captured, *, shown=False):
    """Cleanup cannot withhold a committed outcome; publication is attempted once (``shown``: the
    full-disk frame already ended the turn for its viewers)."""
    live = authority.sessions[ref.session_id]
    with live.event_stream.lock:
        if not shown:
            _publish_completion(authority, live, ref, row, settled, response, captured)
    # Idle follows the completion so a viewer cannot mistake a settled turn for a lost frame.
    authority._publish_pending(ref)


async def settle_and_deliver(authority, live, ref, row, response, outcome):
    """Own settlement through delivery even if the drain's waiter is cancelled.

    Terminal media collection can scan a multi-GB transcript. Start it only after
    delivery (or a failed attempt), tracked separately so it cannot delay the FIFO.
    """
    admission_id = row['admission_id']
    settled, discarded = None, False
    try:
        settlement = {}
        try:
            # Redaction, encoding and the SQLite write run off-loop: one turn's settlement must
            # not stall every other session. Publication takes the stream lock only after
            # the write commits; this owner also outlives a cancelled drain.
            captured = authority.pending_results.get(admission_id)
            try:
                await settle_with_retry(authority, live, ref, row, response, outcome, captured, settlement)
            finally:
                if 'settled' in settlement:
                    settled, response = settlement['settled'], settlement['response']
                    authority.pending_results.pop(admission_id, None)
            # Idle follows the completion; its bot receipt wakeups are loop tasks. A delete
            # that committed while the write yielded already retired this live entry.
            if authority.sessions.get(ref.session_id) is live:
                authority._publish_pending(ref)
        except Exception:
            logger.exception(
                'Settlement or publication of admission %s failed', admission_id)
            with live.event_stream.lock:
                for member in (admission_id, *row.get('batch_ids', ())):
                    live.shown.pop(member, None)  # recovery decides what readers see now
            if settled is None:
                kept = authority.pending_results.setdefault(admission_id, {
                    'result': {'final_response': response, 'failed': outcome == 'failed'}, 'usage': {}})
                if settlement.get('shown'):
                    kept['shown'] = True  # a later /discard commits it without a second frame
                try:
                    status = await recover_failed_settlement(authority, row)
                except AuthorityRefusal:
                    # Ownership moved; this owner may only release its process-local observers.
                    authority._pause(ref, 'unknown_execution')
                    return False
                # Discard can race the off-loop recovery stamp; its terminal decision wins.
                from gateway.session_authority import admission_row
                current = admission_row(authority_persistence(authority).admissions.get(admission_id=admission_id))
                status = current['status']
                if status == 'unknown':
                    from gateway.session_ingress import retain_unsettled_delivery
                    retain_unsettled_delivery(authority, admission_id)
                    authority._publish_pending(ref)
                    authority._pause(ref, 'unknown_execution')
                    return False
                # A write can commit before reporting failure. Re-read its exact result,
                # then publish the terminal outcome rather than inventing uncertainty.
                from gateway.session_results import admission_result
                # Read before the lock (no storage I/O under it: persistence.core.io_guard). A discard
                # commits outside that lock too, so holding it across the read ordered nothing.
                captured = admission_result(authority_persistence(authority), admission_id)
                with live.event_stream.lock:
                    authority.pending_results.pop(admission_id, None)
                    settled = current
                    if captured is None:
                        # An operator discarded uncertainty while recovery yielded. There is
                        # no committed answer to replay; its queued successor may now run.
                        authority.pending_deliveries.pop(admission_id, None)
                        waiter = authority.waiters.pop(admission_id, None)
                        if waiter is not None and not waiter.done():
                            waiter.set_exception(AuthorityRefusal('unknown_execution'))
                        discarded = True
                        return True
                    response = captured['result'].get('final_response') or ''
                publish_terminal(authority, ref, row, settled, response, captured,
                                 shown=bool(settlement.get('shown')))
        finally:
            # The stamp names a claimed, unsettled execution. Left in place, idle
            # mutations (session.updated) would carry a terminal generation and
            # a versioned viewer fence would discard them as late frames.
            with live.event_stream.lock:
                live.event_stream.execution = {}
                live.event_stream.settled_turn = live.event_stream.turn_segments if settled is not None and not discarded else None
                live.event_stream.turn_segments = None
                clear_worker_returned(authority, ref.session_id, row['generation'])
            authority.pending_stops.pop(ref.session_id, None)
            authority.pending_stop_causes.pop(ref.session_id, None)
            authority.pending_steers.pop(ref.session_id, None)
            authority.adopted.pop(ref.session_id, None)
            from gateway.session_queued_controls import publish_transfers
            publish_transfers(authority, ref, row['generation'])
            if settled is None or discarded:
                # Uncommitted (unknown or discarded): the user is not told an answer the FIFO lost.
                authority.pending_deliveries.pop(admission_id, None)
                drop_producer_turn(authority, admission_id)
                from gateway.session_ingress import fire_post_delivery
                await fire_post_delivery(authority, admission_id)
            from gateway.session_ingress import waiter_replies
            waiter_replies(authority).pop(admission_id, None)
            # Taken on every exit, so a turn that never settled leaves no reset for a later one.
            reset = authority.deferred_resets.pop(live.route, None)
        await _run_deferred_reset(live.route, reset)
        from gateway.session_ingress import deliver_settled, fire_post_delivery
        await deliver_settled(authority, admission_id)
        await fire_post_delivery(authority, admission_id)
        for sibling in row.get('batch_ids', ()):
            # Only the head sends the answer. Release every other adapter waiting for this turn.
            authority.native_waiters.discard(sibling)
            authority.take_admission_raw(sibling)
            drop_producer_turn(authority, sibling)
            await authority._resolve_settled_waiter(sibling, None)
        await authority._resolve_settled_waiter(admission_id, response)
        return True
    finally:
        # A resolution that raced this drain handed its collection here (``_resolved_unknown``):
        # honour it on every exit, settled or not.
        owed = admission_id in getattr(authority, '_drain_owned_collection', ())
        if owed:
            authority._drain_owned_collection.discard(admission_id)
        if settled is not None or owed:
            release_media_after_delivery(authority, row)


def hand_collection_to_drain(authority, admission_id):
    """The drain still owns this admission's claim: its exit queues the media collection."""
    owed = getattr(authority, '_drain_owned_collection', None)
    if owed is None:
        owed = authority._drain_owned_collection = set()
    owed.add(admission_id)


def release_media_after_delivery(authority, row):
    """Queue terminal media collection on the authority's one off-loop collector.

    Each collection can scan the whole transcript; running them one at a time bounds the worker
    threads and pooled read connections they hold however many media turns settle meanwhile.
    The collector is tracked, so shutdown and profile retirement join it. Only the admission id
    waits: the row can carry inline images and a client's whole conversation history."""
    queue = getattr(authority, '_media_release_queue', None)
    if queue is None:
        queue = authority._media_release_queue = []
    queue.append(row['admission_id'])
    queue.extend(row.get('batch_ids', ()))
    task = getattr(authority, '_media_release_task', None)
    if task is None or task.done():
        from gateway.session_runtime_workers import track_mutation
        authority._media_release_task = track_mutation(authority, _collect_queued_media(authority, queue))


async def _collect_queued_media(authority, queue):
    while queue:
        await asyncio.to_thread(_release_media, authority, queue.pop(0))


async def _run_deferred_reset(route, reset):
    """The auto-reset the settled turn deferred (``_hmwa_defer_exhaustion_reset``), before its
    waiter wakes: a delivery retry or the next DM then reads the fresh target."""
    if reset is not None:
        try:
            await reset()
        except Exception:
            logging.getLogger(__name__).exception('Deferred auto-reset of %s failed', route)


async def run_claimed_admission(authority, ref, live, row, *, resume=None):
    """Execute and settle one claimed admission; False when the drain must stop after it."""
    from gateway.run_plugin_injection import admission_turn_scope
    from gateway.session_claim_return import ClaimReturned, release_returned
    from gateway.session_managed_worker import ManagedExecutionUnknown, ManagedWorkerHandedOff
    from gateway.session_runtime_workers import track_mutation
    admission_id = row['admission_id']
    try:
        with admission_turn_scope(authority, ref, live, row):
            response, outcome = await authority._execute_claimed(ref, live, row, resume=resume)
        if outcome == 'settled_unknown':
            authority.deferred_resets.pop(live.route, None)  # no settlement follows, as below
            return True
    except BaseException as exc:
        # No settlement follows (a lost managed worker, a cancelled drain): the turn is never
        # replayed, so its deferred reset is dropped (the next turn re-detects the overflow),
        # never left to fire after a later settled turn with a stale entry.
        authority.deferred_resets.pop(live.route, None)
        if isinstance(exc, ManagedWorkerHandedOff):
            raise  # The next owner will settle and deliver it.
        from gateway.session_ingress import fire_post_delivery
        await fire_post_delivery(authority, admission_id)  # cancelled mid-turn: as an adapter task's finally
        if isinstance(exc, ClaimReturned):
            release_returned(authority, ref, live)
            return False
        if isinstance(exc, ManagedExecutionUnknown):
            return live.rescan  # a wake since the pause (a /discard) found this drain still running
        raise
    finally:
        authority.take_admission_raw(admission_id)  # also a claim that failed before execute_admission
    delivery = track_mutation(authority, settle_and_deliver(authority, live, ref, row, response, outcome))
    try:
        advance = await asyncio.shield(delivery)
    except asyncio.CancelledError:
        # Keep this FIFO's drain live until the committed reply has been handed off.
        # Cleanup itself is separately tracked and must not delay the next turn.
        try:
            await asyncio.shield(delivery)
        except Exception:  # health: allow BLE001 -- preserve the caller's cancellation
            logger.exception('Delivery of admission %s failed after its drain was cancelled', row['admission_id'])
        raise
    return advance
