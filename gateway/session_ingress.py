"""Trusted messaging admission and the existing TurnRunner invocation boundary."""
import asyncio
import logging
import time
from contextvars import ContextVar
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import replace

from gateway.platforms.event import MessageEvent, ProcessingOutcome
from gateway.run_turn_setup_guard import TURN_MARKER_ATTRS
from gateway.session_envelope import restore_native
from gateway.session_identity import replace_source
from gateway.session_ingress_burst import _serial, busy_notices_sent
from gateway.session_producer_lifecycle import (
    close_observed_turn, close_producer_turn, close_settled_turn, producer_turn)
from hermes_cli.observability.shared_metrics_busy import (
    busy_turn_started, note_busy_admitted, note_busy_parked, settle_busy_arrival)
from gateway.session_persistence import authority_persistence
from gateway.session_private_reply import bind_later_lane
from gateway.session_worker_return import claimed_execution
from agent.stream_diag import claimed_turn_trace
from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal
from hermes_cli.profile_env import is_process_home

logger = logging.getLogger(__name__)

admission_author = ContextVar('admission_author', default=None)
executing_admission = ContextVar('executing_admission', default=False)
# The live session while the executing turn is one its viewer submitted (``is_viewer_input``), else None.
viewer_turn: ContextVar = ContextVar('viewer_turn', default=None)
# The live session of the executing admission, whoever submitted it (a viewer, a teammate bot, a relay).
admitted_live: ContextVar = ContextVar('admitted_live', default=None)
# Set by a busy-path caller that must be released once its input is durably queued.
busy_acceptance: ContextVar[asyncio.Future | None] = ContextVar('busy_acceptance', default=None)
# Set beside it by a caller that must also know when the row is durably committed (a busy burst's
# commit task, which command barriers and /restart wait on): ``busy_acceptance`` may already resolve
# once the input's FIFO position is fixed behind an earlier input of its chat still capturing.
busy_commit: ContextVar[asyncio.Future | None] = ContextVar('busy_commit', default=None)
# Set by an opted-in idle adapter's admission wait: resolved once the input's disposition is
# settled (a handled effect ran or an in-process turn was claimed), so the transport gets its
# verdict without waiting for the task; never resolved by cancellation or bare task completion.
idle_receipt_settled: ContextVar[asyncio.Future | None] = ContextVar('idle_receipt_settled', default=None)


def settle_idle_receipt() -> None:
    """Resolve the current opt-in idle wait (no-op outside one): its input proved consumed."""
    future = idle_receipt_settled.get()
    if future is not None and not future.done():
        future.set_result(None)


def record_command_receipt(command, turn_event) -> bool:
    """Mirror a queued command turn's admission receipt onto the command's own event: accepted
    when the turn committed, its drop when fenced, a transient ``_gateway_retry`` (nothing ran)
    otherwise — a refused turn never retires its command. Returns True (handed to the queue)."""
    if turn_event._gateway_accepted:
        command._gateway_accept()
    elif turn_event._gateway_drop_reason:
        command._gateway_drop(turn_event._gateway_drop_reason)
    else:
        command._gateway_retry_later()
    return True


def ack_idle_effect(event, result=None):
    """An idle input consumed as an effect (command reply, usage, refusal notice): ACK on the
    transport's event and settle an opted-in adapter's wait — never over a recorded DROP or a
    transient refusal (``_gateway_retry``: nothing ran, the receipt stays RETRY). Stub events
    carry no disposition. Returns *result* so call sites can ``return ack_idle_effect(event, r)``."""
    if (not hasattr(event, "_gateway_accept") or getattr(event, "_gateway_drop_reason", None) is not None
            or getattr(event, "_gateway_retry", False)):
        return result
    event._gateway_accept()
    settle_idle_receipt()
    return result


def fenced_drop(event):
    """An accepted /stop or /new fenced this input before admission: terminal DROP, handled."""
    event._gateway_drop("stale_generation")
    return True, None


def mute_receipt(event, accepted: bool):
    """A muted chat drops the message; a plaintext approval answered while busy accepts it."""
    event._gateway_accept_or_drop(accepted, "muted")
    return True, None


async def busy_lane_reply(runner, event, source, quick_key):
    """Busy slash/photo lane: a command answered inline is a consumed effect (ACK, settled) — a
    skill turn it falls through to keeps its own FIFO verdict."""
    handled, result = await runner._hm_busy_slash_or_photo(event, source, quick_key)
    if handled:
        return True, ack_idle_effect(event, result)
    return await runner._busy_skill_turn(event, source, quick_key)
# ``_validate_native`` clauses about the message's own content, safe to name to the sender's chat.
_CONTENT_CLAUSES = frozenset({
    'text', 'auto_skill', 'channel_prompt', 'channel_context', 'reply_expected', 'attachment_note',
    'media_urls', 'media_types', 'media_text_inlined', 'media_types_length', 'media_text_inlined_length',
    'media_filenames', 'media_filenames_length',
})

# Nothing was committed (main's busy-queue cap); /retry answers it before rewriting (#139257).
QUEUE_FULL_REPLY = ('⏳ Too many messages are already waiting in this conversation; '
                    'send this again after the current reply.')
# Nothing new was committed: the message id is already admitted with other content.
ALREADY_ADMITTED_REPLY = ('⚠️ Hermes already received a different message under this message id, so this '
                          'version was not saved. Send it again as a new message to continue.')


async def admit_message(authority, event):
    from gateway.session_authority import messaging_admission
    accepted, committed = busy_acceptance.get(), busy_commit.get()
    busy_acceptance.set(None)  # the drain task this schedules must not inherit the busy caller's future
    busy_commit.set(None)
    ingress = messaging_admission.set(True if accepted is None else accepted)
    try:
        receipt = await authority.admit_native(event)
        if committed is not None and not committed.done():
            committed.set_result(None)  # the row is durable (any status): a barrier may go on
    except AuthorityRefusal as exc:
        if exc.reason == 'stale_generation' and exc.field == 'route':
            event._gateway_drop("stale_generation")
            return None  # a later /stop or /new of the chat fenced it, as main cancels a queued row
        if exc.reason == 'invalid_params' and exc.field:
            event._gateway_drop("invalid_params")
            # Refused before commit (_validate_native): a refusal notice instead of a generic turn error.
            # The reply reaches the whole chat, so only content clauses are named; trust and provenance
            # clauses (and any new one) stay generic, and gateway.log keeps the clause (``_refuse``).
            named = f'{exc.reason}: {exc.field}' if exc.field in _CONTENT_CLAUSES else exc.reason
            return (f'⚠️ Hermes refused this message ({named}), so it was not saved '
                    'or answered. Ask the operator to check gateway.log.')
        runner = authority.runner
        if exc.reason == 'runtime_draining':
            event._gateway_retry_later()  # transient refusal: nothing ran, the receipt stays RETRY
            if runner._draining:
                # A restart's after-turn wait or a stop refused it before commit: the same notice the
                # in-process path gives, not a turn error that offers a /retry into the drain (#152410).
                from agent.i18n import t
                return t('gateway.busy.drain_rejected_new_work', action=runner._status_action_gerund())
        if exc.reason == 'admission_conflict' and exc.field == ADMITTED_REQUEST_CONFLICT['field']:
            event._gateway_drop("admission_conflict")
            # The provider id is already admitted with other content (a redelivery of the same message
            # resolves to its row in ``reconcile_native_retry``): the earlier message is the one that runs.
            logger.warning('Native message %s refused: its id is already admitted with other content',
                           getattr(event, 'message_id', None))
            return ALREADY_ADMITTED_REPLY
        if exc.reason != 'queue_full':
            raise
        # Nothing was committed (main's busy-queue cap): say so instead of a generic turn error.
        event._gateway_retry_later()  # transient refusal: the notice is no admission (an inline caller must RETRY)
        return QUEUE_FULL_REPLY
    finally:
        messaging_admission.reset(ingress)
    if receipt.status == 'terminal':
        return None
    # A drain already running can claim, run and settle the row before this caller resumes; one
    # that settled it already sent (or owes) the reply itself and resolves no waiter registered now.
    admissions = authority_persistence(authority).admissions
    row = admissions.get(admission_id=receipt.admission_id)
    status = 'terminal' if row is None else row.status  # None: deleted with its chat, nothing owed
    note_busy_admitted(event, receipt.admission_id, status, None if row is None else row.outcome)
    if (status not in ('terminal', 'unknown')
            and getattr(event._gateway_root_event(), '_inline_dispatch_task', None) is asyncio.current_task()):
        # An inline command a plugin rewrote into a FIFO turn: settle at the commit, no waiter —
        # the drain delivers the queued turn's reply (pending_deliveries / deliver_settled).
        return None
    # Only the delivery waiter is process-local; execution reads the committed snapshot.
    authority.native_waiters.add(receipt.admission_id)
    waiter = authority.waiters.setdefault(receipt.admission_id, asyncio.get_running_loop().create_future())
    adopters = _marker_adopters(authority)
    if getattr(event, '_turn_marker_handoff', False):
        # The adapter lifecycle that sends this reply releases the turn's crash marker only once
        # the reply is in the delivery ledger; the drain hands its marker to this event.
        adopters[receipt.admission_id] = event
    if status in ('terminal', 'unknown'):
        authority.native_waiters.discard(receipt.admission_id)
        if authority.waiters.get(receipt.admission_id) is waiter:
            del authority.waiters[receipt.admission_id]
        if adopters.get(receipt.admission_id) is event:
            del adopters[receipt.admission_id]
        return None if status == 'terminal' else await _redelivered_unknown(authority, admissions, receipt, row)
    if accepted is not None and not accepted.done():
        accepted.set_result(None)
    try:
        return await asyncio.shield(waiter)
    except AuthorityRefusal as exc:
        row = admissions.get(admission_id=receipt.admission_id)
        if row is not None and row.status == 'terminal':
            # The drain refused this head (``_refuse_head``): cancelled, not saved behind a pause.
            return (f'⚠️ Hermes did not answer this message ({exc.reason}): the conversation it was '
                    'queued for moved, so it was dropped. Send it again to continue.')
        if row is not None:
            note_busy_parked(event)  # still queued (saved): answered after the pause, not dropped
        return pause_notice(authority, receipt.ref, exc.reason)
    finally:
        if adopters.get(receipt.admission_id) is event:
            del adopters[receipt.admission_id]


def _marker_adopters(authority):
    adopters = getattr(authority, 'marker_adopters', None)
    if adopters is None:
        adopters = authority.marker_adopters = {}
    return adopters


async def _hand_over_turn_marker(authority, admission_id, event):
    """The executed turn's durable active-turn marker outlives the handler, as the in-process
    turn's does on main, and is released only once its reply is in the delivery ledger (or nothing
    is owed). A kill between the terminal commit and that ledger write then leaves a marked turn
    whose persisted reply the next unclean boot ledgers and sends once, without new inference,
    instead of a settled answer nobody owes. The waiting adapter lifecycle adopts it; a recovered
    no-waiter reply keeps it until ``deliver_settled``; any other turn releases it here.

    The adopter also takes the turn's run generation: it runs this turn's post-delivery callbacks
    after its send, and the executed ``event`` is a restored copy, never the adopter itself."""
    adopter = _marker_adopters(authority).get(admission_id)
    if adopter is not None:
        _move_marker(event, adopter)
        adopter._hermes_run_generation = getattr(event, '_hermes_run_generation', None)
        _hand_back_delivery_choice(event, adopter)
        return
    if admission_id in authority.pending_deliveries:
        # Released by ``deliver_settled``, also when settlement failed and dropped the delivery.
        _held_markers(authority)[admission_id] = event
        return
    await _release_turn_marker(authority, event)


def _hand_back_delivery_choice(event, adopter):
    """The turn decided how its reply goes out on the restored copy it ran (a Grok Voice hand-off
    the voice model already spoke: ``run_turn_persistence``); the waiting adapter sends from its
    own event, so that choice moves to it, or the answer posts to the text channel as well."""
    if event.voice_reply_consumed:
        adopter.voice_reply_consumed = True
        adopter.voice_text_mirror = event.voice_text_mirror


def _move_marker(source, target):
    for name in TURN_MARKER_ATTRS:
        if hasattr(source, name):
            setattr(target, name, getattr(source, name))
            delattr(source, name)


def _held_markers(authority):
    held = getattr(authority, 'held_turn_markers', None)
    if held is None:
        held = authority.held_turn_markers = {}
    return held


def _registry(authority, name):
    found = getattr(authority, name, None)
    if found is None:
        found = {}
        setattr(authority, name, found)
    return found


def waiter_replies(authority):
    """admission -> the reply a live native waiter is about to send, kept only until the drain
    settles the turn, so a turn fenced ``unknown`` can still owe it to the chat."""
    return _registry(authority, 'waiter_replies')


def retain_unsettled_delivery(authority, admission_id):
    """Settlement could not commit and the turn is fenced ``unknown``, but this owner keeps its
    captured answer for Discard (``resolve_unknown``). The reply stays owed to its destination,
    and so does the turn's crash marker: the live waiter is released with a pause notice, so the
    marker is taken back from it. Restart while unknown clears the marker (no answer is owed,
    ``release_unknown_turn_markers``); a Discard that commits the captured answer makes it owed,
    sent once by ``deliver_resolved`` or, after a kill before that send, by the boot ledger."""
    delivery = waiter_replies(authority).pop(admission_id, None)
    if delivery is not None:
        adopter = _marker_adopters(authority).get(admission_id)
        if adopter is not None:
            _move_marker(adopter, delivery[1])
            _held_markers(authority)[admission_id] = delivery[1]
    else:
        delivery = authority.pending_deliveries.pop(admission_id, None)
    if delivery is not None:
        _registry(authority, 'unsettled_deliveries')[admission_id] = delivery


async def deliver_resolved(authority, admission_id, *, owed):
    """After a Discard committed: send the retained reply when its captured answer committed with
    the resolution (``owed``), else release its marker and drop it. Popped first, so a repeated
    resolution never sends twice; a turn the drain still owns is delivered by the drain."""
    delivery = _registry(authority, 'unsettled_deliveries').pop(admission_id, None)
    if delivery is None:
        return
    if owed:
        authority.pending_deliveries[admission_id] = delivery
    await deliver_settled(authority, admission_id)


def _take_post_delivery(authority, admission_id, event, route):
    """Move the turn's post-delivery slot off its adapter onto this admission, with the turn's event
    for its per-row scope (``_adapter_turn``). A native waiter (the messaging adapter task that sends
    the reply) runs it after its own send instead. A runner or adapter without the seam (a webhook
    sink, a bare test double) holds none."""
    resolve = getattr(authority.runner, '_adapter_for_source', None)
    native = admission_id in authority.native_waiters
    adapter = resolve(event.source) if resolve and event.source and not native else None
    slots = getattr(adapter, '_post_delivery_callbacks', None)
    entry = slots.pop(route, None) if slots is not None else None
    if entry is not None:
        _registry(authority, 'post_delivery')[admission_id] = (slots, route, entry, adapter, event)


def _hand_back_post_delivery(authority, admission_id):
    """A native waiter registered after the turn started: its adapter task sends the reply and then
    runs the slot, which goes back unless a newer turn's already took it."""
    taken = _registry(authority, 'post_delivery').pop(admission_id, None)
    if taken is not None:
        slots, route, entry = taken[:3]
        slots.setdefault(route, entry)


async def fire_post_delivery(authority, admission_id):
    """Run a settled turn's post-delivery callbacks (background-review release, temp-bubble cleanup,
    a deferred /goal or /loop verdict) after its reply was sent, as ``_process_message_background``
    does after a messaging reply. Never run, they also pinned the whole turn (its agent, history
    and result) in the adapter's slot until restart."""
    if admission_id in authority.native_waiters:
        _hand_back_post_delivery(authority, admission_id)
        return
    taken = _registry(authority, 'post_delivery').pop(admission_id, None)
    if taken is None:
        return
    from gateway.platforms.base import _POST_DELIVERY_CALLBACK_TIMEOUT_SECONDS, _split_post_delivery_entry
    from gateway.platforms.base_post_delivery import run_post_delivery_callback
    _slots, _route, entry, adapter, event = taken
    callback = _split_post_delivery_entry(entry)[1]
    # Off-turn: the owning profile's scope, and the row's own adapter scope, never the drain's.
    with await _execution_scope(authority, None), _adapter_turn(adapter, event):
        await run_post_delivery_callback(callback, _POST_DELIVERY_CALLBACK_TIMEOUT_SECONDS)


async def _release_turn_marker(authority, event):
    if getattr(event, '_gateway_active_turn_token', None):
        await authority.runner._clear_durable_active_turn(event)


# A pause only the user can lift (/discard, /reset) is repeated on a later message once this
# long has passed, so a chat that looks dead says why again (#147820). Transient pauses lift
# on their own and stay once per episode.
_PAUSE_RENOTIFY_INTERVAL_SECONDS = 900.0
_TRANSIENT_PAUSE_REASONS = frozenset({'runtime_draining', 'session_busy'})


async def _redelivered_unknown(authority, admissions, receipt, row):
    """A redelivered message whose own turn was lost (e.g. before startup recovery reached it): a chat
    message settles here, exactly once, and the settlement tells the chat. Only a turn that keeps the
    pause (held, or batched with a Desktop/TUI/API row) is answered with the pause, after re-reading
    the exact admission and generation: a concurrent drain or recovery may have settled it since (and
    told the chat itself), so it pauses only while it is still that same unknown execution."""
    from gateway.session_unattended_unknown import settle_unattended_unknown
    if await settle_unattended_unknown(authority, receipt.ref):
        return None
    now = admissions.get(admission_id=receipt.admission_id)
    if now is None or now.status != 'unknown' or now.generation != row.generation:
        return None
    return pause_notice(authority, receipt.ref, 'unknown_execution')


def pause_notice(authority, ref, reason):
    """The committed input stays queued behind a paused FIFO (a turn lost across an owner
    restart, or a head the preflight refused). Tell the platform user through the ordinary
    reply path: once per episode for a transient pause, else again on a later message every
    ``_PAUSE_RENOTIFY_INTERVAL_SECONDS``; messages in between are admitted silently."""
    live = authority.sessions[ref.session_id]
    now = time.monotonic()
    if live.pause_notified and (reason in _TRANSIENT_PAUSE_REASONS
                                or now - live.pause_notified_at < _PAUSE_RENOTIFY_INTERVAL_SECONDS):
        return None
    live.pause_notified_at = now
    if reason == 'runtime_draining':
        # Transient: the row runs when the restarted owner drains it, so /reset would be wrong advice.
        return '⏳ Hermes is restarting — your message is saved and will be answered when it is back.'
    if reason == 'session_busy':
        # Transient: queued behind work already running on this conversation (a worker execution).
        return '⏳ Your message is saved and will be answered when the work running in this conversation finishes.'
    if reason == 'unknown_execution':
        # GW-10: the way out is in this chat. /discard acknowledges the lost turn (never replayed)
        # through the same fenced resolve_unknown as Desktop/TUI, and the saved messages then run.
        # Slack registers no native /discard (its slash cap): the umbrella `/hermes discard` reaches it.
        slack = getattr(getattr(live.source, 'platform', None), 'value', None) == 'slack'
        discard = '/hermes discard' if slack else '/discard'
        return ('⏸️ This conversation is paused: a previous turn did not finish when Hermes restarted, '
                f'and only you know whether to send it again. Your message is saved. Send {discard} to drop '
                'the lost turn and continue (it is not re-run), or /reset to start a fresh conversation.')
    cause = f'a queued message could not be re-authorized ({reason})'
    return (f'⏸️ This conversation is paused: {cause}. Your message is saved but will not be answered here. '
            'Send /reset to start a fresh conversation, or ask the operator to resume this one.')


def row_turn_author(policy, row):
    """Who wrote the admitted input, for memory attribution only: the producer's stamp when it
    left one, else the forwarded peer bound into the session policy; never grants anything."""
    payload = row['payload']
    for key in ('local_automation_v1', 'api_turn_v1', 'cli_turn_v1'):
        author = (payload.get(key) or {}).get('turn_author')
        if author is not None:
            return author
    from gateway.session_a2a import forward_author
    return forward_author(policy)


async def execute_admission(authority, ref, row):
    busy_turn_started(row['admission_id'])
    for sibling in row.get('batch_ids', ()):
        busy_turn_started(sibling)
    # The admission's latency trace covers every path below (no-viewer, cron, managed included) and
    # leaves the drain task's context when the row ends, however it ends.
    with claimed_turn_trace(row['admission_id'], ref.session_id):
        return await _execute_claimed(authority, ref, row)


def _private_lane_gone(authority, row):
    """End a private command nobody can be answered privately any more: not run, and nothing sent."""
    text = ('This command was not run: its answer was meant for one person only, and Hermes restarted and can no '
            'longer reach them privately. Send it again.')
    authority.pending_results[row['admission_id']] = {
        'result': {'final_response': text, 'messages': [], 'failed': True, 'completed': False, 'error': text},
        'usage': {}}
    return text


async def _execute_claimed(authority, ref, row):
    raw = authority.take_admission_raw(row['admission_id'])  # every path below ends the row
    from gateway.session_completion_notes import note_if_unviewed
    noted = await note_if_unviewed(authority, ref, row)  # #134889 LC-7: no viewer, no turn
    if noted is not None:
        return noted
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
    if policy is not None and policy.source == 'cron':
        from gateway.session_cron import execute
        return await execute(authority, ref, row, policy)
    local_policy = policy
    from gateway.session_managed_worker import managed_policy, admit_managed
    policy = managed_policy(authority, ref)
    if policy is not None:
        return await admit_managed(authority, ref, row, policy)
    live = authority.sessions[ref.session_id]
    # The key the turn registers its post-delivery slot under; a rebind mid-turn must not move the take.
    route = live.route
    native = row['admission_id'] in authority.native_waiters
    authority.native_waiters.discard(row['admission_id'])
    if 'native_text_v1' in row['payload']:
        event = restore_native(row['payload'], authority.runner)
    else:
        from gateway.session_ingress_media import restore_attachments
        event = MessageEvent(text=row['payload']['text'], source=live.source,
                             message_id=row['admission_id'], **restore_attachments(row['payload']))
        if 'local_automation_v1' in row['payload']:
            from gateway.session_automation import restore_local_automation
            event = restore_local_automation(authority, ref, row)
    # The claim passed the admission gate, which refuses once a drain begins: a wake claimed here was
    # receipted before any drain and is never re-sent, so a drain starting now runs it rather than
    # answering it with the drain notice and settling it completed unrun (#138123, authority route).
    event._admitted_before_drain = event.internal is True
    # Only an adapter task awaiting a native waiter drains the adapter's pending slot after this turn;
    # a relay or restart-recovered row has none, so nothing may be parked there for it (#137565).
    event._adapter_drains_after = native
    event._admission_raw = raw  # its own owner (or none) for its turn and its no-waiter reply
    if raw is None and not bind_later_lane(
            authority.runner._adapter_for_source(event.source), row['payload'], event) and not native:
        return _private_lane_gone(authority, row)
    event._admission_id = row['admission_id']
    if event.internal and 'gateway_session_id' in event.metadata:
        # Main's ownership proof (802fd5782f3): the session the pre-claim check just validated, so the
        # turn's resolver never re-reads (and on a transient failure drops) an admitted completion.
        event.metadata['gateway_proven_session_id'] = (
            authority.physical_target(ref) if 'native_text_v1' in row['payload'] else event.metadata['gateway_session_id'])
    provenance = row['payload'].get('native_text_v1', {}).get('provenance')
    home = None
    if provenance is not None:
        from gateway.session_ingress_context import restore_provenance
        home = restore_provenance(authority.runner, event.source, provenance)
    from gateway.config import Platform
    from gateway.session_api_turn import api_execution, prepare_api_execution
    from gateway.session_results import execution_result
    is_api = live.source.platform == Platform.API_SERVER
    event._drain_claim = (authority, ref, row)  # for that drain gate (gateway/session_claim_return.py)
    if not (event.internal or is_api or live.source.platform == Platform.LOCAL):
        # The claim on a chat route (native or a viewer's submit): a /new before the turn resolves
        # its session must not move it onto the fresh conversation (main's /new cancelled its task).
        event._claimed_owner = (ref.session_id, row['generation'])
    author = event.metadata.get('turn_author')
    author_token = admission_author.set(author if author is not None else row_turn_author(local_policy, row))
    from gateway.session_operator import is_viewer_input
    viewer_token = viewer_turn.set(live if is_viewer_input(row) else None)
    live_token = admitted_live.set(live)
    # Capture human text before the handler adds turn context. A mixed claim has a separate
    # human-only projection, even if its first receipt belonged to a process completion.
    payload = row['payload']
    if (admission_author.get() is None and not payload.get('unattended') and 'kanban_card_v1' not in payload
            and (is_viewer_input(row) or 'native_text_v1' in payload)):
        from gateway.session_queue_batch import claimed_goal_reply
        event._goal_reply = claimed_goal_reply(row)
    else:
        event._goal_reply = ()
    api_token = api_execution.set(None)
    captured = {}
    result_token = execution_result.set(captured)
    token = executing_admission.set(True)
    claim_token = claimed_execution.set((authority, ref.session_id, row['generation'], []))
    # This drain, not the handler's unwind, releases the turn's crash marker (see below).
    event._turn_marker_handoff = True
    handed = False
    try:
        async with _admission_scope(authority, ref, home, row, event, captured):
            if is_api:
                # Committed media resolves under the owning profile's home, like admission did.
                prepared = prepare_api_execution(authority, ref, row['payload'])
                api_execution.set(prepared)
                if isinstance(event.text, list):
                    # The durable transcript keeps the committed media references (the same
                    # ``[Image attached ...]`` hints native transports persist), not only the caption.
                    event.text = '\n'.join(part['text'] for part in prepared['content'] if part.get('type') == 'text')
                event.allow_gateway_control = False
                event.internal = True  # trust comes from the private binding and preclaim, never client JSON
                # Trusted execution, but the caller's own prompt: its row paints as the caller's words,
                # unless gateway.wake admitted it (display only; it grants nothing).
                from session_rules.display_kinds import NOTICE_PRESENTATION, PRESENTATION_KEY, USER_PRESENTATION
                wake = row['payload'].get('api_turn_v1', {}).get('wake')
                event.metadata = {**(event.metadata or {}),
                                  PRESENTATION_KEY: NOTICE_PRESENTATION if wake else USER_PRESENTATION}
            adapter = authority.runner._adapter_for_source(event.source)
            await busy_notices_sent(adapter, route)
            with _adapter_turn(adapter, event), \
                    _wait_evidence(authority, ref, row, live.source, event):
                response = await authority.runner._handle_message(event)
            result = captured.get('terminal_result', captured.get('result'))
            if result is None:
                # No TurnRunner result means the handler answered without executing the turn.
                # A turn that never ran because it failed (agent initialization raised, history
                # unreadable) recorded its own failure via ``record_unexecuted_failure`` on every
                # surface; any other reply here is a deliberate notice. An API caller asked for
                # work, so its receipt is a failure either way, never a completed apology; so did
                # a finite (``chat -q`` / ``-z``) prompt, whose exit code is the only verdict a
                # script reads, unless the prompt was a command and the reply is its answer.
                result = {'final_response': response or '', 'messages': []}
                if is_api or (row['payload'].get('finite') is True and not event.get_command()):
                    result = {'final_response': '', 'messages': [], 'failed': True, 'completed': False,
                              'error': response or 'The admitted turn failed.'}
            # The drain commits this under the stream lock so no viewer reads `terminal`
            # before the completion event exists in the replay ring.
            authority.pending_results[row['admission_id']] = {
                'result': result, 'usage': captured.get('usage', {}),
                **({'session_usage': captured['session_usage']} if 'session_usage' in captured else {})}
            from hermes_cli.provider_auth_monitor import notify_failed_turn_result
            notify_failed_turn_result(result)
            if not is_api and response:
                adapter = authority.runner._adapter_for_source(event.source)
                if adapter is not None:
                    # A recovered turn with no live delivery waiter: the drain sends this only after
                    # it commits the terminal outcome (deliver_settled), so a failed settlement never
                    # leaves an externally answered admission started -> unknown. A live waiter
                    # sends its own; the record only outlives a settlement fenced unknown.
                    delivery = (adapter, event, live.route, response, home)
                    if native:
                        waiter_replies(authority)[row['admission_id']] = delivery
                    else:
                        authority.pending_deliveries[row['admission_id']] = delivery
            handed = True
            await _hand_over_turn_marker(authority, row['admission_id'], event)
            return response
    finally:
        if not native:
            # No adapter task awaits this turn to run its post-delivery callbacks: the drain runs them
            # once the turn settled and its reply went out (``fire_post_delivery``).
            _take_post_delivery(authority, row['admission_id'], event, route)
        if not handed:
            await _release_turn_marker(authority, event)
        claimed_execution.reset(claim_token)
        executing_admission.reset(token)
        execution_result.reset(result_token)
        api_execution.reset(api_token)
        admission_author.reset(author_token)
        viewer_turn.reset(viewer_token)
        admitted_live.reset(live_token)


def _wait_evidence(authority, ref, row, source, event):
    """Bind the claim's network-wait evidence sink (``agent/turn_wait_evidence.py``) for its turn.

    Bound only for a native foreground Telegram message. Every other row (API, internal,
    automation, a restart-recovered row with no native envelope) binds nothing, so its wait stays
    unrecorded rather than misattributed. The sink writes under this claim's exact owner epoch and
    generation and answers only for the turn's own top-level agent on this conversation's lineage:
    the variable reaches subagent threads and detached forks too (``copy_context``; a background
    review or plugin fork keeps the platform, session id and depth 0, so ``_turn_origin`` marks it),
    and ``bind_turn`` binds nothing on a single-profile gateway, so neither ambient scope nor a global
    current session decides it."""
    from gateway.config import Platform
    if (source.platform != Platform.TELEGRAM or 'native_text_v1' not in row['payload'] or event.internal
            or not isinstance(row.get('generation'), int)):
        return nullcontext()
    from contextlib import contextmanager
    from agent.turn_wait_evidence import WaitBinding, admission_wait
    store = authority_persistence(authority)
    epoch, admission_id, generation, owner = authority.epoch, row['admission_id'], row['generation'], ref.session_id

    def owns(agent):
        return (getattr(agent, 'platform', None) == Platform.TELEGRAM.value
                and not getattr(agent, '_turn_origin', None)
                and not int(getattr(agent, '_delegate_depth', 0) or 0)
                and authority.logical_owner(getattr(agent, 'session_id', None)) == owner)

    binding = WaitBinding(
        owns=owns,
        record=lambda first, deadline: store.admissions.record_wait(
            epoch=epoch, admission_id=admission_id, generation=generation, first_observed_at=first,
            deadline_at=deadline),
        clear=lambda: store.admissions.clear_wait(epoch=epoch, admission_id=admission_id, generation=generation))

    @contextmanager
    def bound():
        token = admission_wait.set(binding)
        try:
            yield
        finally:
            admission_wait.reset(token)
    return bound()


def _adapter_turn(adapter, event):
    """The adapter's optional per-row scope (``claim_admission_turn``): one drain task runs every row
    of its session, so per-turn adapter state (Slack's slash reply lane) is bound per row, for its turn
    and its no-waiter reply, from the admitting event's ``raw_message`` published in the admission's
    write (None for any other row, e.g. one recovered after a restart), never inherited from the
    input whose admission started the drain."""
    claim = getattr(type(adapter), 'claim_admission_turn', None)
    return claim(adapter, event, event._admission_raw) if callable(claim) else nullcontext()


def _launch_body_if_launch_owner(authority):
    """A standalone owner's turn binds nothing, but the launch profile's is marked at entry: a second
    profile switching this gateway to multiplexing mid-turn must not fail its later credential reads
    closed. Any other owner (a hosted named profile) stays unmarked, never reading the launch env."""
    from pathlib import Path
    owner = Path(str(authority.profile_id))
    if not owner.is_absolute() or not is_process_home(owner):
        return nullcontext()
    from tui_gateway.launch_profile_policy import launch_body
    return launch_body()


@asynccontextmanager
async def _admission_scope(authority, ref, home, row, event, captured):
    """The execution scope, inside the adapter lifecycle the executor owns for a producer-admitted
    turn (``session_producer_lifecycle``; a no-op for every other admission)."""
    from agent.runtime_scope import bind_turn, claim_fence
    from agent.reply_delivery import reply_admission
    async with producer_turn(authority, row, event, captured):
        with await _execution_scope(authority, home), bind_turn(ref.session_id, row['admission_id'], claim_fence(row)):
            token = reply_admission.set(row['admission_id'])
            try:
                yield
            finally:
                reply_admission.reset(token)


async def _execution_scope(authority, home):
    """Under multiplex, owner-side execution runs under the OWNING profile's home (agent build,
    config, secrets, state.db), never the launch profile's ambient scope; native provenance
    (``home``) refines it. A single-profile gateway keeps its ambient scope byte-for-byte.
    Secret sources (external CLIs) hydrate off the loop, as main's per-message scope does (#99519)."""
    multiplex = getattr(getattr(authority.runner, 'config', None), 'multiplex_profiles', False)
    if home is None and not multiplex:
        return _launch_body_if_launch_owner(authority)
    from gateway.run import _load_profile_secret_scope, _profile_runtime_scope

    def load():
        from pathlib import Path
        from agent.prepared_scopes import scope_generation
        from gateway.run_profile_scope import prepare_profile_runtime_scope
        scope_home = home
        if scope_home is None:  # owner_scope's home; symbolic test ids keep the ambient scope
            owner = Path(str(authority.profile_id))
            scope_home = owner if owner.is_absolute() and owner.is_dir() else None
        if scope_home is None:
            return None, None, (0, 0)
        generation = scope_generation()
        return scope_home, prepare_profile_runtime_scope(scope_home, _load_profile_secret_scope,
                                                         _profile_runtime_scope), generation

    scope_home, prepared, generation = await asyncio.to_thread(load)
    if scope_home is None:
        return nullcontext()
    # The terminal policy is prepared here too, and recorded for the body: the turn re-enters this
    # home from synchronous helpers on the loop (``_run_agent``), which then read no file (#153063).
    from contextlib import contextmanager
    from agent.prepared_scopes import remember_prepared

    @contextmanager
    def bound():
        with _profile_runtime_scope(scope_home, prepared[0], prepared_terminal_scope=prepared[1]), \
                remember_prepared(scope_home, prepared, generation):
            yield
    return bound()


async def deliver_settled(authority, admission_id):
    """Send a recovered no-waiter turn's reply after its terminal outcome committed. A send
    failure cannot rewrite that outcome; it is logged, and inference never runs again."""
    held = _held_markers(authority).pop(admission_id, None)
    delivery = authority.pending_deliveries.get(admission_id)
    if delivery is not None and admission_id in authority.native_waiters:
        # ``admit_message`` registered its delivery waiter after this turn started: the drain
        # hands that waiter the reply and its adapter lifecycle sends it, so this send is not owed.
        authority.native_waiters.discard(admission_id)
        _hand_back_post_delivery(authority, admission_id)
        authority.pending_deliveries.pop(admission_id)
        adopter = _marker_adopters(authority).get(admission_id)
        if adopter is not None:
            _hand_back_delivery_choice(delivery[1], adopter)
        if held is not None and adopter is not None:
            _move_marker(held, adopter)
            adopter._hermes_run_generation = getattr(held, '_hermes_run_generation', None)
            held = None
        delivery = None
    if delivery is None:
        if held is not None:
            # Fenced unknown: no answer is owed, so no later boot may deliver one either.
            await _release_turn_marker(authority, held)
        # Settled with nothing (left) to send: its reply streamed, or it had none.
        await close_settled_turn(authority, admission_id)
        return
    adapter, event, session_key, response, home = delivery
    delivered = False
    try:
        with await _execution_scope(authority, home), _adapter_turn(adapter, event):
            delivered = await deliver_response(adapter, event, session_key, response)
    except Exception:
        logger.exception('Delivery of settled admission %s failed', admission_id)
    finally:
        # Held until the send returns: an empty map means every settled reply was handed over.
        authority.pending_deliveries.pop(admission_id, None)
        # The ledgered send already released the marker; an empty or failed send owes no more.
        await _release_turn_marker(authority, event)
        await close_producer_turn(
            authority, admission_id, ProcessingOutcome.SUCCESS if delivered else ProcessingOutcome.FAILURE)


async def deliver_response(adapter, event, session_key, response):
    """Send a turn's reply; whether it was delivered (``_process_message_background``'s verdict:
    nothing to send, or at least one send that succeeded)."""
    from gateway.platforms.base import _thread_metadata_for_event, _mark_notify_metadata
    from gateway.profile_scope_prefetch import prefetched_delivery_scopes
    text, ttl = adapter._unwrap_ephemeral(response)
    if not text:
        return True
    # A Grok Voice hand-off the voice model already spoke: its text stays out of the channel unless
    # mirrored, attachments still go (``_process_message_background``'s rule).
    voice_only = event.voice_reply_consumed and not event.voice_text_mirror
    results = []
    async with prefetched_delivery_scopes(adapter, event), AsyncExitStack() as cleanup:
        extracted = await adapter._extract_response_content(text, event, session_key, is_ephemeral_response=ttl > 0, cleanup=cleanup)
        metadata = _mark_notify_metadata(_thread_metadata_for_event(event))
        if extracted.text_content and not voice_only:
            await adapter._send_final_text(event, session_key, extracted.text_content,
                                           metadata, ttl > 0, ttl, results.append)
        await adapter._deliver_attachments(event, extracted, metadata, anything_sent=bool(results) or voice_only,
                                           record_delivery=results.append)
    if voice_only and not results:
        return True  # the voice delivered it
    return any(getattr(result, 'success', False) for result in results if result is not None)


async def _run_own_post_delivery(adapter, session_key, event):
    """A busy follow-up's observer is its turn's native waiter (``admit_message``), so the drain leaves
    the turn's post-delivery slot (temp-bubble cleanup, background-review release, a deferred /goal
    notice) on the adapter for it (``_take_post_delivery``): run it after the send, as
    ``_process_message_background`` does. Only by the turn's own generation: this task holds no
    session guard, and an unowned pop could run the callbacks of a turn another task still delivers."""
    from gateway.platforms.base import _POST_DELIVERY_CALLBACK_TIMEOUT_SECONDS
    from gateway.platforms.base_post_delivery import run_post_delivery_callback, turn_run_generation
    generation, pop = turn_run_generation(event), getattr(adapter, 'pop_post_delivery_callback', None)
    if generation is not None and callable(pop):
        await run_post_delivery_callback(
            pop(session_key, generation=generation), _POST_DELIVERY_CALLBACK_TIMEOUT_SECONDS)


async def dispatch_shared_busy(adapter, event, session_key, *, durable=False):
    """Serial receive loops (IRC, Signal) await this before reading their next frame, so return
    once the follow-up is committed to the FIFO, or queued behind an earlier input of its chat still
    capturing (its position is then fixed; acceptance still waits for the commit); a tracked
    observer delivers its one reply. *durable*: return only once the row is committed (or the input
    was refused, fenced or answered), never on the earlier position release: a busy burst's commit
    task, which a command barrier (``/restart`` closing admission) waits on. Otherwise an input
    released before its commit is held until it commits or its handler ends, and a serial reader's
    next command waits for that too (``burst_gate``): a non-burst busy input (a second video, a voice
    note, text outside queue mode) has no burst commit task to wait on."""
    # No adapter task brackets this turn either: the executor opens its processing lifecycle once
    # the row starts executing, as for a producer's (``producer_turn``), and ``observe`` closes it
    # by its own send's result.
    event._producer_delivery = event._busy_observed = True
    delivery_event = replace(event, source=replace_source(event.source))
    accepted = asyncio.get_running_loop().create_future()
    committed = asyncio.get_running_loop().create_future()

    async def observe():
        # Like the first message's lifecycle, this sender adopts the turn's crash marker and
        # releases it only once the reply is ledgered (the marker moves onto ``event``).
        event._turn_marker_handoff = getattr(adapter, 'gateway_runner', None) is not None
        delivered = False
        try:
            response = await adapter._message_handler(event)
            if _serial(adapter) is True:
                # Answered without a queued turn (a drain or refusal notice): nothing is left to commit, and
                # the reader must be free to read this send's confirmation (``send_beside_reader``).
                for settled in (accepted, committed):
                    settled.done() or settled.set_result(None)
            # The ledgered send releases the marker off the event it sends, and sends by the
            # delivery choice the turn handed back to ``event`` (a spoken hand-off stays voice-only).
            _move_marker(event, delivery_event)
            delivery_event._turn_marker_handoff = event._turn_marker_handoff
            _hand_back_delivery_choice(event, delivery_event)
            delivered = await deliver_response(adapter, delivery_event, session_key, response)
        except Exception as exc:
            if not accepted.done():
                raise  # nothing was queued: the receive loop sees the failure as before
            logger.error('[%s] Queued busy follow-up failed: %s', adapter.name, exc, exc_info=True)
            await adapter._notify_turn_error(delivery_event, exc)
        finally:
            settle_busy_arrival(event)
            await close_observed_turn(event, delivered)
            # Clears the marker if no ledgered send did, then wakes the drain's bounded wait,
            # which listens on the adopter (``event``).
            await adapter._release_turn_marker(delivery_event)
            await adapter._release_turn_marker(event)
            await _run_own_post_delivery(adapter, session_key, event)

    token, commit_token = busy_acceptance.set(accepted), busy_commit.set(committed)
    try:
        # A different sender can flush a held burst. The observer delivers the held
        # input's reply outside the drain, so inherit that input's adapter scope.
        delivery_event._admission_raw = event.raw_message
        with _adapter_turn(adapter, delivery_event):
            task = asyncio.create_task(observe())
    finally:
        busy_acceptance.reset(token)
        busy_commit.reset(commit_token)
    adapter._background_tasks.add(task)
    task.add_done_callback(adapter._background_tasks.discard)
    try:
        await asyncio.wait({accepted, task}, return_when=asyncio.FIRST_COMPLETED)
        if durable and not task.done():
            await asyncio.wait({committed, task}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        if not accepted.done():
            task.cancel()  # cancelled before commit: the input was never ACKed
        raise
    if task.done():
        task.result()  # refused, consumed or answered inline before any durable acceptance
    elif not committed.done():
        _hold_until_committed(adapter, committed, task)


def _hold_until_committed(adapter, committed, task):
    """Released before its commit: the reader reads on, but this input is not durable yet. A serial
    reader's next command waits for its commit or its handler's end (``burst_gate``), so /restart never
    closes admission, and /new never cancels the chat's rows, before it lands."""
    settled = asyncio.get_running_loop().create_future()

    def settle(_):
        if not settled.done():
            settled.set_result(None)
    committed.add_done_callback(settle)
    task.add_done_callback(settle)
    held = adapter.__dict__.setdefault('_uncommitted_inputs', set())
    held.add(settled)
    settled.add_done_callback(held.discard)
