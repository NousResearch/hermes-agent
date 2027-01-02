"""Trusted producer admission; not a client-selectable internal input flag.

Reuse the private native route envelope and FIFO, retaining nonhuman turn semantics.
A producer ACK means committed input, not successful inference or outbound delivery.
"""
import asyncio
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
import re

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway import session_queue_hold
from gateway.session_contract import SessionRef
from gateway.session_persistence import authority_persistence
from gateway.session_private_reply import mark_private_result, result_asker
from persistence.authority.admissions import AdmissionHold, GateRefusal
from persistence.core.errors import AuthorityRefusal
from session_rules.automation import automation_descriptor as _descriptor, encode_completion_identity

logger = logging.getLogger(__name__)


@dataclass
class AdmissionReplay:
    """A producer's created-versus-existing outcome (``admit_route_wake(..., request_id=...)``), stamped
    inside the admission's own write as ``TranscriptRewrite.applied`` is: None until the write ran, True
    when this call queued the row, False when an exact earlier admission already had. The idempotency
    receipt a plugin card reports comes from here, never from a read before the admission.

    ``existing_only``: the admission may only answer with a row an earlier admission of this identity
    committed. The store decides that inside its one write, on the conversation the wake resolves to
    there: an exact replay returns the row, another digest is ``admission_conflict``, and no row is
    refused as the gate ``_EXISTING_ONLY`` (``not_found``) at the point a new row would be written,
    so such a wake never queues its text anywhere."""
    created: bool | None = None
    existing_only: bool = False


_EXISTING_ONLY = GateRefusal('not_found', field='request_id', detail='no admission of this identity exists to replay')


def producer_identity(runner, event):
    identity = runner._completion_delivery_identity(event)
    if identity is None:
        raise AuthorityRefusal('invalid_params')
    return encode_completion_identity(identity)


def completion_admission(runner, event, *, route=None):
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is None:
        return None
    from gateway.session_detached import route_entry
    entry = route_entry(authority, str(route or event.get('session_key') or ''))
    if entry is None:
        return None
    row = authority_persistence(authority).admissions.admitting(
        session_id=_route_owner(authority, entry), identity=producer_identity(runner, event))
    if row is None:
        return None
    from gateway.session_authority import admission_row
    return admission_row(row)


async def committed_completion(runner, event, **route):
    """``completion_admission`` on a worker thread: it resolves the route through the store and searches the
    owner's producer admissions, which on a cold disk takes as long as the disk does. The profile scope is
    context-local and rides the hop, as for the tick's own lookup (``_process_completed``)."""
    return await asyncio.to_thread(completion_admission, runner, event, **route)


async def deliver_heartbeat(runner, event):
    """Prepare, format and admit one liveness tick as one critical section with a completion's
    admit-and-withdraw (``admit_process_notice``): a completion that lands while this tick is on its
    way in withdraws it once it is in, and a tick checked after it sees it. True when admitted, None
    to drop it, False to requeue the original event."""
    from gateway.run import _format_gateway_process_notification
    from gateway.session_detached import follow_detached_pin
    async with _heartbeat_lock(runner):
        for _attempt in range(2):
            try:
                prepared = await prepare_heartbeat(runner, await follow_detached_pin(runner, event))
            except Exception:
                # One tick's failure must not drop the rest of the drained events.
                logger.exception("Heartbeat preparation error; the tick is requeued")
                return False
            text = prepared and _format_gateway_process_notification(prepared)
            if not text:
                return None
            try:
                delivered = await runner._inject_watch_notification(text, prepared)
            except Exception:
                logger.exception("Watch notification injection error")
                return False
            if delivered is False and prepared is not event:
                event['_refusal_permanent'] = prepared.get('_refusal_permanent')  # the drain requeues the original
            if delivered is not False or not _replaced_tick_claimed(runner, prepared):
                return delivered
            # The tick it replaced started first and runs with its own output: admit this one alone.
        return False


def _replaced_tick_claimed(runner, prepared):
    from gateway.session_authorities import active_authority
    replaced = prepared.get('_replaces')
    authority = active_authority(runner) if replaced else None
    row = authority and authority_persistence(authority).admissions.get(admission_id=replaced)
    return bool(row) and row.status != 'queued'


async def admit_process_notice(runner, authority, adapter, event, evt):
    """Admit a process notice. A completion and the withdrawal of its process's waiting ticks hold
    the heartbeat lock together; a tick already holds it (``deliver_heartbeat``)."""
    identity = producer_identity(runner, evt)
    if evt.get('type') == 'heartbeat':
        # The tick's raw output rides its stored admission: a later tick folds from the ledger.
        event.metadata['heartbeat_tick'] = {'output': str(evt.get('output') or ''),
                                            'omitted': int(evt.get('omitted') or 0)}
        if evt.get('_replaces'):
            return await authority.admit_automation(adapter, event, identity, replaces=evt['_replaces'])
    if evt.get('type') != 'completion':
        return await authority.admit_automation(adapter, event, identity)
    async with _heartbeat_lock(runner):
        receipt = await _admit_folded_completion(authority, adapter, event, evt, identity)
        await withdraw_process_ticks(runner, evt)
        return receipt


async def _admit_folded_completion(authority, adapter, event, evt, identity):
    """A completion landing behind another completion still waiting at the FIFO tail joins it, so a
    busy session runs ONE turn for every result that piled up instead of one turn each. The waiting
    row is cancelled in this admission's own transaction (``replaces``); when it was claimed first,
    this completion queues alone."""
    import asyncio
    waiting = await asyncio.to_thread(_waiting_completion, authority, evt, event)
    if waiting is not None:
        unfolded = event.text, dict(event.metadata)
        _fold_completion(event, waiting, identity)
        try:
            return await authority.admit_automation(adapter, event, identity, replaces=waiting['admission_id'],
                                                    fold=waiting['_skip'])
        except AuthorityRefusal as exc:
            if exc.reason != 'stale_generation':
                raise
            event.text, event.metadata = unfolded
    return await authority.admit_automation(adapter, event, identity)


def _waiting_completion(authority, evt, event):
    """The route's own completion row that is the LAST queued input of the session, or None. Only the
    tail folds: a completion never jumps ahead of, or behind, a prompt queued after it. The finishing
    process's own queued liveness ticks do not count as the tail: this completion withdraws them
    (``withdraw_process_ticks``); their admission ids ride the row as ``_skip`` for the write guard."""
    from gateway.session_detached import route_entry
    entry = route_entry(authority, str(evt.get('session_key') or ''))
    if entry is None:
        return None
    from gateway.session_authority import admission_row
    queued = [row for row in authority_persistence(authority).admissions.list(session_id=_route_owner(authority, entry))
              if row.status == 'queued']
    process = str(evt.get('session_id') or '')
    skip = []
    while queued and _queued_tick(queued[-1], process, entry.session_key):
        skip.append(queued.pop().admission_id)
    tail = queued[-1] if queued else None
    if tail is None or tail.principal_id != 'automation:' + entry.session_key:
        return None
    if [identity[0] for identity in _identities([tail.request_id])] != ['completion']:
        return None
    descriptor = _descriptor(tail.payload)
    if (descriptor.get('notification_category', 'result') != event.metadata.get('notification_category', 'result')
            or descriptor.get('display_kind') != event.metadata.get('display_kind')
            or result_asker(tail.payload) != event.metadata.get('private_to', '')):
        return None
    return {**admission_row(tail), '_skip': skip}


_FOLD_HEADER = ('[IMPORTANT: {count} background process results arrived while this session was busy. '
                'Treat them as one batch and give one consolidated response; preserve failures and '
                'actionable results.]')
_FOLD_HEADER_RE = re.compile(r'\[IMPORTANT: \d+ background process results arrived while this session was busy\.'
                             r'[^\]]*\]\n\n')


def _fold_completion(event, waiting, identity):
    from gateway.run_notifications import INTERNAL_NOTIFICATION_FOOTER, _mark_internal_notification
    from agent.completion_notices.rendering import process_completion_display_text
    descriptor = _descriptor(waiting['payload'])
    identities = sorted({*(descriptor.get('identities') or [waiting['request_id']]),
                         *(event.metadata.get('automation_identities') or [identity])})

    def body(text):
        text = text.rstrip().removesuffix(INTERNAL_NOTIFICATION_FOOTER).rstrip()
        folded = _FOLD_HEADER_RE.match(text)
        return text[folded.end():] if folded else text
    event.text = _mark_internal_notification('\n\n'.join((
        _FOLD_HEADER.format(count=len(identities)), body(waiting['payload']['text']), body(event.text))))
    event.metadata['automation_identities'] = identities
    requester = event.metadata.get('requester_user_id')
    waiting_source = (waiting['payload'].get('native_text_v1') or {}).get('source') or {}
    if descriptor.get('borrowed_sender') or (requester and str(waiting_source.get('user_id') or requester) != requester):
        event.metadata['borrowed_sender'] = '1'  # one turn for two people's results: it names neither
    if not descriptor.get('work_succeeded'):
        event.metadata.pop('completion_succeeded', None)  # one failure in the batch: its answer is shown
    if 'display_text' in event.metadata:
        event.metadata['display_text'] = process_completion_display_text([{}] * len(identities))


async def prepare_heartbeat(runner, event):
    """The liveness tick to admit for ``event``, or None to drop it because its process's completion
    is already in the session: a later tick would be a stale "still running" turn. The caller holds
    the heartbeat lock.

    Otherwise a tick of the same process still queued is replaced: this one carries its stored
    output, and ``_replaces`` names it, so its cancellation commits in this tick's own admission
    (``admit_automation``) and a refused replacement leaves it queued. A tick's output is never sent
    again, so a busy session gets one waiting turn holding every tick's output instead of one turn
    per tick. A queued tick that started or settled first ran with its own output, and this one
    queues behind it. A retry of a tick already admitted is dropped."""
    import asyncio
    from gateway.session_authorities import active_authority
    from gateway.session_detached import route_entry
    authority = active_authority(runner)
    entry = route_entry(authority, str(event.get('session_key') or '')) if authority else None
    if entry is None:
        return event
    owner, process = _route_owner(authority, entry), str(event.get('session_id') or '')
    if await asyncio.to_thread(_process_completed, runner, authority, owner, event):
        logger.debug("Dropped heartbeat %s of process %s: its completion is already admitted",
                     event.get('event_id'), process)
        return None
    store = authority_persistence(authority)
    if await asyncio.to_thread(store.admissions.find, principal_id='automation:' + entry.session_key,
                               session_id=owner, request_id=producer_identity(runner, event)):
        return None  # a retry of a tick already admitted (its acknowledgement lost)
    pending = await asyncio.to_thread(store.admissions.list, session_id=owner)
    waiting = next((row for row in pending if _queued_tick(row, process, entry.session_key)), None)
    earlier = waiting and _descriptor(waiting.payload).get('tick')
    if not isinstance(earlier, dict):
        return event
    from agent.completion_notices.rendering import join_heartbeat_outputs
    return {**event, **join_heartbeat_outputs(earlier, event), '_replaces': waiting.admission_id}


def _tick_metadata(metadata):
    """A liveness tick's stored output (``heartbeat_tick``): what a later tick folds in."""
    tick = metadata.get('heartbeat_tick')
    if tick is None:
        return {}
    if (not isinstance(tick, dict) or set(tick) != {'output', 'omitted'} or not isinstance(tick['output'], str)
            or type(tick['omitted']) is not int or tick['omitted'] < 0):
        raise AuthorityRefusal('invalid_params')
    return {'tick': dict(tick)}


async def withdraw_process_ticks(runner, event):
    """A process's completion is in the session: its ticks still queued there would run after it as
    stale "still running" turns, and the completion carries the final output, so they are cancelled.
    A tick that already started is left alone. Never raises: the completion is already admitted, and
    a retry of it takes the lost-acknowledgement path, not this one. The caller holds the heartbeat
    lock (``admit_process_notice``)."""
    import asyncio
    from gateway.session_authorities import active_authority
    try:
        from gateway.session_detached import route_entry
        authority = active_authority(runner)
        entry = route_entry(authority, str(event.get('session_key') or '')) if authority else None
        if entry is None:
            return
        finished = {identity[1] for identity in _identities(
            [producer_identity(runner, event), *(event.get('_automation_identities') or ())])
            if identity[0] == 'completion' and len(identity) > 1}
        pending = await asyncio.to_thread(
            authority_persistence(authority).admissions.list, session_id=_route_owner(authority, entry))
        for row in pending:
            if any(_queued_tick(row, process, entry.session_key) for process in finished):
                await withdraw_queued(authority, row)
    except Exception:
        logger.warning("Could not withdraw the waiting heartbeats of finished process %s",
                       event.get('session_id'), exc_info=True)


def _heartbeat_lock(runner):
    # A tick's check-and-admit and a completion's admit-and-withdraw: interleaved, a tick checked
    # before the completion landed is admitted after its withdrawal and runs as a stale turn.
    import asyncio
    lock = runner.__dict__.get('_heartbeat_lock')
    if lock is None:
        lock = runner.__dict__['_heartbeat_lock'] = asyncio.Lock()
    return lock


def _process_completed(runner, authority, owner, event):
    """Whether the completion of tick ``event``'s process is admitted into the session ``owner``: by
    its exact identity (``started_at`` names the process incarnation), or as a sibling in a batch,
    pending or settled: only the batch's primary is its ``request_id``."""
    completion = runner._completion_delivery_identity(
        {'type': 'completion', 'session_id': event.get('session_id'), 'started_at': event.get('started_at')})
    if completion is None:
        return False
    identity = encode_completion_identity(completion)
    store = authority_persistence(authority)
    return bool(store.admissions.match(session_id=owner, request_id=identity)
                or store.admissions.admitting(session_id=owner, identity=identity))


def _identities(raws):
    parsed = []
    for raw in raws:
        try:
            identity = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(identity, list) and identity:
            parsed.append(identity)
    return parsed


def _queued_tick(row, process, route):
    """Whether *row* is the gateway's own queued liveness tick of *process* on *route*: the route's
    producer admitted ``["heartbeat", process, event_id]``. A client input whose id merely looks like
    one, and the ``/heartbeat`` wake (four parts), never match."""
    if row.status != 'queued' or row.principal_id != 'automation:' + route:
        return False
    return any(len(identity) == 3 and identity[:2] == ['heartbeat', process]
               for identity in _identities([row.request_id]))


async def withdraw_read_completions(authority, rows):
    """Cancel each queued completion whose every process the agent has read since the watcher queued its
    exit: its turn could only repeat them. True when one was withdrawn, so the caller re-reads the queue."""
    from terminal_backends.process_registry import process_registry
    withdrawn = False
    for row in rows:
        descriptor = _descriptor(row.payload) if row.status == 'queued' else None
        raws = descriptor and (descriptor.get('identities') or [descriptor['identity']])
        if raws and sum(len(identity) > 1 and identity[0] == 'completion'
                        and process_registry.is_completion_consumed(identity[1])
                        for identity in _identities(raws)) == len(raws):
            withdrawn |= await withdraw_queued(authority, row)
    return withdrawn


async def withdraw_queued(authority, row):
    """Cancel a queued *row* the gateway admitted on its own behalf (an automation tick, a Grok Voice
    hand-off the voice cancelled); False when it was claimed or settled first."""
    from gateway.session_contract import SessionActor
    # The row's own principal, with the operator access a LOCAL route requires of anyone but its viewer.
    actor = SessionActor(row.principal_id, authority.profile_id,
                      frozenset({'session:submit', 'session:control', 'session:operator'}), 'producer-withdraw')
    try:
        receipt = await authority.cancel_queued(
            actor, SessionRef(authority.profile_id, row.target_session_id), row.admission_id)
    except AuthorityRefusal:
        return False
    return receipt.outcome == 'cancelled'


def _route_owner(authority, entry):
    # Compression moves the route's transcript to a child; admissions stay on the logical root.
    return (entry.origin.chat_id if entry.origin is not None and entry.origin.platform == Platform.LOCAL
            else authority.logical_owner(entry.session_id))


def _owned_by(store, session_id, current):
    """Whether ``session_id``, or a (nested) delegate_task conversation it runs under, is the route's
    live ``current`` session or compressed into it. The walk stops at the first such hop: a resumed
    delegate run is the chat's own conversation, never the parent it was spawned from. As in the
    completion pre-flight (``_lookup_completion_owner``), only ``model_config._delegate_from`` leads
    out of an execution transcript: ``parent_session_id`` also records compression and branches.
    Likewise a session closed at a user boundary (/new, a resume away) leads nowhere."""
    from gateway.run import _USER_BOUNDARY_END_REASONS
    lineage = [session_id]
    while lineage[-1] != current and store.lineage.tip(lineage[-1]) != current:
        row = store.sessions.get(lineage[-1])
        parent = store.sessions.get_model_config_value(lineage[-1], '_delegate_from')
        if (row is not None and row.ended_at and row.end_reason in _USER_BOUNDARY_END_REASONS) or parent in (None, *lineage):
            return False
        lineage.append(parent)
    return True


def _owner(runner, event, authority):
    from gateway.session_detached import route_entry
    route = event.metadata.get('gateway_session_key') or runner.session_store._generate_session_key(event.source)
    entry = route_entry(authority, route)
    if entry is None or entry.suspended:
        raise AuthorityRefusal('not_found')
    if runner.session_store._generate_session_key(event.source) != route:
        raise AuthorityRefusal('admission_conflict')
    expected = event.metadata.get('gateway_session_id')
    # A completed child may follow compression, and a process a subagent started its parent
    # conversation, but never /new or an unrelated resume.
    if not expected or not _owned_by(authority_persistence(authority), expected, entry.session_id):
        raise AuthorityRefusal('admission_conflict')
    return entry


def automation_notification_metadata(metadata):
    """Validate trusted producer category and presentation; omit the defaults from old fingerprints.
    ``presentation='notice'`` is a Bot Chat producer's (cron's) declaration that its delivery is a
    background result; a peer DM declares none and paints as the person's words."""
    category = metadata.get('notification_category', 'result')
    if category not in ('result', 'diagnostic') or metadata.get('presentation', 'user') not in ('user', 'notice'):
        raise AuthorityRefusal('invalid_params')
    return ({'notification_category': category} if category == 'diagnostic' else {}) | (
        {'presentation': metadata['presentation']} if 'presentation' in metadata else {})


_DISPLAY_TEXT_LIMIT = 2000


def automation_display_metadata(metadata):
    """Validate a producer's card (an async result, or a liveness tick's one-line receipt): both keys
    or neither, kind from the closed producer set."""
    if 'display_kind' not in metadata and 'display_text' not in metadata:
        return {}
    from gateway.response_filters import PRODUCER_CARD_KINDS
    kind, text = metadata.get('display_kind'), metadata.get('display_text')
    if (kind not in PRODUCER_CARD_KINDS or not isinstance(text, str) or not text.strip()
            or len(text) > _DISPLAY_TEXT_LIMIT or (kind == 'plugin_card') != ('plugin_card' in metadata)):
        raise AuthorityRefusal('invalid_params')
    if kind != 'plugin_card':
        return {'display_kind': kind, 'display_text': text}
    from gateway.plugin_cards import card_descriptor
    card = card_descriptor(metadata['plugin_card'])  # a plugin's card: its directive is data for renderers
    if card is None:
        raise AuthorityRefusal('invalid_params')
    return {'display_kind': kind, 'display_text': text, 'plugin_card': card}

# notification_origin / original_trigger_message_id are producer debug context (#52694) and are not
# persisted; notification_category="diagnostic" rides the snapshot so the replayed wake still mutes,
# and display_kind/display_text so the persisted row is the card the producer named; heartbeat_tick is
# a liveness tick's own output, persisted so a later tick of its process folds from the ledger.
# gateway_proven_session_id / gateway_completion_ids are main's delivery-time ownership proof for the
# classic resolver (802fd5782f3, fd4e277c849). They are accepted and not persisted (a sibling set in the
# fingerprint would make the same completion's retry a new identity); execute_admission re-stamps the
# proof at execution from the target the pre-claim check validated, and the turn's resolver reads it.
_AUTOMATION_METADATA = frozenset({'gateway_session_key', 'gateway_session_id', 'automation_identities',
    'turn_author', 'notification_origin', 'original_trigger_message_id', 'notification_category',
    'display_kind', 'display_text', 'gateway_proven_session_id', 'gateway_completion_ids', 'heartbeat_tick',
    'completion_wakes_parent', 'completion_resumes_parent', 'completion_succeeded', 'requester_user_id', 'plugin_card', 'presentation',
    'private_to', 'borrowed_sender'})


def admission_display(payload):
    """An automation admission's async-result card (plus its model text) for the claim's
    ``message.start``: a viewer that did not submit the turn (the classic CLI, idle while a
    background process it started finishes in the gateway) paints the same header the submitting
    surface would. ``{}`` for every other input."""
    descriptor = payload.get('local_automation_v1') or (payload.get('native_text_v1') or {}).get('automation') or {}
    kind, text = descriptor.get('display_kind'), descriptor.get('display_text')
    if not kind or kind == 'plugin_card' or not isinstance(text, str) or not text.strip():
        return {}  # a plugin card is a note, never a turn to paint a header for (``plugin.card`` shows it)
    card = {'display_kind': kind, 'display_text': text, 'text': str(payload.get('text') or '')}
    if descriptor.get('notification_category') == 'diagnostic':
        card['notification_category'] = 'diagnostic'
    return card


def committed_route_envelope(authority, entry, *, human_only=False, user_id=None):
    """The route's last committed native envelope with connector provenance (what a producer turn
    borrows), or ``None`` while no matching message was admitted there. ``human_only`` skips an
    automation wake's own envelope, so a reused route cannot launder a sender through it;
    ``user_id`` keeps a shared route's wake on the producer's own authenticated sender."""
    # Admissions belong to the logical root; ``entry.session_id`` is only the transcript tip.
    def lends(payload):
        envelope = payload['native_text_v1']
        return bool(envelope) and not (human_only and 'automation' in envelope) and (
            user_id is None or str((envelope.get('source') or {}).get('user_id') or '') == str(user_id))
    row = authority_persistence(authority).admissions.latest_admission(
        session_id=authority.logical_owner(entry.session_id), payload_marker='native_text_v1', accept=lends)
    return row.payload['native_text_v1'] if row is not None and 'provenance' in row.payload['native_text_v1'] else None


_MAX_RESET_ANCESTORS = 64


def _reset_predecessor(store, session_id, seen):
    """The raw parent of a reset edge, or ``None`` for a non-reset edge.

    ``parent_session_id`` also records compression children, branches, and delegate runs. A
    delegate or branch child is excluded by its marker; a compression tip is returned for the
    caller to normalize with ``logical_owner``; a live parent is a branch, not a conversation the
    route moved past.
    """
    row = store.sessions.get(session_id)
    if (row is not None and row.source == 'subagent') or any(
            store.sessions.get_model_config_value(session_id, key) for key in ('_delegate_from', '_branched_from')):
        return None
    parent = row.parent_session_id if row is not None else None
    if not parent or parent in seen:
        return None
    parent_row = store.sessions.get(parent)
    # Pre-marker /branch rows have no _branched_from; 'branched' is not a reset edge.
    if parent_row is None or parent_row.end_reason in (None, '', 'branched'):
        return None
    return parent


def _shared_route(authority, entry):
    """Whether several people share *entry*'s conversation (its key names no user)."""
    from gateway.session import is_shared_multi_user_session
    config = getattr(getattr(authority.runner, 'session_store', None), 'config', None)
    origin = getattr(entry, 'origin', None)
    return bool(origin is not None and is_shared_multi_user_session(
        origin,
        group_sessions_per_user=getattr(config, 'group_sessions_per_user', True),
        thread_sessions_per_user=getattr(config, 'thread_sessions_per_user', False),
    ))


def wake_route_envelope(authority, entry, requester_user_id=None):
    """The current conversation's committed envelope, or its predecessor's.

    A conversation created by ``/new`` has no committed input of its own until one of its messages
    is admitted. Its predecessor on the same route still carries the chat's identity and connector
    proof, and ``restore_native`` revalidates that proof against the live adapter, so a stale
    credential or a different chat still refuses. Without this, a background result dispatched from
    the fresh conversation is refused ``not_found`` and dropped after its delivery budget.

    A shared multi-user route (a Slack channel or a shared group thread) does not put the sender in
    its session key. There a predecessor's envelope is borrowed only for the producer's authenticated
    user, or a result could be addressed to the predecessor's last speaker.
    """
    shared = _shared_route(authority, entry)
    requester = str(requester_user_id) if requester_user_id else None
    prefer_human = requester is not None
    envelope = committed_route_envelope(authority, entry, human_only=prefer_human, user_id=requester)
    if envelope is not None:
        # The conversation's own latest envelope, as before: a route-owned wake (/loop, Kanban, cron)
        # names no requester and keeps borrowing it tick after tick, its own automation one included.
        return envelope
    if shared and requester is None:
        return None  # a predecessor's last speaker on a shared route is nobody this wake can prove
    current = authority.logical_owner(entry.session_id)
    seen = {entry.session_id, current}
    for _ in range(_MAX_RESET_ANCESTORS):
        parent = _reset_predecessor(authority_persistence(authority), current, seen)
        if parent is None:
            return None
        # A compression tip is not a conversation of its own; its admissions live on the root.
        parent = authority.logical_owner(parent)
        if parent in seen:
            return None
        seen.add(parent)
        envelope = committed_route_envelope(authority, SessionRef(authority.profile_id, parent),
                                            human_only=prefer_human, user_id=requester)
        if envelope is not None:
            return envelope
        current = parent
    logger.warning("wake_route_envelope exhausted %d ancestors for route %s",
                   _MAX_RESET_ANCESTORS, entry.session_key)
    return None


def snapshot_automation(authority, adapter, event, identity):
    runner = authority.runner
    if (not event.internal or event.message_type != MessageType.TEXT or event.is_command()
            or not isinstance(event.text, str) or not identity
            or event.media_urls or event.prompt_response or event.source.platform == Platform.API_SERVER
            or set(event.metadata) - _AUTOMATION_METADATA):
        raise AuthorityRefusal('invalid_params')
    notification = (automation_notification_metadata(event.metadata) | automation_display_metadata(event.metadata)
                    | _tick_metadata(event.metadata))
    entry = _owner(runner, event, authority)
    from gateway.session_detached import detached_route_of
    if event.source.platform == Platform.LOCAL or detached_route_of(event.source):
        return snapshot_local_automation(authority, adapter, event, identity, entry)
    from gateway.session_envelope import restore_native
    owner = authority.logical_owner(entry.session_id)
    private_to = event.metadata.get('private_to')
    requester = private_to or event.metadata.get('requester_user_id')
    envelope = wake_route_envelope(authority, entry, requester)
    if envelope is None:
        raise AuthorityRefusal('not_found')
    # Persisted origins deliberately omit relay trust. Borrow only an exact
    # committed source's private proof, revalidated against the live connector.
    # Recheck only the source/provenance: a completed input's retained media is already released.
    restored = restore_native({'text': event.text, 'native_text_v1': {
        key: value for key, value in envelope.items() if key != 'media'}}, runner)
    # The wake runs as the committed human source; the producer's source, rebuilt from the route's
    # stored origin, only names the route. Its labels, first speaker and stored profile drift from
    # the latest committed turn, so compare the route both resolve to now (``_owner`` checked it).
    if (runner.session_store._generate_session_key(restored.source) != entry.session_key
            or runner._adapter_for_source(restored.source) is not adapter):
        raise AuthorityRefusal('admission_conflict')
    provenance = deepcopy(envelope['provenance'])
    source = deepcopy(envelope['source'])
    # Never anchor the wake to the stale human message; ``to_dict`` already omits a null anchor.
    source.pop('message_id', None)
    if 'relay' in provenance:
        # The relay seal binds the source; restore_native verified it over the anchored source.
        from gateway.session_ingress_context import reseal_relay
        provenance = reseal_relay(adapter, source, provenance)
    # Producer timestamps and platform reply IDs change on retry. Neither belongs
    # in the identity/fingerprint of the same immutable completion.
    envelope = {'source': source, 'route': entry.session_key,
        'timestamp': datetime.fromtimestamp(0, UTC).isoformat(),
        'event': {'message_id': identity}, 'provenance': provenance,
        'automation': {'identity': identity, 'owner': owner}}
    mark_private_result(envelope, private_to)
    envelope['automation'].update(notification)
    if event.metadata.get('borrowed_sender') or (not requester and _shared_route(authority, entry)):
        # The turn runs as the chat's last speaker (or answers work such a turn started), who did not ask for
        # it: hooks must not name them.
        envelope['automation']['borrowed_sender'] = True
    if getattr(event, '_heartbeat_session_id', None):
        envelope['automation']['heartbeat'] = event._heartbeat_session_id
    identities = event.metadata.get('automation_identities')
    if identities:
        envelope['automation']['identities'] = sorted(set(identities))
    return {'text': event.text, 'native_text_v1': envelope}, entry


# The producers whose admission identity (a JSON list ``[type, producer id, incarnation]``: a
# process-registry ``producer_identity``, or a Kanban ``route_wake_identity``) names the turn's ``turn_origin()``.
_IDENTITY_ORIGINS = {'async_delegation': 'delegation_result', 'completion': 'process_notification',
                     'watch_match': 'process_notification', 'watch_disabled': 'process_notification',
                     'heartbeat': 'process_notification', 'kanban-wake': 'kanban_wake'}


def _identity_origin(descriptor):
    """The ``turn_origin()`` a committed automation row names, read back from the identity every row
    (an older build's included) already carries, so no descriptor field and no fingerprint changes.
    A liveness tick's row also records its output (``tick``), which the session heartbeat's does not;
    every other producer's identity names none of these types."""
    identity = descriptor.get('identity')
    try:
        parts = json.loads(identity) if isinstance(identity, str) else None
    except ValueError:
        return None
    if (not isinstance(parts, list) or len(parts) != 3 or not isinstance(parts[0], str)
            or (parts[0] == 'heartbeat' and 'tick' not in descriptor)):
        return None
    return _IDENTITY_ORIGINS.get(parts[0])


GOAL_WAKE = 'goal-continuation'


def goal_wake_round(request_id):
    """``(is a /goal continuation wake, its goal round or None)``, read from the admission identity
    ``route_wake_identity`` gave it (``[producer, route, '<round>:<nonce>']``). A wake admitted before
    rounds were recorded carries a bare nonce and reads as round ``None``."""
    try:
        parts = json.loads(request_id) if isinstance(request_id, str) and request_id.startswith('[') else None
    except ValueError:
        return False, None
    if not isinstance(parts, list) or len(parts) != 3 or parts[0] != GOAL_WAKE or not isinstance(parts[2], str):
        return False, None
    head, sep, _nonce = parts[2].partition(':')
    return True, head if sep else None


def queued_goal_wakes(rows, route, round_key=None):
    """The route's still-queued /goal continuation rows (never a user's input or another producer's)."""
    return [row for row in rows if row.status == 'queued' and row.principal_id == 'automation:' + route
            and goal_wake_round(row.request_id) == (True, round_key)]


def restore_origin(event, descriptor):
    """Re-name a restored automation event's producer from its row (``_identity_origin``): any other
    producer's row restores as ``None``. ``internal``, execution trust, stays as it is."""
    event.set_turn_origin(_identity_origin(descriptor))
    return event


def check_automation_route(runner, payload, session_id, available_source, adapter):
    from gateway.session_envelope import restore_native
    event = restore_native(payload, runner)
    envelope = payload['native_text_v1']
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    if authority is None:  # a late preflight for a profile this runtime no longer serves
        raise AuthorityRefusal('not_found')
    entry = _owner(runner, event, authority)
    if (entry.session_id != session_id
            or envelope['automation']['owner'] != authority.logical_owner(session_id)
            or runner.session_store._generate_session_key(available_source) != entry.session_key
            or adapter is None or runner._adapter_for_source(event.source) is not adapter):
        raise AuthorityRefusal('admission_conflict')
    return event.source, entry.session_key


def _local_automation_owner(authority, adapter, event, entry):
    """``(ref, live)`` a local automation lands on. A conversation its chat moved past takes its
    results as a Desktop session does (gateway/session_detached.py): its app viewers get them."""
    from gateway.session_detached import detached_live, detached_route_of
    if detached_route_of(event.source):
        found = detached_live(authority, entry.session_key)
        if (found is None or found[1].source is not event.source or not adapter.authorize_source(event.source)
                or authority.runner._adapter_for_source(found[1].source) is not adapter):
            raise AuthorityRefusal('permission_denied')
        return found
    from gateway.session_local_recovery import restore_local_session
    ref = restore_local_session(authority, event.source.chat_id)
    live = authority.sessions[ref.session_id]
    if (live.source is not event.source or not adapter.authorize_source(event.source)
            or authority.runner._adapter_for_source(live.source) is not adapter):
        raise AuthorityRefusal('permission_denied')
    return ref, live


def snapshot_local_automation(authority, adapter, event, identity, entry):
    ref, _live = _local_automation_owner(authority, adapter, event, entry)
    descriptor = {'identity': identity, 'owner': ref.session_id,
                  'route': entry.session_key, 'target': entry.session_id}
    descriptor.update(automation_notification_metadata(event.metadata))
    descriptor.update(automation_display_metadata(event.metadata))
    descriptor.update(_tick_metadata(event.metadata))
    if 'completion_wakes_parent' in event.metadata:
        # A failed async delegation: the parent must act on it, so it runs as a turn even when no viewer
        # is attached (gateway/session_completion_notes.py). Only ``True`` is stored, so an older
        # admission's fingerprint is unchanged.
        if event.metadata['completion_wakes_parent'] is not True:
            raise AuthorityRefusal('invalid_params')
        descriptor['wakes_parent'] = True
    if 'completion_resumes_parent' in event.metadata:
        # A result the parent carries on from (a finished delegation, a process exit): a turn with no
        # viewer attached too, as with one, unless the user closed the chat. Only ``True`` is stored.
        if event.metadata['completion_resumes_parent'] is not True:
            raise AuthorityRefusal('invalid_params')
        descriptor['resumes_parent'] = True
    if 'completion_succeeded' in event.metadata:
        # Every result this turn reports succeeded, so a tagged answer may stay silent
        # (``reply_delivery.local_silence_verdict``). Only ``True`` is stored: absent is unknown.
        if event.metadata['completion_succeeded'] is not True:
            raise AuthorityRefusal('invalid_params')
        descriptor['work_succeeded'] = True
    if event.metadata.get('turn_author') is not None:
        from agent.turn_author import parse_turn_author
        descriptor['turn_author'] = parse_turn_author(event.metadata['turn_author'])
        if descriptor['turn_author'] is None:
            raise AuthorityRefusal('invalid_params')
    if event.metadata.get('automation_identities'):
        descriptor['identities'] = sorted(set(event.metadata['automation_identities']))
    if getattr(event, '_heartbeat_session_id', None):
        descriptor['heartbeat'] = event._heartbeat_session_id
    return {'text': event.text, 'local_automation_v1': descriptor}, entry


def check_local_automation(authority, ref, row, *, route=None):
    live = authority.sessions.get(ref.session_id)
    route = route or (live.route if live is not None else None)
    payload = row['payload']
    descriptor = payload['local_automation_v1']
    from gateway.session_detached import own_detached_key, route_entry
    # Admitted while its chat was elsewhere: the conversation's own key, whichever route it is on now.
    admitted = descriptor.get('route') if own_detached_key(descriptor.get('route'), ref.session_id) else route
    if (not route or not admitted or set(payload) != {'text', 'local_automation_v1'}
            or row['principal_id'] != 'automation:' + admitted
            or descriptor['owner'] != ref.session_id or descriptor['route'] != admitted
            or descriptor['identity'] != row['request_id']):
        raise AuthorityRefusal('permission_denied')
    entry = route_entry(authority, route)
    if (entry is None or entry.suspended or (entry.session_id != descriptor['target']
            and authority_persistence(authority).lineage.tip(descriptor['target']) != entry.session_id)):
        raise AuthorityRefusal('admission_conflict')


def restore_local_automation(authority, ref, row):
    check_local_automation(authority, ref, row)
    live = authority.sessions[ref.session_id]
    descriptor = row['payload']['local_automation_v1']
    from gateway.session_detached import route_entry
    entry = route_entry(authority, live.route)
    event = MessageEvent(text=row['payload']['text'], source=live.source, internal=True,
        allow_gateway_control=False,  # a producer's text, as restore_native's automation branch
        message_id=descriptor['identity'], metadata={'gateway_session_key': live.route,
            'gateway_session_id': entry.session_id})
    event.metadata.update(automation_notification_metadata(descriptor))
    event.metadata.update(automation_display_metadata(descriptor))
    if descriptor.get('work_succeeded') is True:
        event.metadata['completion_succeeded'] = True
    if descriptor.get('turn_author') is not None:
        event.metadata['turn_author'] = deepcopy(descriptor['turn_author'])
    if descriptor.get('heartbeat'):
        event._heartbeat_session_id = descriptor['heartbeat']
    return restore_origin(event, descriptor)


async def admit_automation(authority, adapter, event, identity, replaces=None, fold=None, *, replay=None,
                           coalesce=None):
    """``coalesce``: a predicate over the session's rows; a queued row it accepts answers this
    admission instead of a new write, checked inside the same ordered write. ``replaces``: a queued automation row of the same session this input supersedes (a liveness
    tick carrying the output of the one still waiting). Its cancellation commits in this admission's
    own transaction, so neither lands without the other. ``fold``: ``replaces`` is a completion this
    batch absorbs (``QueuedFold``), given the tick admission ids it may sit behind. ``replay``: an
    ``AdmissionReplay`` the write stamps with created-versus-existing."""
    authority._require_admission_open()
    payload, entry = snapshot_automation(authority, adapter, event, identity)
    from gateway.session_authority import LiveSession
    sid = (payload.get('local_automation_v1') or payload['native_text_v1']['automation'])['owner']
    ref = SessionRef(authority.profile_id, sid)
    source, envelope = event.source, payload.get('native_text_v1')
    if envelope is not None and 'relay' in envelope['provenance']:
        # A restored origin carries no relay trust: bind the source the snapshot verified, or the
        # drain resolves no adapter for this session after a restart.
        from gateway.session_envelope import restore_native_source
        source = restore_native_source(payload, authority.runner)
    authority.sessions.setdefault(ref.session_id, LiveSession(source, entry.session_key))
    from functools import partial
    from gateway.session_runtime_workers import tracked_write
    from gateway.session_authority import admission_row
    admitted, replaced, refused = partial(authority._admitted, ref, event), [], partial(authority._wake_full_fifo, ref)
    if replaces is not None:
        def admitted(row, admitted=admitted):
            # Held in the view before its drain is scheduled: a committed replacement of a row the view
            # holds, or one whose write inherited the stored hold. A refused one (``refused``) never is.
            session_queue_hold.retire(authority, ref, identity, committed=bool(replaced))
            session_queue_hold.inherit_stored(authority, ref, identity, replaced and replaced[1])
            if replaced:  # cancelled in the committed write; an exact replay cancels nothing
                authority._settle_cancelled(ref, replaces)
            return admitted(row)

        def refused(exc, refused=refused):
            session_queue_hold.retire(authority, ref, identity)
            return refused(exc)
        # Before the write is enqueued: a Stop racing it holds this replacement with the row it replaces.
        session_queue_hold.reserve(authority, ref, replaces, identity, 'automation:' + entry.session_key)
    store, payload = authority_persistence(authority), deepcopy(payload)
    from persistence.authority.admissions import QueuedFold

    def admit():
        # A replaced tick is cancelled in this admission's own transaction; one claimed or settled first
        # (its output already ran) refuses the replacement. A folded completion must also still be the
        # queued tail but for the finishing process's ticks. An existing-only replay's gate refuses the
        # new write the store would otherwise make; the gate is bypassed only by an exact existing row.
        epoch = getattr(event, '_stop_epoch', None)
        if epoch is not None and authority.route_epoch(entry.session_key) != epoch:
            raise AuthorityRefusal('stale_generation', field='route')
        if coalesce is not None:
            waiting = next((r for r in store.admissions.list(session_id=ref.session_id)
                            if r.status == 'queued' and coalesce(r)), None)
            if waiting is not None:
                if replay is not None:
                    replay.created = False
                return admission_row(waiting)
        gate = authority.gate_refusal()
        if gate is None and replay is not None and replay.existing_only:
            gate = _EXISTING_ONLY
        decision = AdmissionHold()
        row, created = store.admissions.admit(
            epoch=authority.epoch, principal_id='automation:' + entry.session_key, session_id=ref.session_id,
            request_id=identity, payload=payload, gate=gate,
            supersedes=replaces if fold is None else None,
            fold=None if fold is None else QueuedFold(replaces, frozenset(fold)), hold_result=decision)
        # The replaced row, and whether this write inherited its stored hold (decided in that write).
        replaced[:] = [replaces, decision.held] if created and replaces is not None else []
        if replay is not None:
            replay.created = created
        return admission_row(row)
    return await tracked_write(authority, admit, then=admitted, ordered=True,
                               after=partial(authority._schedule_admitted, ref), refused=refused)


_ROUTE_WAKE_PRODUCERS = frozenset({'kanban-wake', 'loop-tick'})


def route_owner_lock(runner, session_id):
    """*session_id*'s live owner's ``mutation_lock`` (a no-op without one). Held across a route
    rotation and ``move_route_wakes``: its drain refuses a wake on the rotated route, so it must not
    claim one the move has not taken yet."""
    import contextlib
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    live = authority.sessions.get(authority.logical_owner(session_id)) if authority and session_id else None
    return live.mutation_lock if live is not None else contextlib.nullcontext()


async def move_route_wakes(runner, session_key, old_session_id):
    """After the route rotated (/new, /reset, compression-exhaustion reset), carry the old owner's
    still-queued route wakes to the fresh session, as main's #114456 kept a parked internal wake
    across /new. Left behind, the old drain refuses them (``admission_conflict``) and they stay
    queued forever. Completions pinned to the closed conversation are not moved (they fail closed,
    #55578), nor anything behind an ``unknown`` head (the operator's to resume)."""
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    entry = runner.session_store.lookup_by_session_key(session_key) if authority is not None else None
    if entry is None or not old_session_id:
        return
    import asyncio
    from functools import partial
    from gateway.session_authority import LiveSession, admission_row
    from gateway.session_contract import SessionActor
    from gateway.session_detached import lane_source
    from gateway.session_runtime_workers import tracked_write
    old = SessionRef(authority.profile_id, authority.logical_owner(old_session_id))
    new = SessionRef(authority.profile_id, authority.logical_owner(entry.session_id))
    if old.session_id not in authority.sessions or old == new:
        return
    store = authority_persistence(authority)
    rows = await asyncio.to_thread(store.admissions.list, session_id=old.session_id)
    if any(row.status == 'unknown' for row in rows):
        return
    actor = SessionActor('messaging-control', authority.profile_id, frozenset({'session:submit', 'session:control'}), 'reset')
    for row in rows:
        automation = row.payload.get('native_text_v1', {}).get('automation', {})
        identity = json.loads(row.request_id) if automation and row.request_id.startswith('[') else None
        if (row.status != 'queued' or row.principal_id != 'automation:' + session_key
                or not isinstance(identity, list) or identity[:1] not in ([p] for p in _ROUTE_WAKE_PRODUCERS)):
            continue
        try:
            await authority.cancel_queued(actor, old, row.admission_id)
        except AuthorityRefusal:
            continue  # claimed meanwhile: it runs where it is
        payload = deepcopy(row.payload)
        payload['native_text_v1']['automation']['owner'] = new.session_id
        # The old conversation left the route at its rotation (gateway/session_detached.py).
        authority.sessions.setdefault(new.session_id, LiveSession(lane_source(authority.sessions[old.session_id].source),
                                                                  session_key))

        def readmit(row=row, payload=payload):
            # A wake the old session's Stop held stays held on the new one, in its own admission write.
            decision = AdmissionHold()
            moved = admission_row(store.admissions.admit(
                epoch=authority.epoch, principal_id=row.principal_id, session_id=new.session_id,
                request_id=row.request_id, payload=payload, gate=authority.gate_refusal(),
                inherits_hold_from=old.session_id, hold_result=decision)[0])
            return moved, decision.held

        def readmitted(result):
            moved, held = result
            # The old view's hold too: a Stop whose write failed (``hold_stored`` false) stored none.
            source = authority.sessions.get(old.session_id)
            held = held or (source is not None and moved['request_id'] in source.held_requests)
            session_queue_hold.inherit_stored(authority, new, moved['request_id'], held)  # before its drain
            return authority._admitted(new, None, moved)
        await tracked_write(authority, readmit, then=readmitted, ordered=True,
                            after=partial(authority._schedule_admitted, new))


def _local_owner(authority, session_key):
    """The LOCAL FIFO serving ``session_key`` (its owner is the receipt id, which a reset keeps)."""
    for sid, live in list(authority.sessions.items()):
        if live.route == session_key and getattr(live.source, 'platform', None) == Platform.LOCAL:
            return SessionRef(authority.profile_id, sid)
    return None


async def _reset_and_retarget_local(authority, runner, session_key, old_session_id, owner):
    """A LOCAL route (the Bot Chat ``hermes peer dm`` lands in) keeps its FIFO owner across the
    reset, so nothing moves between FIFOs. Its queued automation rows (a DM that arrived while the
    exhausted turn ran) still name the pre-reset transcript and are retargeted at the fresh one,
    in the same ordered worker step as the rotation; left stale, the drain refuses them
    (``admission_conflict``) and the Bot Chat's FIFO pauses for good, across restarts."""
    from gateway.session_runtime_workers import tracked_write
    live = authority.sessions[owner.session_id]
    store = authority_persistence(authority)

    def rotate_and_retarget():
        old_targets = store.lineage.lineage(old_session_id) or [old_session_id]
        entry = runner.session_store.reset_session(session_key)
        if entry is None or entry.session_id in old_targets:
            return entry, []
        return entry, store.admissions.retarget_local_automation(
            epoch=authority.epoch, session_id=owner.session_id,
            principal_id='automation:' + session_key, old_targets=old_targets, new_target=entry.session_id)

    async with live.mutation_lock:
        entry, moved = await tracked_write(authority, rotate_and_retarget, ordered=True)
    if moved:
        authority._publish_pending(owner)
    return entry


_EXHAUSTION_HANDOFF_PREFIX = 'gateway.exhaustion_handoff.v1:'


def _logical_owner(store, session_id: str) -> str:
    if not session_id:
        return session_id
    lineage = store.lineage.lineage(session_id)
    return lineage[0] if lineage else session_id


def _handoff_meta_key(old_session_id: str) -> str:
    return _EXHAUSTION_HANDOFF_PREFIX + old_session_id


def reconcile_exhaustion_handoffs(session_store, store, epoch: int) -> int:
    """Startup recovery for compression-exhaustion resets interrupted between route rotation
    (``sessions.json``) and ``admissions.rehome_queued`` (SQLite).

    Runs during ``initialize_session_authority`` after ``admissions.recover`` and before any
    adapter connects or FIFO drains, so queued messaging inputs move to the fresh session with
    their original admission IDs, request IDs, FIFO order and durable queue holds intact.
    Returns the total number of queued admissions moved."""
    state_meta = getattr(store, 'state_meta', None)
    if state_meta is None:
        return 0
    entries = state_meta.list_prefix(_EXHAUSTION_HANDOFF_PREFIX)
    if not entries:
        return 0
    from gateway.session_authority import admission_row
    from gateway.session_ingress_media import release_admission_media
    from gateway.session_unattended_unknown import _notice
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    total_moved = 0
    held_ids: set[str] | None = None
    for item in entries:
        if not item.value:
            continue
        try:
            intent = json.loads(item.value)
            session_key = str(intent['session_key'])
            old_session_id = str(intent['old_session_id'])
            platform = str(intent.get('platform') or '')
            trigger_ids = {str(aid) for aid in intent.get('trigger_ids') or () if aid}
        except (TypeError, ValueError, KeyError):
            logger.warning('Clearing unreadable exhaustion handoff marker %s', item.key)
            state_meta.set(item.key, '')
            continue
        route_entry = session_store.lookup_by_session_key(session_key)
        if route_entry is None:
            state_meta.set(item.key, '')
            continue
        old_owner = _logical_owner(store, old_session_id)
        new_owner = _logical_owner(store, route_entry.session_id)
        if new_owner == old_owner:
            # Crashed before ``reset_session`` persisted the route switch; queue stays on old_owner.
            state_meta.set(item.key, '')
            continue
        rows = store.admissions.list(session_id=old_owner)
        unknown_rows = [row for row in rows if row.status == 'unknown']
        if unknown_rows:
            if held_ids is None:
                held_ids = {h['admission_id'] for h in store.worker_executions.detached_holds(epoch=epoch)}
            if any(row.admission_id not in trigger_ids or row.admission_id in held_ids for row in unknown_rows):
                logger.warning('Exhaustion handoff %s -> %s deferred: unrelated or held unknown turn on %s',
                               old_owner, new_owner, old_owner)
                continue
            groups: dict[tuple, list] = {}
            for row in unknown_rows:
                groups.setdefault((row.owner_epoch, row.generation), []).append(row)
            settled_all = True
            for group in groups.values():
                head = group[0]
                notice = _notice([admission_row(r) for r in group])
                try:
                    store.admissions.resolve_unknown(
                        epoch=epoch, admission_id=head.admission_id,
                        generation=head.generation, notice=notice,
                    )
                except AuthorityRefusal as exc:
                    logger.warning('Exhaustion handoff trigger %s left unknown: %s', head.admission_id, exc.reason)
                    settled_all = False
                    break
                for row in group:
                    release_admission_media(store, row.admission_id)
            if not settled_all:
                continue
        if store.sessions.get(new_owner) is None:
            source_name = platform or (route_entry.platform.value if route_entry.platform else 'unknown')
            store.sessions.create(NewSession(session_id=SessionId(new_owner), source=source_name))
        moved = store.admissions.rehome_queued(
            epoch=epoch, old_session_id=old_owner, new_session_id=new_owner, principal_prefix='messaging:',
        )
        state_meta.set(item.key, '')
        total_moved += len(moved)
        if moved:
            logger.info('Recovered interrupted exhaustion handoff %s -> %s: moved %d queued admission(s)',
                        old_owner, new_owner, len(moved))
    return total_moved


async def reset_and_rehome_messages(runner, session_key, old_session_id):
    """The compression-exhaustion auto-reset: rotate the route to a fresh session and move the old
    owner's still-queued native ``messaging:*`` rows onto it, same order and request ids. Left
    behind they pause the old FIFO (``admission_conflict``) and never run, while a later message
    runs ahead of them. /new and /stop cancel these rows instead (the user asked for a clean break);
    the exhausted turn itself is started, so it is never moved.

    The rotation (sessions.json) and the move (one SQLite transaction) run in one worker step
    ordered with native admissions, bracketed by a durable handoff intent in ``state_meta`` so a
    crash between the two stores is reconciled on startup before routes open or queues drain: a
    redelivery that resolves the route to the fresh session commits after the move and dedupes onto
    the moved row, and one that reserved the old route before the rotation is retargeted at commit
    (``_admit_native_write``). Returns ``(entry, release)``. Until the caller runs ``release()``
    (once, after its conversation cleanup and topic binding sync, also on failure) the fresh
    session's ``claim_gate`` is held, so no scheduler (a redelivery, a moved route wake, this
    move) starts a turn there against stale state; ``release()`` then schedules its FIFO."""
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    old = SessionRef(authority.profile_id, authority.logical_owner(old_session_id)) if authority else None
    live = authority.sessions.get(old.session_id) if old and old_session_id else None
    local = _local_owner(authority, session_key) if authority else None
    if local is not None:
        return await _reset_and_retarget_local(authority, runner, session_key, old_session_id, local), lambda: None
    if old is None or live is None:
        return await runner.async_session_store.reset_session(session_key), lambda: None
    source_id, source_held = old.session_id, live.held_requests
    import asyncio
    from gateway.session_authority import LiveSession
    from gateway.session_runtime_workers import tracked_write
    from persistence.conversation.sessions import NewSession
    store = authority_persistence(authority)

    from gateway.session_detached import lane_source
    chat_source = lane_source(live.source)  # the rotation detaches the old conversation off the route

    moving = {}  # admission id -> request id of the old FIFO, for the view's hold (``fence``)

    def rotate_and_move():
        rows = store.admissions.list(session_id=source_id)
        moving.update((row.admission_id, row.request_id) for row in rows)
        state_meta = getattr(store, 'state_meta', None)
        handoff_key = _handoff_meta_key(old.session_id)
        recorded_intent = False
        if state_meta is not None and any(
                row.status == 'queued' and row.principal_id.startswith('messaging:') for row in rows):
            platform_val = getattr(chat_source, 'platform', None)
            intent = {
                'session_key': session_key,
                'old_session_id': old.session_id,
                'platform': platform_val.value if platform_val is not None else '',
                'trigger_ids': [row.admission_id for row in rows if row.status == 'started'],
            }
            state_meta.set(handoff_key, json.dumps(intent, separators=(',', ':')))
            recorded_intent = True
        entry = runner.session_store.reset_session(session_key)
        if entry is None:
            if recorded_intent and state_meta is not None:
                state_meta.set(handoff_key, '')
            return None, None, []
        new = SessionRef(authority.profile_id, authority.logical_owner(entry.session_id))
        if new == old:
            if recorded_intent and state_meta is not None:
                state_meta.set(handoff_key, '')
            return entry, None, []
        if store.sessions.get(new.session_id) is None:
            store.sessions.create(NewSession(session_id=new.session_id, source=chat_source.platform.value))
        # An admission that reserved the old route before this rotation commits after it.
        authority.rotated_owners[old.session_id] = session_key
        moved = store.admissions.rehome_queued(
            epoch=authority.epoch, old_session_id=old.session_id,
            new_session_id=new.session_id, principal_prefix='messaging:')
        if recorded_intent and state_meta is not None:
            state_meta.set(handoff_key, '')
        return entry, new, moved

    async def fence(result):
        # In the write's own task step, before any later ordered admission schedules the fresh FIFO.
        new = result[1]
        if new is None:
            return result, None
        fresh = authority.sessions.setdefault(new.session_id, LiveSession(chat_source, session_key))
        # A moved row the old view holds stays held: the store moved only a hold a Stop's write stored.
        fresh.held_requests.update(moving[aid] for aid in result[2] if moving.get(aid) in source_held)
        await fresh.claim_gate.acquire()
        return result, fresh

    async with live.mutation_lock:
        write = asyncio.ensure_future(tracked_write(authority, rotate_and_move, fence, ordered=True))
        try:
            (entry, new, moved), fresh = await asyncio.shield(write)
        except asyncio.CancelledError:
            # The rotation still commits and takes the fence: lift it, or the fresh FIFO never runs.
            def lift(done):
                gate = None if done.cancelled() or done.exception() else done.result()[1]
                if gate is not None:
                    gate.claim_gate.release()
                    authority._schedule(done.result()[0][1])
            write.add_done_callback(lift)
            raise
    if fresh is None:
        return entry, lambda: None
    if moved:
        authority._publish_pending(old)
        authority._publish_pending(new)

    released = []

    def release():  # once: a second call must not lift a claim the drain took meanwhile
        if not released:
            released.append(True)
            fresh.claim_gate.release()
            if authority.sessions.get(new.session_id) is fresh:
                authority._schedule(new)
    return entry, release


def route_wake_identity(runner, source, producer, request_id=None) -> str:
    """The admission identity (its ``request_id``, and the admitted turn's ``message_id``) that
    ``admit_route_wake`` gives a *producer* wake for ``source``'s route."""
    import uuid
    key = runner._session_key_for_source(source)
    return json.dumps([producer, key, request_id or uuid.uuid4().hex], separators=(',', ':'))


async def admit_route_wake(runner, adapter, source, text, producer, metadata=None, *, request_id=None, replay=None,
                           heartbeat_session_id=None, coalesce=None, stop_epoch=None):
    """Commit a producer wake (Kanban push wake, /loop tick) for ``source``'s route into the
    authority FIFO, like heartbeats and process completions, instead of a classic turn that
    interrupts or races the admitted one. ``False`` when no authority serves the scope or the
    route holds no committed human turn to borrow provenance from: the caller keeps the adapter
    path (nothing is queued there either). Raises ``AuthorityRefusal`` on a refusal. A producer
    that names its own ``request_id`` (a plugin card's id) gets the admission's replay dedupe and
    reads created-versus-existing from the ``AdmissionReplay`` it passes as ``replay``."""
    from gateway.session_authorities import active_authority
    from gateway.session_local_recovery import local_owner_source, restore_completion_route
    from gateway.session_detached import detached_live, detached_route_of, route_entry
    authority = active_authority(runner)
    source = local_owner_source(authority, source)
    key = runner._session_key_for_source(source)
    # A closed local session boot left unrestored has no store entry yet; its refused receipt says why it won't.
    refused = restore_completion_route(runner, key)
    entry = route_entry(authority, key) if authority is not None else None
    if authority is None or entry is None:
        if refused is not None:
            raise refused
        return False
    identity = route_wake_identity(runner, source, producer, request_id)
    if source.platform == Platform.LOCAL or detached_route_of(source):
        # A local route (or a conversation its chat moved past, answered by its app viewers) has no
        # messaging provenance to borrow: its wake rides local_automation_v1 on the live session's own
        # source object (``snapshot_local_automation`` checks identity).
        found = detached_live(authority, key)
        live = found[1] if found is not None else authority.sessions.get(source.chat_id)
        if live is None and refused is not None:
            raise refused
        if live is None or live.route != key:
            return False
        event = MessageEvent(text=text, message_type=MessageType.TEXT, source=live.source, internal=True,
                             message_id=identity, metadata={'gateway_session_key': key,
                                                            'gateway_session_id': entry.session_id,
                                                            **(metadata or {})})
        event._heartbeat_session_id = heartbeat_session_id
        restore_origin(event, {'identity': identity})
        await authority.admit_automation(adapter, event, identity, replay=replay, coalesce=coalesce)
        return True
    from gateway.session_envelope import restore_native
    envelope = committed_route_envelope(authority, entry)
    if envelope is None:
        return False
    # The route's committed source, which ``snapshot_automation`` re-derives and compares.
    restored = restore_native({'text': text, 'native_text_v1': {
        k: v for k, v in envelope.items() if k != 'media'}}, runner)
    event = MessageEvent(text=text, message_type=MessageType.TEXT, source=restored.source, internal=True,
                         message_id=identity, metadata={'gateway_session_key': key,
                                                        'gateway_session_id': entry.session_id,
                                                        **(metadata or {})})
    if stop_epoch is not None:
        event._stop_epoch = stop_epoch  # ty: ignore[missing-attribute]  # transient, like _as_fifo_turn
    # A heartbeat-form wake (``/loop … --later --forever``) delivers as quietly as a heartbeat did.
    event._heartbeat_session_id = heartbeat_session_id
    restore_origin(event, {'identity': identity})
    await authority.admit_automation(adapter, event, identity, replay=replay, coalesce=coalesce)
    return True
