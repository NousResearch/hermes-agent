"""Receipt-only adapter ingress: the authority, not an HTTP/WS task, owns execution."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict
from functools import partial

from gateway.config import Platform
from gateway.platforms.api_server_store import authority_store
from gateway.session_runtime_workers import tracked_write
from persistence import STORE_FAILURES, AuthorityRefusal

logger = logging.getLogger(__name__)


@asynccontextmanager
async def producer_scope(adapter, event):
    from gateway.run import _async_profile_runtime_scope
    from gateway.session_ingress_context import native_callback

    from gateway.session_authorities import authority_for_home
    runner = getattr(adapter._message_handler, '__self__', None)
    if getattr(runner, 'session_authority', None) is None:
        raise AuthorityRefusal('not_found')
    registered, profile = runner._owning_profile(adapter, adapter.platform)
    home = getattr(runner, '_native_transport_homes', {}).get(profile)
    if not registered or home is None:
        raise AuthorityRefusal('profile_mismatch')
    source = event.source
    # Identity is pinned through the runner's single canonicalization seam (a secondary's own
    # bot, or the primary's routed profile); a rejected primary route is refused downstream.
    if profile:
        runner._canonicalize(source, transport_profile=profile)
        runtime_home = runner._resolve_profile_home_for_source(source) if source.profile else home
    else:
        runtime_home = runner._admit_primary_source(source, home)
        if runtime_home is None:
            _refuse_parked(runner, getattr(source, '_rejected_route_profile', None))
            source.profile_route_rejected = True
            runtime_home = home
    source._authorization_profile_home = home
    # The routed profile's own ledger admits the delivery; an unserved route is refused. A park
    # can keep the profile's retiring authority (a turn outlived its Stop), which admits nothing.
    authority = authority_for_home(runner, runtime_home)
    if authority is None or getattr(authority, 'retiring', False):
        _refuse_parked(runner, getattr(source, 'profile', None) or profile)
    if authority is None:
        raise AuthorityRefusal('profile_mismatch')
    with native_callback(runner, event, home, profile):
        async with _async_profile_runtime_scope(runtime_home):
            yield authority


def _refuse_parked(runner, profile):
    """A delivery routed to a parked profile is retryable, never refused for good: a rescan serves the
    profile again, so it is ``runtime_draining`` (a webhook answers 503; relay acknowledges and tells
    the sender, ``parked_route_refusal``), not the permanent ``profile_mismatch`` of a route to a
    profile this gateway does not serve."""
    from gateway.run_runtime import profile_parked
    if profile_parked(runner, profile):
        from gateway.parked_route_refusal import ParkedProfileRefusal
        raise ParkedProfileRefusal(profile)


def parked_profile_refusal(runner, profile, route_config, admission_source):
    """A 503 for a webhook whose profile is not served right now, else None: a ``/p/<profile>/``
    prefix that is parked or has no serving authority here, or a coalesced route that
    ``profile_routes`` sends to a profile admission would refuse (a coalesced delivery is acknowledged
    before admission applies that route). A parked target is retryable (``Retry-After``); any other
    rejected target gets the answer the immediate route gives when admission refuses it.
    ``admission_source`` returns the ``SessionSource`` admission builds for this delivery
    (``WebhookAdapter._admission_source``), so ``profile_routes`` match here exactly as there. Answered
    before the delivery id is recorded: coalesced, ``deliver_only`` and ``cron_job`` routes act before
    (or without) an admission, so the recorded id (in memory plus its replay receipt) is their only
    replay guard, and a recorded id would answer the provider's retry as a duplicate once the profile
    is served again."""
    from aiohttp import web
    if _prefix_not_served(runner, profile):
        error = f'Profile {profile} is not being served; retry this delivery'
    else:
        refusal = _coalesced_route_refusal(runner, profile, route_config, admission_source)
        if refusal is None:
            return None
        if refusal == 'refused':
            # ``WebhookAdapter._dispatch_agent_run``'s answer when admission refuses the delivery.
            return web.json_response({'error': 'Admission unavailable; retry this delivery'}, status=503)
        error = 'The routed profile is not being served right now; retry this delivery'
    from gateway.parked_route_refusal import ParkedRouteRefused
    return web.json_response({'error': error}, status=ParkedRouteRefused.status, headers=ParkedRouteRefused.headers)


def _prefix_not_served(runner, profile):
    """Parked, or on disk with no serving authority here (its own gateway still runs, or it is not
    picked up yet): the URL prefix resolves against the profiles on disk, the registry says what is
    served."""
    from gateway.run_runtime import profile_parked
    if profile_parked(runner, profile):
        return True
    if not profile or getattr(runner, 'session_authorities', None) is None:
        return False
    from gateway.session_authorities import authority_for_home
    from hermes_cli.profiles import get_profile_dir
    authority = authority_for_home(runner, get_profile_dir(profile))
    return authority is None or getattr(authority, 'retiring', False) is True


def _coalesced_route_refusal(runner, profile, route_config, admission_source):
    """How admission would refuse a coalesced bare-route delivery that ``profile_routes`` sends away:
    ``'parked'`` (retryable), ``'refused'`` (a profile neither served here nor parked: standalone,
    unknown, or without a live authority), else None. Reads the profile the admission's own source
    resolved (``build_source`` asks ``GatewayRunner._profile_name_for_source`` on the same chat_id,
    user_id and names), so this edge and admission give one answer: an explicit ``/p/<profile>/``
    wins over ``profile_routes`` there, and routes apply only under multiplexing."""
    if profile or not isinstance(route_config.get('coalesce'), dict):
        return None
    from gateway.run_runtime import profile_parked
    source = admission_source()
    if getattr(source, 'profile_route_rejected', False):
        # A parked target leaves the served set, so the resolver rejects it; admission retries
        # that one (``_rejected_route_profile``) and refuses any other rejection for good.
        rejected = getattr(source, '_rejected_route_profile', None)
        return 'parked' if rejected and profile_parked(runner, rejected) else 'refused'
    routed = source.profile
    if not routed:
        return None
    if profile_parked(runner, routed):
        return 'parked'
    return 'refused' if _prefix_not_served(runner, routed) else None


class _NeedsLiveRouting(Exception):
    """Leave native capture and its route lock before dispatching to the live turn."""


def _require_idle(runner, event):
    from gateway.session_ingress_live_turn import may_answer_live_turn
    if may_answer_live_turn(runner, event) or runner._mute_drops(event):
        raise _NeedsLiveRouting


async def admit_producer(adapter, event):
    """Commit a producer delivery; ``None`` when a plugin skipped or consumed it.

    ``pre_gateway_dispatch`` and ``post_gateway_admission`` (#129958) fire once per admission, like
    ``GatewayInboundMixin._handle_message``: before the commit (a skipped or consumed delivery is
    never admitted, a rewrite is what gets committed; a consumer's reply rides
    ``event._consumer_reply`` for the caller's own reply leg), and never for a replay of an
    already-committed delivery (provider retry, relay re-send) nor at execution (PLG-5)."""
    async with producer_scope(adapter, event) as authority:
        from gateway.config import Platform
        from gateway.run_inbound_consumer import POST_ADMISSION_HOOK
        from hermes_cli.lifecycle import has_hook
        from gateway.session_ingress_live_turn import was_consumed
        webhook = adapter.platform == Platform.WEBHOOK
        if not webhook:
            _check_arrival(authority, event)
            if was_consumed(event):
                return None
        hooks = [name for name in ('pre_gateway_dispatch', POST_ADMISSION_HOOK) if has_hook(name)]
        if not webhook and not hooks:
            # Keep one media capture on the idle path, but only if still idle after it.
            try:
                _require_idle(authority.runner, event)
                return await _admit_native(authority, event, after_prepare=_require_idle)
            except _NeedsLiveRouting:
                _check_arrival(authority, event)
        # Offer live work the current event only after the replay lookup and pre-dispatch hook.
        from gateway.session_authority import native_write_started
        payload, principal = await _prepared(authority, event)
        writing = native_write_started.set(False)
        try:
            # An identical delivery (provider retry, relay re-send) overlapping this one waits here, then
            # rechecks the ledger: the retry check, the hooks and the commit run once per delivery.
            async with _delivery_turn((authority.profile_id, principal, event.message_id)):
                committed = payload, _committed(authority, principal, event.message_id), principal
                return await _admit_once(authority, event, webhook, hooks, committed)
        except (Exception, asyncio.CancelledError) as exc:
            # Refused after preparing (a command-shaped rewrite, a drain during the hooks, a conflict),
            # or cancelled (relay disconnect, shutdown) before the admission write began. A cancelled
            # write still commits (it is shielded): the bytes it commits are never released here.
            if not (isinstance(exc, asyncio.CancelledError) and native_write_started.get()):
                await asyncio.shield(_release_preparation(authority, payload))
            raise
        finally:
            native_write_started.reset(writing)


async def _admit_once(authority, event, webhook, hooks, committed):
    from gateway.run_inbound_consumer import POST_ADMISSION_HOOK
    if webhook:
        prior = await _webhook_retry(authority, event, *committed[:2])
        if prior is None:
            prior = _pre_upgrade_retry(authority, event, committed[0], committed[2])
        if prior is not None:
            return prior
    if not webhook and committed[1]:  # a relay re-send of a committed delivery: its row answers it
        return await _admit_native(authority, event)
    runner = authority.runner
    admitted = event
    if 'pre_gateway_dispatch' in hooks:
        _check_arrival(authority, event)
        admitted = await runner._hm_pre_gateway_dispatch_hook(event, event.source)
        if admitted is None:
            await _release_preparation(authority, committed[0])
            return None
        if admitted is not event:
            # The rewrite is committed with the fingerprint of the delivery as received:
            # a provider retry or relay re-send resends that, and resolves to this row.
            from gateway.session_ingress_media import ingress_fingerprint
            admitted._ingress_sha256 = ingress_fingerprint(committed[0], event.raw_message)
    if not webhook:
        _check_arrival(authority, event)
        if await _answers_live_turn(runner, event, admitted):
            await _release_preparation(authority, committed[0])
            return None
    if POST_ADMISSION_HOOK in hooks:
        _check_arrival(authority, event)
        from gateway.run_inbound_consumer import run_post_admission_hook
        consumed, event._consumer_reply = await run_post_admission_hook(
            runner, admitted, admitted.source, runner._session_key_for_source(admitted.source))
        if consumed:
            await _release_preparation(authority, committed[0])
            return None
    return await _admit_native(authority, admitted, original=event)


def _check_arrival(authority, event):
    if (arrival := getattr(event, '_relay_arrival', None)) is not None:
        authority.check_relay_arrival(authority.runner._session_key_for_source(event.source), arrival)


async def _answers_live_turn(runner, event, admitted):
    """The delivery (as ``pre_gateway_dispatch`` left it) was consumed by the chat's running turn or
    pending prompt; its reply rides the delivery as received."""
    from gateway.session_ingress_live_turn import answers_live_turn
    if not await answers_live_turn(runner, admitted):
        return False
    event._consumer_reply = getattr(admitted, '_consumer_reply', None)
    return True


async def _admit_native(authority, event, *, original=None, after_prepare=None):
    # No adapter task brackets a producer's turn: the executor runs its adapter lifecycle (typing,
    # processing hooks) once the row starts executing (``session_producer_lifecycle``).
    event._producer_delivery = True
    original = original or event
    if not hasattr(original, '_relay_arrival'):
        return await authority.admit_native(event)
    # Bridge the lane and plugin waits to the authority's in-transaction messaging fence.
    from gateway.session_authority import messaging_admission
    event._relay_arrival = original._relay_arrival  # a hook may have rebuilt the event
    _check_arrival(authority, original)
    token = messaging_admission.set(True)
    try:
        return await authority.admit_native(event, after_prepare=after_prepare)
    finally:
        messaging_admission.reset(token)


# Producer deliveries in flight by (profile, principal, provider id) -> [lock, holder + waiters]. This
# gateway is the only owner of producer ingress, so in-process coordination covers every request.
_deliveries = {}


@asynccontextmanager
async def _delivery_turn(key):
    if not key[2]:  # no provider id: admission mints one, nothing can overlap
        yield
        return
    from gateway.session_authority import keyed_turn
    async with keyed_turn(_deliveries, key):
        yield


async def _release_preparation(authority, payload):
    """A delivery a plugin skipped or consumed, or one refused or cancelled after preparing, is never
    admitted: release the media its preparation (``_prepared``) copied into the retained store. A path
    another admission or an in-flight capture holds is kept, as for a refused admission."""
    from gateway.session_ingress_media import release_unheld_media
    if media := payload['native_text_v1'].get('media'):
        await asyncio.to_thread(release_unheld_media, authority.persistence, media, retain_history=False)


async def _prepared(authority, event):
    """``(validated payload, principal)`` of this delivery. Preparing the payload runs the same
    authorization as admission, so a refused sender raises here."""
    from gateway.session_envelope import prepare_native, restore_native
    from gateway.session_ingress_media import abandon_capture, capture_lease
    with capture_lease(authority) as scope:
        try:
            payload = await prepare_native(authority.runner, event)
        except BaseException:
            await abandon_capture(scope)
            raise
    return payload, _principal(restore_native(payload).source)


def _principal(source):
    identity = json.dumps([source.profile, source.platform.value, source.chat_id,
                           source.thread_id, source.user_id], separators=(',', ':'))
    return 'messaging:' + identity


def _committed(authority, principal, request_id):
    """The admissions of this delivery's identity in the FIFO."""
    return authority_store(authority).admissions.match(principal_id=principal, request_id=request_id)

async def _webhook_retry(authority, event, payload, rows):
    # One-shot finalization ends the route. Resolve an existing provider receipt
    # before SessionStore would rotate it into a new physical session.
    if not rows:
        return None
    row = asdict(authority_store(authority).admissions.get(admission_id=rows[0].admission_id))
    if len(rows) != 1 or not _same_delivery(row, payload, event):
        raise AuthorityRefusal('admission_conflict')
    return _duplicate(authority, event, row)


def _same_delivery(row, payload, event):
    """``row`` committed this delivery, *payload* as prepared now (fields a pre-destination receipt
    or an earlier build's row lacks are dropped from it)."""
    from gateway.session_ingress_media import ingress_fingerprint
    retained = row['payload']['native_text_v1']
    if _IDENTITY_MARK not in retained:
        payload['native_text_v1'].pop(_IDENTITY_MARK)
    if 'ingress_sha256' in retained:
        # Committed rewritten: the provider resends the delivery as received.
        return retained['ingress_sha256'] in {ingress_fingerprint(received, event.raw_message)
                                                for received in _received_forms(payload)}
    if 'webhook_delivery' not in retained and 'webhook_route' not in retained:
        # A pre-destination receipt is still a receipt, not permission to infer
        # again. Do not retrofit today's destination into its queued execution.
        payload['native_text_v1'].pop('webhook_delivery')
        payload['native_text_v1'].pop('webhook_route')
        if 'provenance' not in retained:
            payload['native_text_v1'].pop('provenance', None)
    return row['payload'] in _received_forms(payload)


def _duplicate(authority, event, row):
    event._webhook_duplicate = True
    receipt = authority._receipt(row)
    finalize_webhook(authority, receipt)
    return receipt


# Envelope field every row this build commits for a webhook delivery carries (``_snapshot_native``).
_IDENTITY_MARK = 'webhook_identity'


def _pre_upgrade_retry(authority, event, payload, principal):
    """The receipt of a delivery an earlier build keyed by its unsigned id header, when this request is
    that delivery retried unchanged; else None (admitted as new). ``event._webhook_pre_upgrade_key`` is
    that build's ``(chat id, request id)`` on this route; *principal* is this delivery's. Only a row an
    earlier build wrote is a candidate: every row this build writes carries ``_IDENTITY_MARK``, so none
    is ever read through a header. The row answers only when it equals *payload* in everything but its
    key, as a same-key retry is compared. Nothing is written for the match: every later retry checks
    the row again until it is pruned."""
    if event._webhook_pre_upgrade_key is None:
        return None
    chat_id, request_id = event._webhook_pre_upgrade_key
    identity = json.loads(principal.removeprefix('messaging:'))
    identity[2] = chat_id
    rows = authority_store(authority).admissions.match(
        principal_id='messaging:' + json.dumps(identity, separators=(',', ':')), request_id=request_id)
    if len(rows) != 1 or _IDENTITY_MARK in rows[0].payload['native_text_v1']:
        return None
    row = asdict(rows[0])
    if not _same_delivery(row, _keyed_as(authority, payload, row), event):
        return None
    return _duplicate(authority, event, row)


def _keyed_as(authority, payload, row):
    """A copy of *payload* under *row*'s chat id and message id, its session route recomputed for
    that chat id (a session grouping change still differs)."""
    from gateway.session_envelope import restore_native_source
    keyed = deepcopy(payload)
    envelope, retained = keyed['native_text_v1'], row['payload']['native_text_v1']
    envelope['source']['chat_id'] = retained['source']['chat_id']
    envelope['event']['message_id'] = retained['event']['message_id']
    envelope['route'] = authority.runner.session_store._generate_session_key(
        restore_native_source(keyed, authority.runner))
    return keyed


def _received_forms(payload):
    """This delivery as committed now, and as a build that left the event's control flag on committed
    it: an unchanged provider retry across that upgrade is the same delivery."""
    earlier = deepcopy(payload)
    earlier['native_text_v1']['event']['allow_gateway_control'] = True
    return payload, earlier


def finalize_webhook(authority, receipt):
    """End only the settled admitted generation, atomically with the epoch fence."""
    if receipt.status != 'terminal' or receipt.execution_generation is None:
        return False
    return authority_store(authority).runtime.end_after_settlement(
        authority.epoch, session_id=receipt.ref.session_id, admission_id=receipt.admission_id,
        generation=receipt.execution_generation, admission_epoch=receipt.authority_epoch, reason='webhook_complete')


def _route_resumes(authority, source):
    """``source``'s route opted into ``resume_session``."""
    # A conversation its chat moved past (/new, reset) is answered by the local adapter, which never resumes.
    resumes = getattr(authority.runner._adapter_for_source(source), 'resumes_session', None)
    return resumes is not None and resumes(source)


def _resumes(authority, row, source):
    """``row`` is an internal turn (completion, wake) or an operator's follow-up (app, Desktop) on a route
    that opted into ``resume_session``."""
    payload = row['payload']
    if (source is None or source.platform != Platform.WEBHOOK
            or not (payload.get('native_text_v1', {}).get('automation') or 'local_operator_v1' in payload)):
        return False
    return _route_resumes(authority, source)


async def resume_closed_webhook(authority, ref, live, first):
    """Reopen a delivery's finalized session for the internal turn about to claim it, so the turn keeps
    its history. Only ``webhook_complete`` is undone: a reset or any other end stays closed."""
    if first is None or not _resumes(authority, first, live.source):
        return
    store = authority_store(authority)

    def reopen():
        target = authority.physical_target(ref)
        row = store.sessions.get(target)
        if row is None or row.ended_at is None or row.end_reason != 'webhook_complete':
            return
        # Conditional on the stamp: a reset landing since the read above survives.
        if store.sessions.reopen_if_explicitly_closed(
                target, provenance='an internal turn of its resume_session route is about to claim it'
        ) == 'webhook_complete':
            logger.info("resuming webhook session %s on route %s", target,
                        live.source.user_id.removeprefix('webhook:'))
    await tracked_write(authority, reopen, runner=store.aio.call)


def _last_claimed(admissions, sid):
    """The settled admission whose generation *sid* holds: the only receipt finalization accepts."""
    claimed = [r for r in admissions.list(session_id=sid, pending_only=False)
               if r.status == 'terminal' and r.generation is not None]
    return max(claimed, key=lambda r: r.generation or 0, default=None)


async def close_resumed_webhook(authority, ref, row):
    """Finalize a ``resume_session`` route's session again once internal turn *row* settles, or is
    dropped before its claim; the store keeps it open while admissions are pending. Never raises into
    the drain."""
    live = authority.sessions.get(ref.session_id)
    if live is None or not _resumes(authority, row, live.source):
        return

    def close(store):
        record = _last_claimed(store.admissions, ref.session_id)
        if record is not None:
            finalize_webhook(authority, authority._receipt(asdict(record)))
    try:
        store = authority_store(authority)
        await tracked_write(authority, partial(close, store), runner=store.aio.call)
    except (*STORE_FAILURES, AuthorityRefusal):
        logger.warning("Could not close resumed webhook session %s", ref.session_id, exc_info=True)


async def close_unclaimed_webhook(authority, ref, live, claimed, first):
    """The head the session was reopened for can be dropped before its claim, so no turn closes it."""
    if not claimed and first is not None and _resumes(authority, first, live.source):
        await close_resumed_webhook(authority, ref, first)


async def recover_webhook_finalizations(authority):
    """Close settled original webhooks only after current route authorization succeeds."""
    from gateway.session_envelope import check_native_route
    from gateway.session_contract import SessionRef

    admissions = authority_store(authority).admissions
    results = {}
    for admission_id in admissions.unfinalized_webhook_admissions():
        record = admissions.get(admission_id=admission_id)
        if record is None:
            continue
        row = asdict(record)
        sid = row['target_session_id']
        try:
            envelope = row['payload']['native_text_v1']
            entry = authority.runner.session_store.lookup_by_session_key(envelope['route'])
            if entry is None or authority.logical_owner(entry.session_id) != sid:
                raise AuthorityRefusal('admission_conflict')
            adapter = authority.runner._adapter_for_source(entry.origin) if entry.origin is not None else None
            target = authority.physical_target(SessionRef(authority.profile_id, sid))
            await check_native_route(authority.runner, row['payload'], target, entry.origin, adapter)
            # On a ``resume_session`` route a later internal turn may own the generation (its close lost
            # to a restart): finalize on that turn's receipt, the delivery's own would be refused.
            if _route_resumes(authority, entry.origin):
                last = _last_claimed(admissions, sid)
                if last is not None and _resumes(authority, asdict(last), entry.origin):
                    row = asdict(last)
            results[sid] = 'finalized' if finalize_webhook(
                authority, authority._receipt(row)) else 'unchanged'
        except (KeyError, AuthorityRefusal):
            results[sid] = 'unavailable'
    return results
