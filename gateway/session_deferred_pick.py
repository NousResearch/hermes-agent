"""A model or reasoning pick on a session with a running turn lands for the next turn (RT-12, MP-24).

The pick is authorized and validated when it arrives, kept durably in ``state_meta`` (latest pick
wins, survives an owner restart), and committed through ``session.mutate``'s own writer by the
drain at the next claim boundary, when nothing is executing. The running turn keeps its route.
A level rides in the same slot beside the model pick and commits first, as ``apply_pending_reasoning``
runs before a model pick: a level picked with a later model pick wins, a later level replaces it.

A pick of the local model that leaves another route is never dropped (``_hold_for_local``): what the user types
next is meant for that model. Until the pick commits or a newer one replaces it, every turn stops with a message
instead of running on the previous model, whatever kept the pick from committing.
"""
import asyncio
import logging
from dataclasses import asdict

from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


def defer_pick(authority, actor, ref, params):
    """Record *params* (an authorized ``model`` or ``reasoning`` mutation refused only because a turn
    is running).

    Blocking SQLite: callers run it off the event loop. Acceptance writes the request's durable
    mutation receipt in the same transaction, so an exact retry returns this result instead of
    overwriting a newer pick, and the stored pick carries a stable application id."""
    from gateway.session_persistence import authority_persistence
    from persistence.authority.runtime import DeferredPick, mutation_receipt_key, parse_mutation
    operation = params.get('operation', 'model')
    parse_mutation(operation, params['payload'])
    shown = None
    if operation == 'model':
        from gateway.session_mutation_model import configured_default, is_model_reset
        if is_model_reset(params['payload']):  # a queued reset shows the default it adopts, not "reset"
            shown = configured_default(authority)[0]
    key, digest = mutation_receipt_key(actor.subject, ref.session_id, params['request_id'], operation=operation,
                                       payload=params['payload'], expected_revision=params.get('expected_revision'),
                                       expected_generation=params.get('expected_generation'))
    result = authority_persistence(authority).runtime.defer_model_pick(
        authority.epoch, key=key, digest=digest, session_id=ref.session_id, pick=DeferredPick(
            operation=operation, principal_id=actor.subject, request_id=params['request_id'], payload=params['payload'],
            shown=shown))
    return result


async def reask_on_attach(authority, ref, live):
    """A guarded pick asked only the viewers present at its boundary (and an owner restart drops
    the stream): a newly attached viewer gets the ask again, re-checked at the next boundary."""
    from gateway.session_persistence import authority_persistence
    # The store's own pool: an attach must not queue behind slow work on asyncio.to_thread's shared one.
    stored = await authority_persistence(authority).aio.runtime.deferred_pick(ref.session_id)
    if stored is not None and 'awaiting_confirm' in stored.pick:
        live.reask_pick = True
        authority._schedule(ref)


def _is_local(authority, live, payload):
    """Whether the pick *payload* takes the chat from another route to the managed local model."""
    from gateway.session_local import load_profile_config
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_for_source
    from hermes_cli.providers import LLAMACPP_ALIASES, managed_local_identity, pick_moves_to_local
    try:
        policy = policy_for_source(authority.runner, live.source)
        block = policy.effective(authority, secrets=False)[0].get('model') or {}
        current = managed_local_identity(str(block.get('provider') or ''), str(block.get('base_url') or ''))
        if current in LLAMACPP_ALIASES and block.get('base_url'):  # the managed server, or the user's own address?
            from gateway.session_mutation_model import _current_route
            current = _current_route(authority, live, policy)[1].provider
        return pick_moves_to_local(payload['model'], payload.get('provider', ''), current,
                                   load_profile_config(authority_persistence(authority).scope.profile_dir))
    except Exception:
        # Unknown is not "remote": the previous model must not get text that may be meant for the local one.
        logger.exception('Could not tell where the pending pick of %s leads', payload.get('model'))
        return True


def _hold_for_local(authority, live, payload, error):
    """Keep turns off the committed route while the local pick *payload* has not replaced it. False for any
    other pick: that one leaves the chat on the model it had."""
    if not _is_local(authority, live, payload):
        live.local_pick = None
        return False
    error.waiting_model = '' if payload['model'] == 'reset' else payload['model']
    live.local_pick = (payload, error)
    return True


def refuse_local_pick_pending(authority, live):
    """For what runs on the chat's route outside its turns (a side question): raise while a local pick waits,
    also one made during the reply that still runs."""
    from gateway.session_persistence import authority_persistence
    from hermes_cli.runtime_provider_custom import LocalPickPendingError
    if live.local_pick is not None:
        raise live.local_pick[1]
    stored = authority_persistence(authority).runtime.deferred_pick(live.source.chat_id)
    if stored is not None and 'application_id' in stored.pick and _is_local(authority, live, stored.pick['payload']):
        raise LocalPickPendingError()


async def _commit(authority, ref, entry, operation, prepare=None):
    """Commit the deferred *entry* as an *operation* mutation. Returns None while a worker still holds
    the transcript (the pick waits for the next boundary), else the mutation's result."""
    from gateway.session_mutations import write_mutation
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import MUTATION_GUARD_REFUSALS
    store = authority_persistence(authority)
    if await store.aio.runtime.has_mutation_receipt(entry['principal_id'], ref.session_id, entry['application_id']):
        return {'status': 'replayed'}  # committed before a restart, not yet removed: never apply it twice
    row = await store.aio.sessions.get(ref.session_id)
    params = {'session_id': ref.session_id, 'request_id': entry['application_id'],
              'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
              'operation': operation, 'payload': entry['payload']}
    try:
        return await write_mutation(authority, ref, params, None, principal_id=entry['principal_id'], prepare=prepare)
    except MUTATION_GUARD_REFUSALS:
        return None
    except AuthorityRefusal as exc:
        if exc.reason == 'session_busy':
            return None
        result = {'session_id': ref.session_id, 'operation': operation, 'status': 'refused', 'reason': exc.reason}
        if exc.reason in {'provider_reauth_required', 'model_resolution_failed'} and exc.field:
            result['field'] = exc.field
        if exc.detail and (exc.field == 'payload.effort' or exc.reason in {
                'provider_reauth_required', 'model_resolution_failed'}):
            result['detail'] = exc.detail
        return result
    except Exception:
        # Resolving the pick failed (provider auth, catalog, resolver crash). This runs before the
        # claim, so letting it escape would kill or wedge the drain on the same pick forever.
        logger.exception('Deferred %s pick on %s failed to resolve', operation, ref.session_id)
        return {'session_id': ref.session_id, 'operation': operation, 'status': 'refused',
                'reason': operation + '_resolution_failed'}


async def _commit_level(authority, ref, raw, pick, live):
    """Commit the level deferred in *pick* (stored as *raw*) and drop it from the slot. Returns the
    remaining slot value, or None when nothing is left or a worker still holds the transcript."""
    from gateway.session_persistence import authority_persistence
    result = await _commit(authority, ref, pick.pop('reasoning'), 'reasoning')
    if result is None:
        return None
    if result.get('status') == 'refused':
        logger.warning('Deferred reasoning pick on %s not applied: %s', ref.session_id, result['reason'])
        live.event_stream.publish(ref.session_id, result, event_type='session.updated')
    runtime = authority_persistence(authority).aio.runtime
    if 'application_id' not in pick:
        await runtime.forget_deferred_pick(ref.session_id, stored=raw)
        return None
    return await runtime.replace_deferred_pick(ref.session_id, stored=raw, pick=pick)


async def adopt_configured_model(authority, ref, live):
    """A chat created before its profile had a model takes the configured one, once, as ``/model reset``
    does: committed before its next turn, so a later change of the profile's default never moves it."""
    from uuid import uuid4
    from gateway.config import Platform
    from gateway.session_local_migration import bot_chat_row
    from gateway.session_local_recovery import local_adapter_map
    from gateway.session_mutation_model import awaits_first_model, configured_default
    from gateway.session_persistence import authority_persistence
    from hermes_cli.anon_auth import GUEST_MODEL
    # The published policy: an ordinary chat's turn reads nothing more here.
    policy = getattr(local_adapter_map(authority).get(Platform.LOCAL), 'policies', {}).get(live.source.chat_id)
    if policy is None or not awaits_first_model(policy):
        return
    store = authority_persistence(authority)
    row = await store.aio.sessions.get(ref.session_id)
    # Already served: by a model, or by an endpoint configured without naming one (a branch inherits its prompt).
    # The trial answering in the meantime is not a choice: that chat still takes the first configured model.
    if bot_chat_row(row) or (row.model != GUEST_MODEL and (row.model or row.system_prompt_hash or row.api_call_count)):
        return
    model, provider = await asyncio.to_thread(configured_default, authority)
    if not model or (model == GUEST_MODEL and provider in {'', 'nous'}):  # another endpoint may serve that name
        return
    owner = await store.aio.bindings.receipt(ref.session_id)
    result = await _commit(authority, ref, {
        'principal_id': owner.principal_id, 'application_id': 'configured-model:' + uuid4().hex,
        'payload': {'model': 'reset'}}, 'model')
    if result is not None and result.get('status') == 'refused':
        logger.warning('Session %s did not take the configured model: %s', ref.session_id, result['reason'])
        _hold_for_local(authority, live, {'model': 'reset'}, _refusal(result))


async def leave_trial(authority, ref, live):
    """A chat created on the welcome trial becomes an ordinary one on the first route off it (the default its
    profile names, or an earlier build's pick that still holds): committed before that turn sends anything."""
    from uuid import uuid4
    from gateway.config import Platform
    from gateway.session_local_migration import trial_chat
    from gateway.session_local_recovery import local_adapter_map
    from gateway.session_persistence import authority_persistence
    # The published policy: a chat that follows nothing reads nothing more here.
    policy = getattr(local_adapter_map(authority).get(Platform.LOCAL), 'policies', {}).get(live.source.chat_id)
    if policy is None or not policy.follows_profile or not await asyncio.to_thread(
            trial_chat, authority, ref.session_id, policy):
        return
    store = authority_persistence(authority)
    stored = await store.aio.runtime.deferred_pick(ref.session_id)
    if stored is not None and 'application_id' in stored.pick:
        return  # the user's own pick still waits (for its confirmation), and a commit here would drop it
    owner = await store.aio.bindings.receipt(ref.session_id)
    result = await _commit(authority, ref, {
        'principal_id': owner.principal_id, 'application_id': 'leave-trial:' + uuid4().hex,
        'payload': {'model': policy.model}}, 'model', prepare=_prepare_leave)
    if result is not None and result.get('status') == 'refused':
        logger.warning('Session %s could not leave the trial: %s', ref.session_id, result['reason'])


async def _prepare_leave(authority, _live, _payload, prepared):
    from gateway.session_policy import restore_policy
    from gateway.session_policy_refresh import leave_trial_policy
    receipt = prepared['snapshot']['receipt']
    policy = await asyncio.to_thread(
        leave_trial_policy, authority, receipt['session_id'], restore_policy(receipt['policy']))
    return {'status': 'noop'} if policy is None else dict(prepared, policy=asdict(policy))


def _refusal(result):
    """Why a local pick did not commit, as the error its next turn stops with."""
    from hermes_cli.runtime_provider_custom import local_pick_error
    return local_pick_error(result.get('field'), result.get('detail', ''))


async def apply_deferred_pick(authority, ref, live, first=None):
    """What the session takes on at a turn boundary: a deferred pick, else (with a *first* turn to claim) a
    trial chat's way off the trial. The drain calls this under the claim gate and mutation lock, before
    claiming, so no turn is running."""
    await _apply_pick(authority, ref, live, first)
    if first is not None:
        await leave_trial(authority, ref, live)


async def _apply_pick(authority, ref, live, first):
    """Commit a deferred pick. A pick that no longer resolves is dropped and announced, unless it was for the
    local model (``_hold_for_local``). Its storage steps run on the store's own pool, so the claim never queues
    behind asyncio.to_thread's shared one."""
    from gateway.session_persistence import authority_persistence
    from hermes_cli.runtime_provider_custom import LocalPickPendingError
    store = authority_persistence(authority)
    stored = await store.aio.runtime.deferred_pick(ref.session_id)
    if stored is None or 'application_id' not in stored.pick:
        live.local_pick = None  # else it holds until this boundary's outcome: viewers read the chat's model from it
        # An explicit pick that waits wins.
        await adopt_configured_model(authority, ref, live)
    if stored is None:
        return
    raw = stored.stored
    pick = dict(stored.pick)

    def hold(error):
        shown = live.local_pick and live.local_pick[0]
        if not _hold_for_local(authority, live, pick['payload'], error):
            return False
        if shown != pick['payload']:
            # A turn that stops here builds no agent, so nothing else tells viewers which model the chat waits
            # for. Once: a repeat after the stopped turn makes Desktop reload the chat and drop its error card.
            from gateway.session_local import publish_local_session_info
            publish_local_session_info(authority, ref)
        return True
    # A separately queued Persistent pick is meaningful only on the destination model.
    # The model writer keeps a separate level in the durable slot until its own commit.
    target_first = ('application_id' in pick and
                    pick.get('reasoning', {}).get('payload', {}).get('effort') == 'persistent')
    if 'reasoning' in pick and not target_first:
        raw = await _commit_level(authority, ref, raw, pick, live)
        if raw is None:
            if 'application_id' in pick:
                hold(LocalPickPendingError())
            return
    if 'awaiting_confirm' in pick:
        # Asked; the user's confirmed (or a newer) selection supersedes it. A message held back by a local
        # pick asks again.
        if not live.reask_pick and not (hold(LocalPickPendingError()) and first is not None):
            return
        # Asked again for a newly attached viewer: re-prepared under the current fences, so a guard
        # that still applies mints a fresh token (the stored one is never replayed as consent).
        pick = {k: v for k, v in pick.items() if k != 'awaiting_confirm'}
    live.reask_pick = False
    result = await _commit(authority, ref, pick, 'model')
    if result is None:
        hold(LocalPickPendingError())
        return
    if result.get('status') == 'confirmation_required':
        # A guarded target (cost / data policy / large context): nothing was written. The pick stays
        # pending, marked as asked, and the owner's confirmation exchange goes to every viewer; the
        # confirmed resend (``payload.confirm``) commits it through session.mutate.
        await store.aio.runtime.mark_deferred_pick_asked(ref.session_id, stored=raw, confirm=result['confirm'])
        local = hold(LocalPickPendingError())
        if local and first is not None:
            # The turn this holds back moves the revision the token is bound to: ask once it ended.
            live.reask_pick = True
            return
        current = await store.aio.sessions.get(ref.session_id)
        provider = current.model_config.get('provider') if current else None
        # The committed selection rides along, so a viewer that declines paints it back; not over a local
        # pick, which keeps holding the chat's messages.
        committed = {} if local else {
            'committed_model': current.model if current else None,
            **({'committed_provider': provider} if provider else {})}
        live.event_stream.publish(ref.session_id, {**result, 'payload': pick['payload'], **committed},
                                  event_type='session.updated')
        return
    if target_first and result.get('status') != 'refused':
        remaining = await store.aio.runtime.deferred_pick(ref.session_id)
        if remaining and remaining.pick.get('reasoning') == pick['reasoning']:
            await _commit_level(authority, ref, remaining.stored, dict(remaining.pick), live)
        return
    if result.get('status') == 'refused' and hold(_refusal(result)):
        logger.warning('Local model pick on %s waits: %s', ref.session_id, result.get('reason'))
        return
    await store.aio.runtime.forget_deferred_pick(ref.session_id, stored=raw)
    live.local_pick = None
    if result.get('status') == 'refused':
        logger.warning('Deferred model pick on %s not applied: %s', ref.session_id, result.get('reason'))
        # Named for the viewers that showed "applies from your next message": the target that was
        # refused, and the committed model they must show again.
        current = await store.aio.sessions.get(ref.session_id)
        provider = current.model_config.get('provider') if current else None
        live.event_stream.publish(ref.session_id, {
            **result, 'target_model': pick['payload']['model'], 'target_provider': pick['payload'].get('provider'),
            'model': current.model if current else None,
            **({'provider': provider} if provider else {})}, event_type='session.updated')
