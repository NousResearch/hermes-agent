"""Profile forwarding through the canonical owner, with exact conversation identity."""
import asyncio
from contextvars import ContextVar
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
import logging
from pathlib import Path

from gateway.session_contract import SessionRef, Submission
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
_forward_identity = ContextVar('a2a_forward_identity', default=None)


def build_forward_policy(params, config, *, private_secrets):
    """Only the forwarding handler can mint this policy, never session.create JSON."""
    from gateway.session_policy import build_policy
    identity = _forward_identity.get()
    if identity is None or set(params) != {'source', 'request_id'}:
        raise AuthorityRefusal('invalid_params')
    policy = build_policy(dict(params, source='cli'), config, private_secrets=private_secrets)
    request = json.loads(policy.request_json)
    request.update(source='a2a', a2a_identity=identity)
    return replace(policy, source='a2a', platform='a2a', request_json=json.dumps(request, sort_keys=True))


def is_forward_policy(policy):
    if policy is None or policy.source != 'a2a' or policy.platform != 'a2a':
        return False
    try:
        request = json.loads(policy.request_json)
        identity = request['a2a_identity']
        return (request['source'] == 'a2a' and isinstance(identity, list) and len(identity) == 4
                and all(isinstance(value, str) for value in identity))
    except (ValueError, KeyError, TypeError):
        return False


def forward_author(policy):
    """The authenticated peer wrote a forwarded turn, not the local principal hosting it."""
    if not is_forward_policy(policy):
        return None
    peer = json.loads(policy.request_json)['a2a_identity'][2]
    return {'id': peer, 'name': peer, 'is_bot': True}


def storage_source(store, source, session_id, fallback):
    """Retain the owner's creation label when its LOCAL transport refreshes peer metadata (*store*: a storage
    interface handle)."""
    from gateway.config import Platform
    if source.platform != Platform.LOCAL:
        return fallback
    if not str(source.chat_id).startswith('local-'):
        # An adopted pre-authority row keeps its historical id as the route (session_local_migration).
        if not store.bindings.binding_marks(str(source.chat_id)).legacy:
            return fallback
    receipt = store.bindings.receipt(source.chat_id)
    if session_id not in receipt.lineage:
        raise AuthorityRefusal('admission_conflict')
    # Producer labels (a2a, cron, kanban, bot_room, ``--source tool``, finite ``oneshot`` runs) survive the
    # refresh: pickers filter on them (kanban/tool/oneshot hidden, cron in its own section). Interactive
    # surfaces keep the transport's ``local``, outside the state-owned stale-open sweeps keyed on cli/tui/acp.
    label = receipt.policy['source']
    # An adopted pre-authority row (main's cli/tui/gui history) keeps the label main wrote: its
    # ``sessions list --source``, ``-c`` and stale-open sweeps key on it, as they did before the upgrade.
    # That is the adopted row's own label, which adoption never rewrites: the policy's creation source
    # folds main's ``desktop`` into ``gui``, so a Desktop chat (a Bot Chat) was re-sourced on its first turn.
    if receipt.legacy_session_id is not None:
        root = store.sessions.get(receipt.legacy_session_id)
        return (root.source if root is not None else None) or label
    from gateway.session_policy import STORED_AS_LOCAL
    return fallback if label in STORED_AS_LOCAL else label


async def forward(connection, params):
    authority, actor = connection.authority, connection.actor
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if not {'session:create', 'session:submit', 'session:read'} <= actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    fields = {'agent', 'tenant', 'peer', 'context_id', 'input_id', 'text'}
    if (set(params) != fields or any(not isinstance(params[k], str) for k in fields)
            or any(not params[k] for k in fields - {'tenant'})
            or any(len(params[k]) > 1024 for k in fields - {'text'})
            or len(params['text']) > 1_048_576):
        raise AuthorityRefusal('invalid_params')
    identity = [params[k] for k in ('agent', 'tenant', 'peer', 'context_id')]
    key = 'a2a:' + hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_local import commit_local_session, stage_local_session
    from gateway.session_runtime_workers import tracked_write
    from persistence.authority.bindings import generation_request_id
    from persistence.authority.runtime import LocalGenerations, PinnedIdentity
    # A context whose session the user deleted continues on its next generation (the deleted id
    # stays retired). An exact retry of an input the deleted session took stays on it and is
    # refused there, never run again.
    store = authority_persistence(authority)
    pick = store.runtime.first_generation(
        LocalGenerations(profile_id=authority.profile_id, principal_id=actor.subject, base_request_id=key),
        pinned=PinnedIdentity(principal_id=actor.subject, request_id=params['input_id']))
    sid, key = pick.session_id, generation_request_id(key, pick.generation)
    authority._require_admission_open()
    if store.sessions.get(sid) is not None:
        receipt = store.bindings.receipt(sid)
        try:
            stored = json.loads(receipt.policy['request_json'])
        except (KeyError, TypeError, ValueError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        if not isinstance(stored, dict):
            raise AuthorityRefusal('storage_unavailable')
        if stored.get('a2a_identity') != identity:
            raise AuthorityRefusal('admission_conflict')
        ref = restore_local_session(authority, sid)
    else:
        # Historical `a2a-{agent}-{slug}` titles discarded peer/tenant identity and collapsed
        # context characters, and those `hermes chat --source a2a` rows stored no origin, so a
        # titled row never proves it belongs to this exact conversation. Never adopt or retitle
        # it (that would hand one peer another's history), and never refuse every peer whose
        # slug collides: start this identity's own canonical session and leave the old row be.
        from plugins.platforms.a2a.adapter import _safe_context_slug
        title = f'a2a-{params["agent"]}-{_safe_context_slug(params["context_id"])}'
        legacy = store.sessions.get_by_title(title)
        if legacy is not None:
            logger.warning('A2A: pre-authority session %s titled %r has no peer identity; '
                           'forwarding into a new session instead of adopting it', legacy.session_id, title)
        token = _forward_identity.set(identity)
        try:
            ref = stage_local_session(authority, actor, {'source': 'a2a', 'request_id': key})
        finally:
            _forward_identity.reset(token)
        if isinstance(ref, dict):  # the creation commit runs off the owner loop (N90); a duplicate converges
            await tracked_write(authority, partial(commit_local_session, store, epoch=authority.epoch, receipt=ref))
            ref = restore_local_session(authority, ref['session_id'])
    if ref.session_id not in connection.subscriptions:
        await connection.resume(ref, {})
    receipt = await authority.submit(actor, Submission(params['input_id'], ref, {'text': params['text']}, 'queue'))
    from gateway.session_results import admission_result
    saved = admission_result(store, receipt.admission_id)
    return dict(asdict(receipt), session_id=ref.session_id,
                result=saved['result'] if saved is not None else None)


async def forward_to_owner(home, *, agent, tenant, peer, context_id, input_id, text, timeout):
    """Transport-only caller; a timeout never cancels or re-identifies accepted work."""
    from hermes_cli.gateway_client import (GATEWAY_WS_PROTOCOL, GatewayClient, GatewayClientError,
        _session_ticket, gateway_owner_keepalive, gateway_ws_target)
    from hermes_cli.gateway_runtime import ensure_gateway_runtime
    from websockets.asyncio.client import connect
    home = await asyncio.to_thread(Path(home).resolve)
    async with asyncio.timeout(timeout):
        ready = await asyncio.to_thread(ensure_gateway_runtime, home)
        if ready.state != 'ready' or ready.endpoint is None:
            raise GatewayClientError(f'gateway_{ready.state}:{ready.reason_code or "not_ready"}')
        ticket = await asyncio.to_thread(_session_ticket, home, ready.endpoint)
        url, protocols = gateway_ws_target(ready.endpoint, ticket)
        # Loopback authority dial: never through HTTP(S)_PROXY (websockets>=14 honours it by default).
        async with connect(url, subprotocols=protocols, open_timeout=10, max_size=8 * 1024 * 1024,
                           proxy=None, **gateway_owner_keepalive(url)) as ws:
            if ws.subprotocol != GATEWAY_WS_PROTOCOL:
                raise GatewayClientError('gateway_protocol_mismatch')
            async with GatewayClient(ws) as client:
                params = dict(agent=agent, tenant=tenant, peer=peer, context_id=context_id, input_id=input_id, text=text)
                backoff = .25
                while True:
                    receipt = await client.rpc('a2a.forward', **params)
                    if receipt['status'] == 'unknown':
                        raise GatewayClientError('unknown_execution')
                    if receipt['status'] == 'terminal':
                        return receipt
                    # The forward subscribed this socket to the session: wait for the admission's
                    # completion frame, re-reading the exact durable receipt on a backed-off
                    # safety tick (a frame lost to a replay gap) instead of a fixed 100 ms poll.
                    try:
                        async with asyncio.timeout(backoff):
                            await _completion(client, receipt['admission_id'])
                    except TimeoutError:
                        backoff = min(backoff * 2, 5.0)


async def _completion(client, admission_id):
    """Consume projections until this admission's completion frame; a transport error raises."""
    while True:
        event = await client.events.get()
        if isinstance(event, Exception):
            raise event
        frame = event.get('params') or {}
        if frame.get('type') == 'message.complete' and (frame.get('payload') or {}).get('admission_id') == admission_id:
            return
