"""Context controls for one hosted member. Never accept a caller-selected session."""
import asyncio
from dataclasses import dataclass
import hashlib
from pathlib import Path

from gateway.session_authorities import async_owner_scope, authority_for_home
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_hosted_rpc import hosted_session_ref
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal, MUTATION_GUARD_REFUSALS, busy_refusal


@dataclass(frozen=True)
class MemberTarget:
    authority: object
    actor: SessionActor
    ref: SessionRef
    owner: object


def _require_serving(*authorities):
    if any(getattr(a, 'retiring', False) or getattr(a, 'retired', False) for a in authorities):
        raise AuthorityRefusal('runtime_coordination_required')


def member_target(service, method, params):
    """Run on the room owner, after the group control's capability and owner checks."""
    room_id, member_id, profile = (params.get(k) for k in ('room_id', 'member_id', 'member_profile'))
    if not all(isinstance(v, str) and v.strip() for v in (room_id, member_id, profile)):
        raise AuthorityRefusal('invalid_params')
    compress = method == 'groups.member.compress'
    if compress and (not isinstance(params.get('version'), str) or not params['version']):
        raise AuthorityRefusal('invalid_params')

    source = service.authority
    _require_serving(source)
    home = service.profile_homes().get(profile)
    if home is None:
        raise AuthorityRefusal('permission_denied')
    # Use the same current, local membership and owner check as hosted execution.
    # An offline profile or a peer never falls back to the room's own profile.
    selector = dict(room_id=room_id, member_id=member_id, profile=profile)
    claim = service.attest(selector, method, {'_target_home': str(home)})
    if compress:
        status = service.status(room_id)
        if status['working'] or status['blocked'] or status['pending_actions']:
            raise AuthorityRefusal('session_busy')

    if home == Path(source.profile_id):
        authority = source
        actor = SessionActor(claim['owner'], source.profile_id, frozenset({'session:read', 'session:control'}),
                             'hosted:' + room_id + ':' + member_id)
    else:
        from gateway.session_hosted_transport import _principal
        authority = authority_for_home(source.runner, home)
        if authority is None or Path(authority.profile_id) != home:
            raise AuthorityRefusal('runtime_coordination_required')
        actor = _principal(authority, dict(source_home=str(Path(source.profile_id)), owner=claim['owner']))
    _require_serving(authority)
    _, ref = hosted_session_ref(actor, room_id, member_id, profile)
    return MemberTarget(authority, actor, ref, source)


def _snapshot(target):
    from gateway.session_policy import restore_policy
    store = authority_persistence(target.authority)
    sid = target.ref.session_id
    row = store.sessions.get(sid)
    if row is None:
        return None
    if row.source != 'bot_room' or restore_policy(store.bindings.receipt(sid).policy).source != 'bot_room':
        raise AuthorityRefusal('permission_denied')
    # Bind a confirmation to the exact logical owner and its current compression
    # tip. Nothing here is a session id that can be passed to a private chat.
    tip = store.lineage.tip(sid)
    transcript = store.messages.conversation_revision(tip).as_tuple()
    stamp = f'{sid}:{tip}:{row.runtime_revision}:{row.runtime_generation}:{transcript}'
    return row, hashlib.sha256(stamp.encode()).hexdigest()


async def run_member_control(target, version):
    from gateway.session_mutations import mutate_session
    from gateway.session_tui_reads import context_breakdown
    from gateway.session_usage import snapshot_usage
    authority, actor, ref = target.authority, target.actor, target.ref
    async with async_owner_scope(authority):
        _require_serving(target.owner, authority)
        snapshot = await asyncio.to_thread(_snapshot, target)
        _require_serving(target.owner, authority)
        if snapshot is None:
            if version is not None:
                raise AuthorityRefusal('not_found')
            return {'usage': None}
        row, current = snapshot
        await authority.resolve(actor, ref)
        _require_serving(target.owner, authority)
        if version is None:
            data = await context_breakdown(target, ref, {'session_id': ref.session_id})
            _require_serving(target.owner, authority)
            used = data.get('context_used') or data.get('estimated_total')
            if not used:
                return {'usage': None}
            # Same live / stored cache reading as a session resume. Do not send
            # the rest of the snapshot (account allowance, provider, etc.).
            stats = await asyncio.to_thread(snapshot_usage, authority, ref, authority.agent(ref))
            _require_serving(target.owner, authority)
            return {'usage': {
                'cache_hit_pct': (stats or {}).get('cache_hit_pct'),
                'context_used': used, 'context_max': data.get('context_max') or 0,
                'context_estimated': not data.get('context_used') or bool(data.get('context_estimated')),
                # Only the native meter's category counts and presentation metadata.
                # Never forward the context file manifest or other session details.
                'categories': [
                    {key: category[key] for key in ('id', 'label', 'color', 'tokens')}
                    for category in data.get('categories', [])
                ],
                'version': current,
            }}
        if version != current:
            raise AuthorityRefusal('revision_conflict')
        try:
            result = await mutate_session(authority, actor, ref, {
                'session_id': ref.session_id, 'request_id': 'room-compress:' + version,
                'operation': 'compress', 'payload': {},
                'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
            })
        except MUTATION_GUARD_REFUSALS as exc:
            raise busy_refusal(exc) from exc
        return {'changed': result.get('status') != 'noop'}
