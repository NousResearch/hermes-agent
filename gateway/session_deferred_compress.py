"""A /compress sent while a turn runs waits for that turn instead of being refused.

The request is authorized and parsed when it arrives and kept on the live session (one per
session; a newer one replaces it). The drain runs it at the next turn boundary, before it claims
any queued message, through ``session.mutate``'s own compress path, so it sees the turn's
reply. A bare ``/compress`` is dropped when the turn already compacted the context on its own:
compressing twice in a row only throws away more of the history.
"""
import asyncio
import contextlib
import logging

from persistence.core.errors import MUTATION_GUARD_REFUSALS, AuthorityRefusal

logger = logging.getLogger(__name__)

# How long the boundary waits for a worker that still holds the transcript, before it reports a failure.
_BUSY_RETRY_S, _BUSY_RETRIES = 0.5, 10
QUEUED_MESSAGE = '/compress queued: it runs when the current reply finishes.'


def _compactions(authority, ref, live):
    """Compactions so far: the resident agent's count, or the one a managed worker stored on the transcript."""
    from gateway.session_usage import carried_compression_count, stored_compression_count
    agent = None
    with contextlib.suppress(AttributeError, KeyError):  # a runner without an agent cache has none
        agent = authority.agent(ref)
    return max(carried_compression_count(live, agent), stored_compression_count(authority, ref))


def compress_due(live):
    """Whether an accepted compress must run before the next claim."""
    return live.deferred_compress is not None


async def defer_compress(authority, actor, ref, owner, params, live):
    """Keep *params* (an authorized compress refused only because a turn holds the session) for the
    next boundary; the caller holds ``claim_gate``. ``None`` leaves the refusal standing: a ``--preview``
    has nothing to wait for, and with no drain running nothing would reach a boundary."""
    from gateway.session_mutation_compress import compress_request
    from gateway.session_persistence import authority_persistence
    if compress_request(params['payload']).preview or live.task is None or live.task.done():
        return None
    store = authority_persistence(authority).aio
    row = await store.sessions.get(owner.session_id)
    if row is None:
        return None
    live.deferred_compress = {
        'actor': actor, 'ref': ref, 'owner': owner, 'request_id': params['request_id'], 'payload': params['payload'],
        'compactions': await store.call(_compactions, authority, owner, live)}
    authority._schedule(owner)
    # ``summary`` is what a client from before ``deferred`` prints for a finished compress.
    return {'session_id': ref.session_id, 'operation': 'compress', 'status': 'deferred', 'message': QUEUED_MESSAGE,
            'summary': {'headline': QUEUED_MESSAGE, 'token_line': '', 'note': '', 'noop': True},
            'revision': row.runtime_revision, 'execution_generation': row.runtime_generation}


def _report(result):
    """A finished compress as the ``(outcome, text)`` its viewers see."""
    summary = result.get('summary') or {}
    text = summary.get('headline') or ' '.join(result.get('lines') or ()) or 'Queued /compress complete.'
    if summary.get('aborted'):
        return 'failed', text
    return ('skipped' if result.get('status') == 'noop' else 'compacted'), text


async def _compress(authority, live, pending, store, session_id):
    """The queued compress through ``session.mutate``'s own path. A worker still letting go of the transcript is
    waited for; an edit that landed during the summary (a rename, an automatic title) costs one more summary."""
    from gateway.session_mutations import _mutate_session
    busy, conflicted = 0, None
    while True:
        row = await store.sessions.get(session_id)
        if row is None:
            raise AuthorityRefusal('not_found')
        if conflicted not in (None, row.runtime_generation):
            raise AuthorityRefusal('stale_generation')
        try:
            return await _mutate_session(authority, pending['actor'], pending['ref'], {
                'session_id': pending['ref'].session_id, 'request_id': 'deferred-compress:' + pending['request_id'],
                'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
                'operation': 'compress', 'payload': pending['payload'],
            }, commit_lock=live.mutation_lock, owner=pending['owner'])
        except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
            reason = getattr(exc, 'reason', 'session_busy')
            if reason == 'session_busy' and busy < _BUSY_RETRIES:
                busy += 1
                await asyncio.sleep(_BUSY_RETRY_S)
            elif reason == 'revision_conflict' and conflicted is None:
                conflicted = row.runtime_generation
            else:
                raise


def _publish_usage(live, session_id):
    """The context meter after a compress with no turn behind it: the new count, and no size until the next
    reply measures one. A messaging chat's compress already sent its own estimate."""
    from gateway.session_usage import carried_compression_count
    if not getattr(live, 'compacted_context', None):
        live.event_stream.publish(session_id, {'usage': {
            'compressions': carried_compression_count(live), 'context_used': 0, 'context_percent': 0,
            'context_estimated': False}}, event_type='session.usage')


async def apply_deferred_compress(authority, ref, live):
    """Run a deferred compress; the drain calls this between turns, holding neither lock. It always ends in a
    published outcome; until then it stays pending, so a storage failure in the reads here is the drain's to retry."""
    from gateway.session_persistence import authority_persistence
    if live.deferred_compress is None:
        return
    store = authority_persistence(authority).aio
    async with live.claim_gate:
        pending = live.deferred_compress
        if not pending['payload'] and await store.call(_compactions, authority, ref, live) > pending['compactions']:
            outcome, text = 'skipped', 'Queued /compress skipped: the context was already compacted during the reply.'
        else:
            await store.sessions.get(ref.session_id)  # a storage failure before the summary is the drain's to retry
            try:
                outcome, text = _report(await _compress(authority, live, pending, store, ref.session_id))
            except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
                reason = getattr(exc, 'reason', 'session_busy')
                outcome, text = 'failed', f'Queued /compress did not run: {getattr(exc, "detail", None) or reason}'
            except Exception:  # health: allow BLE001 -- runs before the claim: escaping would wedge the drain
                logger.exception('Deferred compress on %s failed', ref.session_id)
                outcome, text = 'failed', 'Queued /compress failed; run /compress again.'
        live.deferred_compress = None
    if outcome == 'compacted':
        _publish_usage(live, ref.session_id)
    live.event_stream.publish(ref.session_id, {'kind': 'compacted', 'outcome': outcome, 'text': text},
                              event_type='status.update')
