"""API run controls resolve durable claims, never adapter agent/task ownership."""
from dataclasses import asdict

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_results import admission_result
from persistence import STORE_FAILURES, AuthorityRefusal


def _authority(adapter):
    """The routed profile's authority: ``/p/<profile>/`` middleware already entered its scope."""
    from gateway.session_authorities import active_authority
    return active_authority(adapter.gateway_runner)


# Malformed input is 400 and a retryable refusal 503; every other reason (ownership, generation,
# identity) keeps the documented 409, as /v1/runs clients already branch on it. ``chain_moved``: a
# chain's lookup went stale before its bind (``bind_api_steps``); a retry looks it up again.
_STORE_ERROR_STATUS = {'invalid_params': 400, 'runtime_draining': 503, 'storage_unavailable': 503,
                       'chain_moved': 503}


def store_error_response(_openai_error, exc):
    """A refused store call -> HTTP: a refusal (``AuthorityRefusal``) keeps its reason;
    any other failure (writer patience exhausted, I/O) is ``storage_unavailable``."""
    from aiohttp import web
    reason = exc.reason if isinstance(exc, AuthorityRefusal) else 'storage_unavailable'
    if reason == 'admission_queued':
        # Accepted and still queued for the next owner, so not retryable: no Retry-After, and
        # x-should-retry tells the OpenAI/Anthropic SDKs not to retry the 503 on their own.
        return web.json_response(_openai_error(str(exc), err_type='server_error', code=reason), status=503,
                                 headers={'x-should-retry': 'false'})
    status = _STORE_ERROR_STATUS.get(reason, 409)
    return web.json_response(_openai_error(reason, code=reason), status=status,
                             headers={'Retry-After': '1'} if status == 503 else None)


async def continued_session(adapter, session_id, request_id=None):
    """``continued_api_session`` for an HTTP door, before its response starts -> ``(session_id,
    None)`` or ``(session_id, error response)``: a busy or unreadable store is the retryable 503
    ``storage_unavailable`` (``store_error_response``), as for the header-less chat lookup."""
    import asyncio
    import sqlite3
    from gateway.platforms.api_server import _openai_error
    from gateway.session_api import continued_api_session
    try:
        return await asyncio.to_thread(
            continued_api_session, adapter.gateway_runner, session_id, request_id), None
    except (AuthorityRefusal, sqlite3.Error, OSError, *STORE_FAILURES) as exc:
        return session_id, store_error_response(_openai_error, exc)


def run_admission(adapter, run_id):
    authority = _authority(adapter)
    if authority is None:
        return None
    # A streaming completion's public run id names its admission through the in-memory binding
    # its own request holds; every other run id is the admission's durable request id.
    alias = getattr(adapter, '_run_admission_aliases', {}).get(run_id)
    column, value = ('admission_id', alias) if alias else ('request_id', run_id)
    from gateway.platforms.api_server_store import authority_store
    rows = authority_store(authority).admissions.match(principal_id='api', **{column: value})
    if len(rows) > 1:
        raise AuthorityRefusal('admission_conflict')
    return (authority, asdict(rows[0])) if rows else None


def _steer_evidence(store, row, saved):
    """What the text of a run steered into another run's turn (``if_busy: steer``) reached once that
    turn ended ``interrupted``: it never runs again, so a poller must not take its ``cancelled`` for
    "never sent" and resend it. Reads the exact durable ``steer_evidence`` recorded by the authority
    (``consumed``, ``needs_confirmation``, or ``unknown``) when present, falling back to ``unknown``
    for a shared-claim transfer without an evidence row; ``None`` for any other run."""
    if (row['status'], row['outcome']) != ('terminal', 'interrupted') or saved or row['generation'] is None:
        return None
    evidence = store.admissions.steer_evidence(admission_id=row['admission_id'])
    if evidence is not None:
        return evidence
    rows = store.admissions.list(session_id=row['target_session_id'], pending_only=False)
    shared = any(other.admission_id != row['admission_id'] and other.owner_epoch == row['owner_epoch']
                 and other.generation == row['generation'] for other in rows)
    return 'unknown' if shared else None


def _lost_room_turn(row, saved):
    """A room's turn that was running when this gateway died, settled at startup without a result
    (``session_unattended_unknown``): it may have acted and never runs again."""
    from gateway.session_unattended_unknown import is_room_member_turn
    return ((row['status'], row['outcome']) == ('terminal', 'interrupted') and not saved
            and row['generation'] is not None and is_room_member_turn(row))


def run_projection(adapter, run_id):
    owned = run_admission(adapter, run_id)
    if owned is None:
        return None
    authority, row = owned
    # ``unknown`` is not terminal: later turns wait for POST /v1/runs/{id}/resolve-unknown, and
    # ``interrupted`` is in TERMINAL_STATUSES, so a poller would stop at a paused head.
    status = {'queued': 'queued', 'started': 'running', 'unknown': 'unknown', 'terminal': row['outcome']}.get(row['status'])
    if row['status'] == 'terminal' and row['outcome'] in ('steering', 'steered'):
        # ``if_busy: steer``: the text rides the running turn (``steering``), then settles with it.
        status = 'running' if row['outcome'] == 'steering' else 'completed'
    from gateway.platforms.api_server_store import authority_store
    saved = admission_result(authority_store(authority), row['admission_id'])
    result = saved.get('result', {}) if saved else {}
    if row['status'] == 'terminal' and row['outcome'] != 'steering':
        if row['outcome'] == 'interrupted':
            status = 'cancelled'
        elif saved:
            # The run SSE's own mapper over the one turn-outcome owner, so polling reports what
            # the stream did for the same receipt (an iteration-budget handoff settles
            # `completed` but is a failed run). A committed failure is never read back as success.
            from gateway.platforms.api_server_runs import terminal_run_status
            mapped = terminal_run_status(result)[0]
            status = 'failed' if row['outcome'] == 'failed' and mapped == 'completed' else mapped
    pending, progress = [], {}
    live = authority.sessions.get(row['target_session_id'])
    if live is not None and row['status'] == 'started':
        progress = live.event_stream.progress_for(row['generation'])
        pending = list(live.controls.snapshot(row['target_session_id'], row['generation']))
        if any(prompt.get('kind') == 'approval' for prompt in pending):
            status = 'waiting_for_approval'  # the documented run state main's run store reports
    evidence = _steer_evidence(authority_store(authority), row, saved)
    if evidence is not None:
        progress = {**progress, 'steer_evidence': evidence}
    if _lost_room_turn(row, saved):
        # Not a Stop: the room shows why its turn ended. Every room home reads ``interrupted`` as failed.
        status, progress = 'interrupted', {**progress, 'error': 'member gateway restarted'}
    return {**progress, 'pending_controls': pending, 'run_id': run_id, 'status': status, 'session_id': row['target_session_id'],
            'admission_id': row['admission_id'], 'execution_generation': row['generation'],
            'output': result.get('final_response', ''), 'usage': saved.get('usage', {}) if saved else {}}


async def send_clarify(adapter, *, chat_id, **kwargs):
    from gateway.platforms.base import SendResult
    authority = _authority(adapter)
    if authority is None or chat_id not in authority.sessions:
        return SendResult(success=False, error='No canonical API session')
    handle = authority._handle(SessionRef(authority.profile_id, chat_id))
    if handle.execution_state != 'running':
        return SendResult(success=False, error='No active API execution')
    # TurnRunner registers the shared prompt after this ACK; HTTP polling and WS
    # subscribers consume that projection rather than an adapter-local message.
    return SendResult(success=True, message_id=kwargs['clarify_id'])


async def respond_run(adapter, run_id, body, *, kind):
    import uuid
    owned = run_admission(adapter, run_id)
    if owned is None:
        raise AuthorityRefusal('not_found')
    authority, row = owned
    generation = body.get('execution_generation')
    prompt_id = body.get('request_id')
    field = 'choice' if kind == 'approval' else 'answer'
    if set(body) != {'request_id', 'execution_generation', field}:
        raise AuthorityRefusal('invalid_params')
    if row['status'] != 'started' or type(generation) is not int or generation != row['generation']:
        raise AuthorityRefusal('stale_generation')
    ref = SessionRef(authority.profile_id, row['target_session_id'])
    actor = SessionActor('api', authority.profile_id,
        frozenset({'session:read', 'session:approve', 'session:respond'}), 'api-control:' + uuid.uuid4().hex)
    snapshot = await authority.attach(actor, ref, history=False)  # prompts only
    try:
        if not any(p['prompt_id'] == prompt_id and p['kind'] == kind for p in snapshot.prompts):
            raise AuthorityRefusal('approval_not_pending')
        return await authority.respond(actor, ref, generation, prompt_id, {field: body[field]}, kind=kind)
    finally:
        await authority.detach(actor, snapshot.subscription_id)


async def interrupt_claim(authority, actor, ref, generation):
    """Stop this exact claim -> whether the Stop reached its turn: delivered to its agent or latched
    for the agent it adopts, as ``SessionAuthority.interrupt`` decided under its lock (a turn that
    already returned is not stopped)."""
    stopped = False
    # Authority turns run through TurnRunner rather than the legacy API-server
    # executor. Capture the exact agent adopted by this generation so a Stop can
    # also reap only the background processes that turn created.
    adopted_generation, agent = getattr(authority, "adopted", {}).get(ref.session_id, (None, None))
    if adopted_generation != generation:
        agent = None

    def note_stopped(landed):
        nonlocal stopped
        stopped = landed
        if landed and agent is not None:
            from gateway.platforms.api_server import _reap_disconnected_agent_processes
            _reap_disconnected_agent_processes(agent, source="api_server_run_stop")

    await authority.interrupt(actor, ref, generation, on_stopped=note_stopped)
    return stopped


async def stop_run(adapter, run_id):
    owned = run_admission(adapter, run_id)
    if owned is None:
        raise AuthorityRefusal('not_found')
    authority, row = owned
    ref = SessionRef(authority.profile_id, row['target_session_id'])
    actor = SessionActor('api', authority.profile_id,
                      frozenset({'session:submit', 'session:control'}), 'api-run:' + run_id)
    if row['status'] == 'queued':
        try:
            await authority.cancel_queued(actor, ref, row['admission_id'])
        except AuthorityRefusal as exc:
            # The drain claimed the head between the read above and the cancel commit: the run is
            # executing now, so Stop that exact claim below instead of refusing a live run.
            if exc.reason != 'stale_generation':
                raise
            authority, row = run_admission(adapter, run_id)
        else:
            adapter._stopping_run_ids.add(run_id)
            waiter = authority.waiters.pop(row['admission_id'], None)
            if waiter is not None and not waiter.done():
                waiter.set_result(None)
            return run_projection(adapter, run_id)
    if row['status'] == 'started':
        if not await interrupt_claim(authority, actor, ref, row['generation']):
            return run_projection(adapter, run_id)  # it already returned: it settles as it finished
        adapter._stopping_run_ids.add(run_id)
        return {'run_id': run_id, 'status': 'stopping', 'admission_id': row['admission_id']}
    elif row['status'] == 'unknown':
        raise AuthorityRefusal('unknown_execution')
    return run_projection(adapter, run_id)


async def resolve_unknown_run(adapter, run_id, body):
    """Resolve only the exact unknown admission durably bound to an owned API run."""
    owned = run_admission(adapter, run_id)
    if owned is None:
        raise AuthorityRefusal('not_found')
    authority, row = owned
    if not isinstance(body, dict) or set(body) != {'admission_id', 'execution_generation'}:
        raise AuthorityRefusal('invalid_params')
    if body['admission_id'] != row['admission_id']:
        raise AuthorityRefusal('not_found')
    generation = body['execution_generation']
    # Status/generation are the store's decision (``resolve_unknown_session_input``): it also replays the
    # committed receipt to an exact retry whose acknowledgement was lost, which a pre-check here refused.
    actor = SessionActor(
        'api', authority.profile_id, frozenset({'session:submit', 'session:control'}),
        'api-run:' + run_id)
    receipt = await authority.resolve_unknown(
        actor, SessionRef(authority.profile_id, row['target_session_id']),
        row['admission_id'], generation)
    return asdict(receipt)
