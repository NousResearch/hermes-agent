"""Responses retries observe their original admission before resolving mutable conversation names."""
from dataclasses import asdict
from functools import partial
import hashlib
import logging
import uuid

from persistence import AuthorityRefusal


def request_binding(adapter, request, durable_key):
    from gateway.platforms.api_server import _make_request_fingerprint
    return _make_request_fingerprint({'request': durable_key[1],
        'declared_session_key': adapter._parse_session_key_header(request)[0]},
        keys=('request', 'declared_session_key'))


def _lookup_admission(authority, store, durable_key, request_id):
    """Scope comes from authenticated profile/key identity, never a caller-supplied session id.
    -> ``(authority, ref, row)`` or None. Store and state.db reads only (plus the pointer repair):
    run it under ``store.atomically`` in a worker, never on the loop, whose wait on the store lock
    would last for a concurrent response's whole persistence.

    The compact pointer survives response-cache eviction and transcript retirement. A process
    loss between the authority commit and pointer commit is repaired from that exact request id.
    """
    from gateway.platforms.api_server_store import authority_store
    from gateway.session_contract import SessionRef
    admissions = authority_store(authority).admissions
    admission_id = store.request_admission(durable_key[0])
    if admission_id:
        record = admissions.get(admission_id=admission_id)
        if record is None:
            # The admission's deletion tombstone aged out: the key is spent, never a new request.
            raise AuthorityRefusal('admission_conflict')
    else:
        # A lost derivative pointer cannot erase accepted identity on retirement.
        records = admissions.match(principal_id='api', request_id=request_id, include_retired=True)
        if len(records) > 1:
            raise AuthorityRefusal('admission_conflict')
        if not records:
            return None
        record = records[0]
    row = asdict(record)
    if row['principal_id'] != 'api' or row['request_id'] != request_id:
        raise AuthorityRefusal('permission_denied')
    if store.request_created_at(durable_key[0]) is None:
        # An older admission with no wire fingerprint cannot authorize a changed request just
        # because its caller reused the same key. Existing completed cache records still replay.
        raise AuthorityRefusal('admission_conflict')
    store.bind_request_admission(durable_key[0], row['admission_id'])
    return authority, SessionRef(authority.profile_id, row['target_session_id']), row


def _restore_admitted(found):
    """The owner-loop half of a found admission: a live one's session is restored and checked."""
    if found is not None and found[2]['status'] in {'queued', 'started'}:
        from gateway.session_api import restore_api_session
        from gateway.session_api_turn import check_api_turn
        authority, ref, row = found
        restore_api_session(authority, ref.session_id)
        check_api_turn(authority, ref, row['payload'])
    return found


def _lookup_call(adapter, durable_key, request_id):
    """-> ``(store, call)``: ``store.atomically(*call)`` is one ``_lookup_admission`` unit."""
    from gateway.session_authorities import require_active_authority
    authority = require_active_authority(adapter.gateway_runner, lambda: adapter._ensure_store())
    store = adapter._current_response_store()
    return store, (_lookup_admission, authority, store, durable_key, request_id)


async def find_admission(adapter, durable_key, request_id):
    """``_lookup_admission`` off the loop, then the session restore on it."""
    store, call = _lookup_call(adapter, durable_key, request_id)
    return _restore_admitted(await store.off_loop(*call))


def admitted_context(admitted, *, replay=False):
    from gateway.session_api_turn import observe_api_turn
    _, ref, row = admitted
    payload = row['payload']
    data = payload.get('api_turn_v1', {})
    from gateway.session_api_media import rehydrate_api_images
    settings = data.get('settings', {})
    return dict(session_id=ref.session_id, user_message=rehydrate_api_images(payload.get('text', ''), data.get('media')),
                conversation_history=data.get('history') or [],
                instructions=settings.get('ephemeral_system_prompt'),
                run_kwargs={}, run_agent=partial(observe_api_turn, admitted),
                # The accepted model selection (route / honored model), for the response label
                # and model_not_found errors (#118254); the turn itself runs from the row.
                selection={k: settings.get(k) for k in ('route', 'requested_model', 'requested_provider')},
                terminal_replay=replay or row['status'] == 'terminal')


def _admit_steps(adapter, durable_key, request_id, binding, run_kwargs, model):
    """The final lookup and the admission are one API admission drive (``run_steps_off_loop``
    serializes them per authority): simultaneous observers converge on one admission. Every
    store call is a yielded step, so a worker runs it: only the session restore stays on the loop."""
    from gateway.session_api_turn import admit_api_steps
    store, lookup = _lookup_call(adapter, durable_key, request_id)
    if not (yield partial(store.bind_request_key, durable_key[0], binding, model=model)):
        raise AuthorityRefusal('admission_conflict')
    admitted = _restore_admitted((yield partial(store.atomically, *lookup)))
    if admitted is not None:
        return (*admitted, True)
    try:
        admitted = yield from admit_api_steps(adapter, request_id=request_id,
            **{'route_source': 'global', 'confirmed_runtime_lock': False,
               'session_history_delivery': '', **run_kwargs})
    except Exception:
        # A definite pre-admission refusal does not reserve a poisoned identity. If storage
        # cannot prove absence, leave the binding intact for later recovery.
        if _restore_admitted((yield partial(store.atomically, *lookup))) is None:
            yield partial(store.forget_unadmitted_request, durable_key[0])
        raise
    yield partial(store.bind_request_admission, durable_key[0], admitted[2]['admission_id'])
    return (*admitted, False)


async def _admit(adapter, durable_key, request_id, binding, run_kwargs, model):
    from gateway.session_api_turn import admit_api_turn_async
    *admitted, replay = await admit_api_turn_async(
        adapter, _admit_steps(adapter, durable_key, request_id, binding, run_kwargs, model))
    return admitted_context(tuple(admitted), replay=replay)


def _stored_owner(adapter, session_id):
    """A stored response keeps the physical transcript tip its turn ended on, which is a
    compression child after an out-of-place compression. The canonical admission owner is
    the lineage root (the API binding, route and FIFO stay there), so a chained turn admits
    on that root; the legacy in-process path still continues the physical tip itself."""
    from gateway.session_authorities import active_authority
    authority = active_authority(adapter.gateway_runner) if session_id else None
    return authority.logical_owner(session_id) if authority is not None else session_id


async def _bind_successor(adapter, session_id, run_kwargs):
    """Bind the session a chain moved to before any response starts. A streaming request has
    answered 200 by the time its turn admits, so the bind's retryable ``chain_moved`` refusal must
    happen here to reach the caller as a 503. The admission's own bind then finds this binding."""
    from gateway.session_api import bind_api_steps, run_steps_off_loop
    from gateway.session_authorities import active_authority
    authority = active_authority(adapter.gateway_runner)
    if authority is not None:
        try:
            await run_steps_off_loop(authority, bind_api_steps(
                authority, session_id, walked_from=run_kwargs['walked_from'],
                caller_key=run_kwargs['gateway_session_key']))
        except AuthorityRefusal:
            raise
        except Exception as exc:
            # A busy writer or I/O error: the caller maps store refusals only, and anything else
            # would reach the client as aiohttp's bare 500 instead of the retryable 503.
            logging.getLogger(__name__).warning('pre-stream bind of %s failed', session_id, exc_info=True)
            raise AuthorityRefusal('storage_unavailable') from exc


async def prepare_context(adapter, request, body, gateway_session_key, durable_key, scope, key):
    """Validate first-time requests; exact retries use the accepted payload and result only."""
    from gateway.platforms.api_server_drain import drain_gate
    gate = drain_gate(adapter)
    from gateway.platforms.api_server import (
        _auto_truncate_response_history, _content_has_visible_payload, _error_response)
    from gateway.platforms.api_server_openai_routes import _parse_responses_input, _parse_conversation_history
    request_id = f'responses:{scope}:{key}' if durable_key else None
    if durable_key:
        admitted = await find_admission(adapter, durable_key, request_id)
        if admitted is not None:
            return admitted_context(admitted, replay=True), None
    previous = body.get('previous_response_id')
    response_store = adapter._current_response_store()
    if body.get('conversation'):
        previous = await response_store.off_loop(response_store.get_conversation, body['conversation'])
    messages, error = _parse_responses_input(body['input'], allow_audio=True)
    if error is not None:
        return None, error
    history = []
    if body.get('conversation_history'):
        history, error = _parse_conversation_history(body['conversation_history'])
        if error is not None:
            return None, error
    stored_session_id = chain_root = None
    instructions = body.get('instructions')
    if not history and previous:
        stored = await response_store.off_loop(response_store.get, previous)
        if stored is None:
            return None, _error_response(f'Previous response not found: {previous}', 404)
        history = list(stored.get('conversation_history', []))
        chain_root = await gate.to_thread(_stored_owner, adapter, stored.get('session_id'))
        from gateway.platforms.api_server_authority_runs import continued_session
        stored_session_id, error = await continued_session(adapter, chain_root, request_id)
        if error is not None:
            return None, error
        if instructions is None:
            instructions = stored.get('instructions')
    history.extend(messages[:-1])
    user_message = messages[-1].get('content', '') if messages else ''
    if not _content_has_visible_payload(user_message):
        return None, _error_response('No user message found in input', 400)
    if body.get('truncation') == 'auto':
        history = _auto_truncate_response_history(history)
    # Opt-in pre-flight prompt-size guard (gateway.max_prompt_tokens; 0 disables).
    from gateway.prompt_size_guard import guard_inbound_request, rejection_context
    from gateway.platforms.api_server import (
        _api_request_profile, _prompt_size_rejection_response)
    _size_ctx = rejection_context(
        adapter._request_audit_context(request),
        request_id=request_id, model=body.get('model'),
        profile=_api_request_profile.get())
    _size_check = await gate.to_thread(
        lambda: guard_inbound_request(
            {'system': instructions, 'messages': [*history, {'role': 'user', 'content': user_message}]},
            route='responses', context=_size_ctx))
    if _size_check is not None and not _size_check['allowed']:
        return None, _prompt_size_rejection_response(
            _size_check, route='responses', request_id=request_id)
    declared_selected = not stored_session_id and bool(gateway_session_key)
    session_id = stored_session_id or await gate.to_thread(
        adapter._declared_conversation_session, gateway_session_key) or str(uuid.uuid4())
    if durable_key and not stored_session_id and not gateway_session_key:
        session_id = 'response-' + hashlib.sha256(f'{scope}\0{key}'.encode()).hexdigest()
    route, overrides, error = adapter._select_request_route(body, session_id=session_id,
        gateway_session_key=gateway_session_key, model_alias=body.get('model'))
    if error is not None:
        return None, error
    from gateway.platforms.api_server_media_parts import audio_refusal
    if (refused := await audio_refusal(adapter, messages, lambda: _parse_responses_input(body['input'])[1], route=route,
            overrides=overrides, session_key=gateway_session_key or session_id, to_thread=gate.to_thread)) is not None:
        return None, refused  # today's refusal: this model does not take audio
    from gateway.platforms.api_server import _request_relay_metadata
    run_kwargs = dict(user_message=user_message, conversation_history=history,
        ephemeral_system_prompt=instructions, session_id=session_id,
        gateway_session_key=gateway_session_key, bind_declared_conversation=declared_selected,
        **overrides, route=route, relay_metadata=_request_relay_metadata(body))
    run_kwargs.update(adapter._request_runtime_kwargs(body, route, overrides))
    if stored_session_id and stored_session_id != chain_root:
        run_kwargs['walked_from'] = chain_root  # the chain moved past its swept stored session
    if durable_key:
        # The durable key pins the label the client is answered with, so retries replay it: the
        # planned model (never an unhonored echo, #118254), resolved once at acceptance.
        planned, _ = adapter._planned_response_model(body.get('model', adapter._model_name), route, overrides,
                                                     session_id=session_id, gateway_session_key=gateway_session_key)
        return await _admit(adapter, durable_key, request_id, request_binding(adapter, request, durable_key),
                            run_kwargs, planned), None
    if 'walked_from' in run_kwargs:
        await _bind_successor(adapter, session_id, run_kwargs)
    return dict(session_id=session_id, user_message=user_message, conversation_history=history,
                instructions=instructions, run_kwargs=run_kwargs, run_agent=adapter._run_agent), None
