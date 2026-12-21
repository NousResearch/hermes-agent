"""Trusted API preparation and observation of the canonical durable FIFO."""
import asyncio
import contextvars
from contextvars import ContextVar
from contextlib import contextmanager, nullcontext, suppress
from functools import partial
import hmac
import json
import logging
import re
import threading
import uuid

from gateway.config import Platform
from gateway.session_api import bind_api_steps, restore_api_session, run_steps, run_steps_off_loop
from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from gateway.session_results import admission_result
from persistence.authority.vocabulary import STEERING
from persistence.core.canonical import canonical_json
from persistence.core.errors import AuthorityRefusal

api_execution: ContextVar[dict | None] = ContextVar('api_execution', default=None)
_SETTINGS_PREFIX = 'gateway.api.settings.v1.'
# Request-owned sinks an API observer may register for its admission's execution.
_OBSERVER_KEYS = ('stream_delta_callback', 'tool_start_callback', 'tool_complete_callback',
                  'reasoning_callback', 'status_callback', 'interim_assistant_callback')
_TOOL_SINKS = {'tool_start_callback', 'tool_complete_callback'}
_SETTING_KEYS = ('ephemeral_system_prompt', 'requested_model', 'requested_provider',
                 'model_options', 'route', 'session_model', 'confirmed_runtime_lock',
                 'requested_runtime', 'route_source', 'room_dispatch', 'room_execution_policy',
                 'session_history_delivery')
_OWNER_SCOPE_RE = re.compile(r'[0-9a-f]{64}')


class AdmissionQueued(AuthorityRefusal):
    """The owner retired while this API admission was still queued. Unlike a refused request, the
    input is committed: the row stays queued and the next owner runs it exactly once, so a client
    that resends it submits the work twice. ``str()`` is the message every API surface shows."""

    MESSAGE = 'Hermes is restarting. Your input is saved and will run once when it is back; do not resend it.'

    def __init__(self):
        super().__init__('admission_queued')
        self.args = (self.MESSAGE,)


def api_settings(authority, ref):
    saved = authority_persistence(authority).state_meta.get(_SETTINGS_PREFIX + ref.session_id)
    return json.loads(saved) if saved else {}


def _clean_route_str(val) -> str:
    return val.strip() if isinstance(val, str) and val.strip() else ''


def _apply_route_layer(
    current: tuple[str, str | None, str | None, str | None],
    *,
    model: str = '',
    provider: str = '',
    base_url: str = '',
    api_mode: str = '',
) -> tuple[str, str | None, str | None, str | None]:
    """Overlay one route layer without leaking stale ``base_url`` / ``api_mode`` across providers."""
    cur_model, cur_provider, cur_base_url, cur_api_mode = current
    next_model = model or cur_model
    if provider:
        if provider != cur_provider:
            return next_model, provider, base_url or None, api_mode or None
        return next_model, cur_provider, base_url or cur_base_url, api_mode or cur_api_mode
    return next_model, cur_provider, base_url or cur_base_url, api_mode or cur_api_mode


def _api_settings_layer(settings: dict) -> tuple[str, str, str, str]:
    """Extract ``(model, provider, base_url, api_mode)`` from stored ``gateway.api.settings.v1``."""
    raw_route = settings.get('route')
    route = raw_route if isinstance(raw_route, dict) else None
    use_req_rt = (
        bool(settings.get('confirmed_runtime_lock'))
        or _clean_route_str(settings.get('route_source')) != 'global'
    )
    raw_req_rt = settings.get('requested_runtime') if use_req_rt else None
    req_rt = raw_req_rt if isinstance(raw_req_rt, dict) else {}
    req_provider = _clean_route_str(settings.get('requested_provider'))
    if route is not None:
        # When a model_routes alias matched, ``requested_model`` is the alias name, not a model id.
        return (
            _clean_route_str(route.get('model')),
            req_provider or _clean_route_str(route.get('provider')) or _clean_route_str(req_rt.get('provider')),
            _clean_route_str(route.get('base_url')),
            _clean_route_str(route.get('api_mode')),
        )
    model = (
        _clean_route_str(settings.get('requested_model'))
        or _clean_route_str(req_rt.get('model'))
    )
    provider = req_provider or _clean_route_str(req_rt.get('provider'))
    return model, provider, '', ''


def _persisted_api_row_model(authority, ref, live, *, virtual_model: str = 'hermes-agent') -> str:
    """Read the active lineage segment's persisted ``sessions.model``.

    Mirrors ``APIServerAdapter._stored_session_model``: ignores ``model_config.gateway_runtime``
    and ``_context_route`` as well as the virtual model alias, because canonical API execution
    resolves a persisted raw session model against the profile's default provider.
    """
    session_id = ref.session_id if ref is not None else getattr(live.source, 'chat_id', None)
    if not session_id:
        return ''
    store = authority_persistence(authority)
    lineage = getattr(store, 'lineage', None)
    target_id = (lineage.tip(session_id) or session_id) if lineage is not None else session_id
    row = store.sessions.get(target_id)
    if row is None and target_id != session_id:
        row = store.sessions.get(session_id)
    if row is None:
        return ''
    row_model = _clean_route_str(getattr(row, 'model', None))
    if not row_model or row_model == virtual_model:
        return ''
    return row_model


def _resolve_api_cold_route(authority, ref, live, runner, default_model, default_route, settings):
    """Apply ``APIServerAdapter._select_agent_runtime`` precedence to an idle API session."""
    resolved = (default_model, *default_route)
    locked = bool(settings.get('confirmed_runtime_lock'))
    if locked:
        s_model, s_provider, s_base_url, s_api_mode = _api_settings_layer(settings)
        return _apply_route_layer(
            resolved, model=s_model, provider=s_provider, base_url=s_base_url, api_mode=s_api_mode,
        )
    get_override = getattr(runner, '_session_model_override', None)
    session_store = getattr(runner, 'session_store', None)
    raw_override = (get_override(live.route) if callable(get_override) else None) or (
        session_store.get_model_override(live.route)
        if session_store is not None and hasattr(session_store, 'get_model_override') else None
    )
    if isinstance(raw_override, dict) and raw_override:
        return _apply_route_layer(
            resolved,
            model=_clean_route_str(raw_override.get('model')),
            provider=_clean_route_str(raw_override.get('provider')),
            base_url=_clean_route_str(raw_override.get('base_url')),
            api_mode=_clean_route_str(raw_override.get('api_mode')),
        )
    adapter_fn = getattr(runner, '_adapter_for_source', None)
    adapter = adapter_fn(live.source) if callable(adapter_fn) and live.source is not None else None
    virtual_model = _clean_route_str(getattr(adapter, '_model_name', None)) or 'hermes-agent'
    row_model = _persisted_api_row_model(authority, ref, live, virtual_model=virtual_model)
    resolve_route_fn = getattr(adapter, '_resolve_route', None)
    stored_route = resolve_route_fn(row_model) if row_model and callable(resolve_route_fn) else None
    if isinstance(stored_route, dict):
        return _apply_route_layer(
            resolved,
            model=_clean_route_str(stored_route.get('model')),
            provider=_clean_route_str(stored_route.get('provider')),
            base_url=_clean_route_str(stored_route.get('base_url')),
            api_mode=_clean_route_str(stored_route.get('api_mode')),
        )
    settings_session_model = _clean_route_str(settings.get('session_model'))
    if settings_session_model == virtual_model:
        settings_session_model = ''
    persisted_model = row_model or settings_session_model
    if persisted_model:
        return (persisted_model, *default_route)
    s_model, s_provider, s_base_url, s_api_mode = _api_settings_layer(settings)
    return _apply_route_layer(
        resolved, model=s_model, provider=s_provider, base_url=s_base_url, api_mode=s_api_mode,
    )


def api_route_info(authority, ref, live, *, reasoning_override=None, tier_override=None):
    """``model``, ``provider`` and effort fields an idle ``api_server`` session resolves.

    Mirrors ``APIServerAdapter._select_agent_runtime``: confirmed runtime lock > active per-session
    ``/model`` override > persisted session row ``sessions.model`` (resolved as a ``model_routes``
    alias when configured, else paired with the profile default provider) >
    ``gateway.api.settings.v1`` > ``config.yaml`` defaults.
    """
    from gateway.run import _load_gateway_config, _resolve_gateway_model
    from gateway.session_authorities import owner_scope
    from gateway.session_local import _resolved_provider_identity, effort_fields

    scope = owner_scope(authority) if hasattr(authority, 'profile_id') else nullcontext()
    with scope:
        return _api_route_info_in_scope(
            authority, ref, live,
            load_config=_load_gateway_config,
            resolve_model=_resolve_gateway_model,
            resolve_provider=_resolved_provider_identity,
            effort_fields=effort_fields,
            reasoning_override=reasoning_override,
            tier_override=tier_override,
        )


def _api_route_info_in_scope(
    authority, ref, live, *, load_config, resolve_model, resolve_provider, effort_fields,
    reasoning_override=None, tier_override=None,
):
    runner = authority.runner
    config = load_config()
    block = config.get('model')
    block = block if isinstance(block, dict) else {}
    default_route = (
        _clean_route_str(block.get('provider')) or None,
        _clean_route_str(block.get('base_url')) or None,
        _clean_route_str(block.get('api_mode')) or None,
    )
    settings = api_settings(authority, ref) if ref is not None else {}
    settings = settings if isinstance(settings, dict) else {}
    model, provider, base_url, api_mode = _resolve_api_cold_route(
        authority, ref, live, runner, resolve_model(config), default_route, settings,
    )
    resolved_provider = resolve_provider(provider, None, base_url, model, config=config)
    if tier_override is not None:
        if not model:
            return {'model': model, 'provider': resolved_provider}
        reasoning = None
        tier = tier_override or ''
    else:
        if reasoning_override is not None:
            reasoning = reasoning_override
        else:
            reasoning_fn = getattr(runner, '_resolve_session_reasoning_config', None)
            reasoning = reasoning_fn(source=live.source, session_key=live.route, model=model) if callable(reasoning_fn) else None
        tier_fn = getattr(runner, '_resolve_session_service_tier', None)
        tier = tier_fn(source=live.source, session_key=live.route) if callable(tier_fn) else None
    return {
        'model': model,
        'provider': resolved_provider,
        **effort_fields(reasoning, tier, model, provider or resolved_provider, base_url, api_mode),
    }


def check_api_turn(authority, ref, payload):
    live = authority.sessions[ref.session_id]
    if live.source.platform == Platform.API_SERVER:
        restore_api_session(authority, ref.session_id)
    adapter = authority.runner._adapter_for_source(live.source)
    if adapter is None or getattr(adapter, 'gateway_runner', None) is not authority.runner:
        raise AuthorityRefusal('runtime_draining')
    if 'api_turn_v1' in payload:
        data = payload['api_turn_v1']
        # 'browser_control' is accepted and ignored: admissions persisted while the removed
        # browser-extension control existed may carry it and must still recover.
        if (set(data) - {'history', 'settings', 'turn_author', 'media', 'run_owner_scope', 'browser_control',
                         'relay_metadata', 'resume_unanswered', 'durable_approvals', 'wake'}
                or data.get('resume_unanswered', True) is not True
                or data.get('wake', True) is not True
                or data.get('durable_approvals', True) is not True
                or not {'history', 'settings'} <= set(data)
                or not isinstance(data.get('relay_metadata', {}), dict)
                or (data['history'] is not None and not isinstance(data['history'], list))
                or ('run_owner_scope' in data and not _valid_owner_scope(data['run_owner_scope']))):
            raise AuthorityRefusal('invalid_params')
        if set(data['settings']) - set(_SETTING_KEYS):
            raise AuthorityRefusal('invalid_params')
    settings = payload.get('api_turn_v1', {}).get('settings') or api_settings(authority, ref)
    check_api_settings(adapter, settings)
    return adapter


def _valid_owner_scope(value):
    return isinstance(value, str) and _OWNER_SCOPE_RE.fullmatch(value) is not None


def api_session_vars():
    """Session-context fields an executing API admission binds beyond the shared source:
    #98619 history-delivery provenance. ``{}`` when no API admission is executing."""
    current = api_execution.get()
    if current is None:
        return {}
    return {'session_history_delivery': current['settings'].get('session_history_delivery') or ''}


def check_api_settings(adapter, settings):
    dispatch = settings.get('room_dispatch')
    # A room policy is only ever issued with the dispatch it was verified for; a policy-only
    # blob (e.g. queued by an older build) would otherwise widen the operator's API config.
    if dispatch is None and settings.get('room_execution_policy') is not None:
        raise AuthorityRefusal('permission_denied')
    if dispatch is None and getattr(adapter, 'room_turns_only', False):
        raise AuthorityRefusal('runtime_draining')  # no api_server platform is running here
    if dispatch is not None:
        from gateway.hosted_room_peer import HostedMemberDispatch, GatewayRoomCatalog
        from gateway.platforms.api_server_room_grants import _local_room_catalog
        from gateway import hosted_rooms
        bound = HostedMemberDispatch.from_mapping(dispatch)
        if bound.target_install_id != hosted_rooms.local_authority_gateway_id():
            raise AuthorityRefusal('permission_denied')
        _, catalog = _local_room_catalog(adapter, bound.target_profile, bound.target_install_id)
        current = GatewayRoomCatalog.from_mapping(catalog)
        if (current.catalog_digest != bound.capability_digest
                or current.execution_policy.as_mapping() != settings.get('room_execution_policy')):
            raise AuthorityRefusal('permission_denied')
    return adapter


@contextmanager
def api_policy_scope():
    current = api_execution.get()
    policy = current['settings'].get('room_execution_policy') if current else None
    token = None
    if policy is not None:
        from gateway.hosted_room_execution_policy import RoomExecutionPolicy, bind_room_execution_policy
        token = bind_room_execution_policy(RoomExecutionPolicy.from_mapping(policy))
    try:
        yield
    finally:
        if token is not None:
            from gateway.hosted_room_execution_policy import reset_room_execution_policy
            reset_room_execution_policy(token)


def admit_api_turn(adapter, **kwargs):
    """Admit inline (sync callers and tests); the HTTP doors use ``admit_api_turn_async``."""
    return run_steps(admit_api_steps(adapter, **kwargs))


async def admit_api_turn_async(adapter, steps=None, **kwargs):
    """``admit_api_turn`` (or *steps*, a generator ending in ``admit_api_steps``) with every SQLite
    write off the owner loop, in admission order."""
    from gateway.session_authorities import require_active_authority
    from gateway.session_runtime_workers import cancel_turn_warmup
    authority = require_active_authority(adapter.gateway_runner)
    cancel_turn_warmup(adapter.gateway_runner)
    return await run_steps_off_loop(authority, steps or admit_api_steps(adapter, **kwargs), orphaned=schedule_orphan)


def schedule_orphan(admitted):
    """A caller cancelled while its admission committed never observes it: its drain runs anyway."""
    authority, ref, row = admitted[:3]
    if row['status'] == 'queued':
        authority._schedule(ref)


def admit_api_steps(adapter, **kwargs):
    # ``/p/<profile>/`` middleware scoped this request; the routed home's authority admits it.
    from gateway.session_authorities import require_active_authority
    authority = require_active_authority(adapter.gateway_runner, lambda: adapter._ensure_store())
    store = authority_persistence(authority)
    sid = kwargs.get('session_id') or uuid.uuid4().hex
    declared_key = kwargs.get('gateway_session_key') if kwargs.get('bind_declared_conversation') else None
    if declared_key:
        from gateway.session_api import declared_api_session
        sid = declared_api_session(store, declared_key) or sid
    # Every API door (chat header, runs session_id, /api/sessions/{id}/chat, Responses chain) may
    # name a compression continuation; the binding, FIFO and retry identity live on its root.
    sid = authority.logical_owner(sid)
    authority._require_admission_open()
    settings = {key: kwargs.get(key) for key in _SETTING_KEYS}
    # Route credentials remain in the server's configuration, never admission JSON.
    route = settings.get('route')
    if route and route.get('api_key'):
        alias = settings.get('requested_model')
        configured = adapter._model_routes.get(alias)
        if configured != route:
            raise AuthorityRefusal('permission_denied')
        settings['route'] = {k: v for k, v in route.items() if k != 'api_key'}
    payload = json.loads(canonical_json({'text': kwargs['user_message'], 'api_turn_v1': {
        'history': None if kwargs.get('history_from_session') else kwargs['conversation_history'], 'settings': settings}}))
    run_owner_scope = kwargs.get('run_owner_scope')
    if run_owner_scope is not None:
        if not _valid_owner_scope(run_owner_scope):
            raise AuthorityRefusal('invalid_params')
        # This opaque namespace is persisted in the same row/transaction as
        # admission. It is never a bearer credential or execution input.
        payload['api_turn_v1']['run_owner_scope'] = run_owner_scope
    # Refuse a foreign-surface target before committing any media for it (a refused
    # admission otherwise retains its image bytes under native-inputs/ forever).
    existing = store.sessions.get(sid)
    if existing is not None and existing.source not in ('api_server', 'bot_room'):
        raise AuthorityRefusal('permission_denied')
    if kwargs.get('turn_author') is not None:
        from agent.turn_author import parse_turn_author
        author = parse_turn_author(kwargs['turn_author'])
        if author is None:
            raise AuthorityRefusal('invalid_params')
        payload['api_turn_v1']['turn_author'] = author
    if kwargs.get('resume_unanswered_turn'):
        # The session-chat door's one policy-gated re-run (#115325): its failed attempt left this text as
        # the transcript's unanswered tail, which the turn adopts instead of appending it again.
        payload['api_turn_v1']['resume_unanswered'] = True
    if kwargs.get('durable_approvals'):
        # /v1/runs admissions stay answerable through GET/POST /v1/runs/{id}/approval even across restart recovery.
        payload['api_turn_v1']['durable_approvals'] = True
    if kwargs.get('wake'):
        # gateway.wake's own turn (a finished process, a Kanban event): its row is stored as a notice.
        payload['api_turn_v1']['wake'] = True
    if kwargs.get('relay_metadata'):
        # The request's Relay metadata rides the admission to the turn it describes (main passed it
        # to ``run_conversation``); it is client JSON, so it is part of the exact-retry identity.
        payload['api_turn_v1']['relay_metadata'] = kwargs['relay_metadata']
    request_id = kwargs.get('request_id') or kwargs.get('active_run_id') or uuid.uuid4().hex
    if not isinstance(kwargs['user_message'], list):
        return (yield from _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs))
    from gateway.session_api_media import commit_api_images
    from gateway.session_ingress_media import capture_lease, drop_capture_lease, release_unheld_media
    # Content-addressed bytes another admission may name are held from capture until this one
    # commits or is refused: a concurrent release would otherwise unlink them in between.
    with capture_lease():
        payload['api_turn_v1']['media'] = commit_api_images(kwargs['user_message'])
        # Retained bytes belong to an accepted admission. A refused request (or an exact retry of a
        # retired one, whose references were erased) owns nothing, so its bytes are collected unless
        # another admission holds them.
        release = partial(release_unheld_media, store, payload['api_turn_v1']['media'])
        try:
            admitted = yield from _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs)
        except Exception:
            drop_capture_lease()
            yield release
            raise
    yield release
    return admitted


def _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs):
    from persistence.authority.admissions import ApiTargetClaim
    store = authority_persistence(authority)
    row = store.admissions.retired_replay(epoch=authority.epoch, principal_id='api',
        session_id=sid, request_id=request_id, payload=payload)
    if row is not None:
        check_api_settings(adapter, settings)
        from gateway.session_contract import SessionRef
        return authority, SessionRef(authority.profile_id, sid), admission_row(row)
    ref = yield from bind_api_steps(authority, sid, hosted_dispatch=kwargs.get("room_dispatch"), declared_key=declared_key,
                                    caller_key=kwargs.get('gateway_session_key'), walked_from=kwargs.get('walked_from'))
    check_api_turn(authority, ref, payload)
    # In the admission's own off-loop transaction: one target per request id (an Idempotency-Key; a
    # deleted session's tombstone still spends a client key), and the session's settings for its later
    # payload-less (internal) turns, committed with the admitted turn rather than by the drain (N50).
    target = ApiTargetClaim(settings=payload['api_turn_v1']['settings'], client_key=bool(kwargs.get('request_id')))
    try:
        row, _created = yield lambda: store.admissions.admit(
            epoch=authority.epoch, principal_id='api', session_id=sid, request_id=request_id, payload=payload,
            gate=authority.gate_refusal(), api_target=target)
    except AuthorityRefusal as exc:
        if _has_running_loop():  # the inline ``admit_api_turn`` may run with no loop to drain on
            authority._wake_full_fifo(ref, exc)
        raise
    return authority, ref, admission_row(row)


def _has_running_loop():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def owns_api_run(adapter, run_id, owner_scope):
    """Match a caller scope against one canonical API admission, failing closed."""
    if not _valid_owner_scope(owner_scope):
        return False
    from gateway.platforms.api_server_authority_runs import run_admission
    try:
        owned = run_admission(adapter, run_id)
    except AuthorityRefusal:
        # Duplicate admissions for one run are an unanswered ownership question.
        return False
    if owned is None:
        return False
    try:
        stored = owned[1]['payload']['api_turn_v1']['run_owner_scope']
    except (KeyError, TypeError):
        return False
    return _valid_owner_scope(stored) and hmac.compare_digest(stored, owner_scope)


def recover_api_turns(adapter):
    """Recover committed work only after the real API adapter is published. A parked profile's
    retained (retiring) authority is not served: its store is never read here."""
    from gateway.session_authorities import owner_scope, serving_authorities
    for authority in serving_authorities(adapter.gateway_runner):
        # Startup is unscoped (the launch profile's home): each profile's media root, config and
        # API bindings must pair with its own state.db, never the launch profile's.
        with owner_scope(authority):
            recover_authority_api_turns(adapter, authority)


# Profile dir -> the startup image sweep still running for that store (one in flight per store).
_STARTUP_SWEEPS: dict = {}
_STARTUP_SWEEPS_LOCK = threading.Lock()


def _collect_unheld_api_images_off_loop(store, authority):
    """Startup's retained-image sweep reads every transcript row (``_history_mentions``): on a large
    store that is minutes of CPU, and run inline it blocked the event loop past the liveness
    watchdog, so every restart was killed with exit 75 and retried until the page cache was warm.
    Run it on a daemon thread instead, in the caller's owner scope (``copy_context`` carries the
    profile's home override). Concurrent turns are safe: ``release_unheld_media`` re-checks holders
    under the write lock, as the post-delete sweep in ``api_server`` already relies on; a store
    failure is logged inside ``collect_unheld_api_images``. An adapter reconnect re-runs recovery:
    while this store's sweep is still running, it is not started again. The sweep is the profile's
    work (``track_owner_thread``): retirement waits for it before releasing the store, and a
    retiring profile starts none. A sweep the host cannot start is dropped from both registries (the
    files wait for the next sweep), so it never holds retirement or blocks a later sweep."""
    from gateway.session_ingress_media import collect_unheld_api_images
    from gateway.session_runtime_workers import track_owner_thread, untrack_owner_thread
    if getattr(authority, 'retiring', False):
        return
    key = str(store.scope.profile_dir)
    with _STARTUP_SWEEPS_LOCK:
        running = _STARTUP_SWEEPS.get(key)
        if running is not None and running.is_alive():
            return
        ctx = contextvars.copy_context()
        sweep = _STARTUP_SWEEPS[key] = threading.Thread(
            target=ctx.run, args=(collect_unheld_api_images, store), name='api-image-startup-sweep', daemon=True)
        track_owner_thread(authority, sweep)
        try:
            sweep.start()
        except RuntimeError:
            del _STARTUP_SWEEPS[key]
            untrack_owner_thread(authority, sweep)
            logging.getLogger(__name__).warning('Startup API image sweep could not start; files stay for the next sweep', exc_info=True)


def recover_authority_api_turns(adapter, authority):
    import logging
    store = authority_persistence(authority)
    try:
        from gateway.session_api_media import compact_settled_api_payloads
        compact_settled_api_payloads(store)
        targets = sorted(store.admissions.pending_targets(statuses=frozenset({'queued'}), principal_id='api'))
        for sid in targets:
            try:
                ref = restore_api_session(authority, sid)
                pending = store.admissions.list(session_id=sid)
                if any(row.status == 'unknown' for row in pending):
                    continue
                for row in pending:
                    if row.status == 'queued':
                        check_api_turn(authority, ref, row.payload)
                authority._schedule(ref)
            except AuthorityRefusal as exc:
                from gateway.session_local_recovery import _refused_check
                logging.getLogger(__name__).warning('API session %s paused: %s', sid, _refused_check(exc))
    finally:
        # Started after this pass's own reads: on a store without a pooled reader the scan holds the
        # read path, and recovery here must not queue behind it.
        _collect_unheld_api_images_off_loop(store, authority)


async def run_api_turn(adapter, *, approval_notify_callback=None, approval_session_key=None,
                       stop_on_cancel=False, **kwargs):
    admission, cancelled = admit_api_turn_async(adapter, **kwargs), False
    if stop_on_cancel:
        # A streaming chat request is cancelled only when its client left (#145750): its turn stops
        # instead of running on. An in-flight admission is waited out, not orphaned, so the row it
        # commits is stopped below. Every other cancelled observer only detaches.
        admission = asyncio.ensure_future(admission)
        try:
            admitted = await asyncio.shield(admission)
        except asyncio.CancelledError:
            admitted, cancelled = await admission, True
    else:
        admitted = await admission
    if approval_notify_callback is None or not approval_session_key:
        return await observe_api_turn(admitted, **kwargs)
    # A streaming surface advertises its own run id (``chatcmpl-*`` / ``run_*``): bind it to this
    # exact admission so ``/v1/runs/{id}/approval`` answers the shared, generation-fenced prompt,
    # and hand that prompt to the stream's notifier in the event shape it already emits.
    aliases = adapter._run_admission_aliases
    aliases[approval_session_key] = admitted[2]['admission_id']

    def sink(event_type, prompt):
        if event_type == 'approval.request':
            choices = prompt.get('choices') or ()
            approval_notify_callback({
                **{k: v for k, v in prompt.items() if k not in ('kind', 'prompt_id', 'choices')},
                'request_id': prompt['prompt_id'], 'allow_session': 'session' in choices,
                'allow_permanent': 'always' in choices})
    try:
        if cancelled:
            raise asyncio.CancelledError
        with observe_api_controls(admitted, sink):
            return await observe_api_turn(admitted, **kwargs)
    except asyncio.CancelledError:
        if stop_on_cancel and not getattr(admitted[0], 'api_observers', {}).get(admitted[2]['admission_id']):
            # The same generation-fenced Stop as POST /v1/runs/{id}/stop, on this exact admission.
            from gateway.platforms.api_server_authority_runs import stop_run
            try:
                await stop_run(adapter, approval_session_key)
            except AuthorityRefusal:
                pass  # already settled, or its execution is unknown: nothing to stop
            adapter._stopping_run_ids.discard(approval_session_key)  # no run outlives this stream
        raise
    finally:
        if aliases.get(approval_session_key) == admitted[2]['admission_id']:
            aliases.pop(approval_session_key)


async def observe_api_turn(admitted, **kwargs):
    authority, ref, row = admitted
    store = authority_persistence(authority)
    # The admission-time snapshot is stale once a drain already running ahead claims and settles
    # (or a stop cancels) the row; a waiter registered after that is never resolved. The current
    # row decides, read with no suspension before the waiter is registered.
    current = store.admissions.get(admission_id=row['admission_id'])
    status = row['status'] if current is None else current.status
    if status == 'unknown':
        raise AuthorityRefusal('unknown_execution')
    # A row handed to the running claim (``transfer_to_running``) settles with that claim: wait for it.
    if status == 'terminal' and (current is None or current.outcome != STEERING):
        result, usage = _settled_api_result(authority, row['admission_id'])
        callback = kwargs.get('stream_delta_callback')
        if callback:
            callback(result.get('final_response') or '')
        return result, usage
    waiter = authority.waiters.setdefault(row['admission_id'], asyncio.get_running_loop().create_future())
    observers = getattr(authority, 'api_observers', None)
    if observers is None:
        observers = authority.api_observers = {}
    observer = {key: kwargs[key] for key in _OBSERVER_KEYS if kwargs.get(key) is not None}
    if kwargs.get('tool_progress_callback') is not None and not observer.keys() & _TOOL_SINKS:
        # Progress-only (the session chat stream): the producer's own tool.started / tool.completed
        # events with its preview and failure verdict. Structured observers keep only theirs.
        observer['tool_progress_callback'] = kwargs['tool_progress_callback']
    registered = observers.setdefault(row['admission_id'], [])
    registered.append(observer)
    try:
        authority._publish_pending(ref)
        authority._schedule(ref)
        await asyncio.shield(waiter)
    except AuthorityRefusal as exc:
        # Retirement releases every observer with runtime_draining, the same reason a refused
        # request gets. This one's input is admitted: say so while the row is still queued.
        current = store.admissions.get(admission_id=row['admission_id'])
        if exc.reason == 'runtime_draining' and current is not None and current.status == 'queued':
            raise AdmissionQueued() from exc
        raise
    finally:
        # Shielding keeps the canonical turn alive past a cancelled request; only this
        # request's observer leaves, and the entry itself goes once the last one is gone.
        registered.remove(observer)
        if not registered:
            observers.pop(row['admission_id'], None)
    return _settled_api_result(authority, row['admission_id'])


def _settled_api_result(authority, admission_id):
    store = authority_persistence(authority)
    saved = admission_result(store, admission_id)
    if saved is None:
        current = store.admissions.get(admission_id=admission_id)
        if current.outcome in ('cancelled', 'interrupted'):
            # ``interrupted``: its text was steered into a turn that then did not complete.
            return {'final_response': '', 'interrupted': True, 'completed': False}, {}
        if current.outcome == 'steered':
            # Delivered into the running turn (``if_busy: steer``): that turn's run carries the answer.
            return {'final_response': '', 'completed': True, 'steered': True}, {}
        raise AuthorityRefusal('unknown_execution')
    return saved['result'], saved['usage']


_CONTROL_EVENTS = frozenset({'approval.request', 'approval.settled', 'clarify.request', 'clarify.settled'})


@contextmanager
def observe_api_controls(admitted, sink):
    """Project the same approval/clarify prompts WS viewers receive to ``sink(type, payload)``
    for the admission's lifetime; ``sink`` runs under the stream lock.

    An exact retry joins an admission whose prompt may already be pending: it was published
    before this observer existed, so it is replayed from the shared pending controls (the
    source ``GET /v1/runs/{id}`` reports). Subscribing and snapshotting in ONE stream-lock hold
    is the consistent cut: prompts are registered and answered under that lock, so each one is
    either in the snapshot or arrives live (never both), and one already answered is absent."""
    authority, ref, row = admitted
    from gateway.session_retirement import restore_retired
    restore_retired(authority, ref.session_id)  # idle between its bind and this admission's commit
    live = authority.sessions.get(ref.session_id)
    if live is None:
        # Deleted or pruned: only an exact retry of a settled (retired) receipt reaches here,
        # and a settled admission has no prompts left to project.
        yield
        return
    events = live.event_stream

    seen_requests: set[str] = set()

    class _Observer:
        _api_admission_id = row['admission_id']

        def __call__(self, frame):
            params = frame['params']
            if params.get('admission_id') == row['admission_id'] and params.get('type') in _CONTROL_EVENTS:
                payload = params.get('payload') or {}
                if params['type'].endswith('.request') and payload.get('prompt_id'):
                    seen_requests.add(payload['prompt_id'])
                sink(params['type'], payload)

    observer = _Observer()

    # Register live observer first (under events.lock, zero storage I/O), read admission status outside
    # the lock, then replay any already-open prompt not yet delivered live: unrelated tool frames
    # cannot invalidate setup or block scheduling an already-admitted turn.
    with events.lock:
        events.observers.add(observer)
    try:
        current = admission_row(authority_persistence(authority).admissions.get(admission_id=row['admission_id'])) or row
        if current['status'] == 'started':
            with events.lock:
                for prompt in live.controls.snapshot(ref.session_id, current['generation']):
                    pid = prompt.get('prompt_id')
                    if pid and pid in seen_requests:
                        continue
                    if pid:
                        seen_requests.add(pid)
                    sink(prompt['kind'] + '.request', prompt)
    except BaseException:
        with events.lock:
            events.observers.discard(observer)
        raise
    try:
        yield
    finally:
        with events.lock:
            events.observers.discard(observer)


def prepare_api_execution(authority, ref, payload):
    adapter = check_api_turn(authority, ref, payload)
    data = payload.get('api_turn_v1')
    settings = data['settings'] if data else api_settings(authority, ref)
    content = payload['text']
    if data and isinstance(content, list):
        from gateway.session_api_media import restore_api_images
        content = restore_api_images(content, data.get('media') or [])
    return {'adapter': adapter, 'settings': settings, 'history': data['history'] if data else None,
            'content': content, 'turn_author': data.get('turn_author') if data else None,
            'relay_metadata': data.get('relay_metadata') if data else None,
            'resume_unanswered': bool(data and data.get('resume_unanswered')),
            'durable_approvals': bool(data and data.get('durable_approvals')),
            'live': authority.sessions[ref.session_id]}


def _api_observers(authority, session_id):
    execution = authority.sessions[session_id].event_stream.execution
    admission_id = execution.get('admission_id') if execution else None
    return tuple(getattr(authority, 'api_observers', {}).get(admission_id, ()))


def _notify_observers(authority, session_id, key, *args, **kwargs):
    """Observer callbacks are request-owned sinks; one that raises (closed socket, torn-down
    loop) must not abort canonical execution or starve the other observers. Returns whether
    any observer accepted the event."""
    import logging
    accepted = False
    for observer in _api_observers(authority, session_id):
        callback = observer.get(key)
        if callback:
            try:
                callback(*args, **kwargs)
                accepted = True
            except Exception:
                logging.getLogger(__name__).warning('API observer %s failed for %s', key, session_id, exc_info=True)
    return accepted


def observed_status_callback(owner, status):
    """*status* (may be None) with this admission's API observers ahead of it, fenced like the rest."""
    authority, session_id, generation = owner

    def status_callback(kind, message=None):
        with suppress(AuthorityRefusal):
            authority.with_running_generation(
                session_id, generation,
                lambda: _notify_observers(authority, session_id, 'status_callback', kind, message))
        if status is not None:
            status(kind, message)
    return status_callback


def wire_api_observers(agent, owner, want_interim):
    """Hand this admission's API observers (Chat/Responses SSE, runs) the agent's reasoning,
    status, commentary and tool progress callbacks, the ones the direct API path gave the agent
    itself. Each event is fenced to the exact running claim, so a settled worker's late callback is inert;
    the turn's own status/commentary sinks keep running after the observers."""
    authority, session_id, generation = owner

    def publish(key, *args, **kwargs):
        try:
            return authority.with_running_generation(
                session_id, generation, lambda: _notify_observers(authority, session_id, key, *args, **kwargs))
        except AuthorityRefusal:
            return False

    interim = agent.interim_assistant_callback

    def interim_assistant_callback(text, *, already_streamed=False):
        publish('interim_assistant_callback', text, already_streamed=already_streamed)
        if interim is not None:
            interim(text, already_streamed=already_streamed)
    progress = agent.tool_progress_callback

    def tool_progress_callback(event_type, *args, **kwargs):
        if event_type in ('tool.started', 'tool.completed'):
            publish_api_tool_progress(authority, session_id, generation, event_type, *args, **kwargs)
        if progress is not None:
            return progress(event_type, *args, **kwargs)
    agent.reasoning_callback = lambda text: publish('reasoning_callback', text)
    agent.status_callback = observed_status_callback(owner, agent.status_callback)
    agent.tool_progress_callback = tool_progress_callback
    if want_interim:
        agent.interim_assistant_callback = interim_assistant_callback


def publish_api_event(authority, session_id, event_type, payload):
    if event_type == 'message.delta' and payload['text'] is not None:  # a None segment boundary is viewer-only
        return _notify_observers(authority, session_id, 'stream_delta_callback', payload['text'])
    return False


def publish_api_tool_progress(authority, session_id, generation, *args, **kwargs):
    """A ``tool_progress_callback`` tool event as its producer emitted it, for the admission's
    progress-only observers; never inferred again from formatted or bounded result text."""
    try:
        authority.with_running_generation(
            session_id, generation, lambda: _notify_observers(authority, session_id, 'tool_progress_callback', *args, **kwargs))
    except AuthorityRefusal:
        return


def publish_api_tool_event(authority, session_id, generation, event_type, call_id, tool_name, args, result=None):
    """Real tool arguments/results for the admission's API observers (Responses streaming,
    runs SSE); never part of the shared viewer event stream."""
    def emit():
        if event_type == 'tool.start':
            _notify_observers(authority, session_id, 'tool_start_callback', call_id, tool_name, args or {})
        elif event_type == 'tool.complete':
            _notify_observers(authority, session_id, 'tool_complete_callback', call_id, tool_name, args or {}, result)

    try:
        authority.with_running_generation(session_id, generation, emit)
    except AuthorityRefusal:
        return


def api_runtime_locked():
    """The executing API admission's settings when they carry a confirmed Browser model lock, else
    None. Main's ``_create_agent`` passes ``fallback_model=None`` under the lock and refuses a
    settled turn whose served runtime differs from it (``_turn_runtime_metadata``)."""
    current = api_execution.get()
    return current if current and current['settings'].get('confirmed_runtime_lock') else None


def prepare_api_runtime(model, runtime_kwargs):
    current = api_execution.get()
    if current is None:
        return model, runtime_kwargs
    options = current['settings']
    route = options.get('route')
    configured = current['adapter']._model_routes.get(options.get('requested_model'))
    if configured and {k: v for k, v in configured.items() if k != 'api_key'} == route:
        route = configured
    model, _, _, _ = current['adapter']._select_agent_runtime(runtime_kwargs, model,
        requested_model=options.get('requested_model'), requested_provider=options.get('requested_provider'),
        route=route, session_model=options.get('session_model'),
        confirmed_runtime_lock=bool(options.get('confirmed_runtime_lock')),
        gateway_session_key=None, session_id=None)
    if options.get('confirmed_runtime_lock'):
        # The lock's provider as the catalog resolved it (a named ``providers:`` entry -> ``custom``):
        # the settled turn is checked against this, not the request's alias (#148601).
        current['resolved_runtime'] = {'provider': runtime_kwargs.get('provider') or ''}
    return model, runtime_kwargs
