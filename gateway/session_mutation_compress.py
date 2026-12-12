"""Summary preparation has no canonical store; publication owns the only write."""
import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import uuid

from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import (
    CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY, CODEX_THREAD_ID_MODEL_CONFIG_KEY, USAGE_ANCHOR_MODEL_CONFIG_KEY)

logger = logging.getLogger(__name__)


def compress_request(payload):
    """``session.mutate(compress)`` payload → the shared ``CompressRequest``.

    A ``focus``-only payload is the raw ``/compress`` argument string (Ink/Desktop send it that
    way, like ``session.compress`` always has), so it goes through the parser every native surface
    uses: ``--preview`` stays read-only and ``here [N]`` stays a boundary instead of becoming a
    focus topic. ``--aggressive`` has no canonical implementation and is refused before any write.
    """
    from agent.conversation_compression_manual import CompressRequest, parse_compress_args
    if set(payload) <= {'focus'}:
        request = parse_compress_args(payload.get('focus', ''))
    else:
        request = CompressRequest(preview=payload.get('preview', False), partial=payload.get('partial', False),
                                  keep_last=payload.get('keep_last', 2), focus_topic=payload.get('focus'))
    if request.aggressive:
        raise AuthorityRefusal('unsupported_compress_options')
    return request


def compress_preview_fields(messages, request) -> dict:
    """Read-only ``--preview`` report fields shared by LOCAL and messaging viewer ``/compress``."""
    from agent.model_metadata import estimate_request_tokens_rough
    from hermes_cli.partial_compress import summarize_compress_preview

    report = summarize_compress_preview(
        messages, request.partial, request.keep_last, request.focus_topic,
        estimate_request_tokens_rough(messages),
    )
    return {
        'status': 'preview',
        'lines': report['lines'],
        'head_count': report['head_count'],
        'tail_count': report['tail_count'],
        'message_count': report['total'],
    }


async def prepare_compress(authority, live, payload, prepared):
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import restore_policy, policy_scope
    from agent.context_compressor import ContextCompressor
    from agent.agent_init import _parse_config_int
    from agent.model_metadata import estimate_request_tokens_rough
    from hermes_cli.partial_compress import (
        rejoin_compressed_head_and_tail, split_history_for_partial_compress, summarize_compress_preview)
    from utils import is_truthy_value
    request = compress_request(payload)
    snapshot = prepared['snapshot']
    policy = restore_policy(snapshot['receipt']['policy'])
    config = policy.config(authority)
    options = config.get('compression') or {}
    if options.get('checkpoint_required'):
        raise AuthorityRefusal('compression_checkpoint_required')
    from hermes_cli.codex_runtime_switch import get_current_runtime
    model_config = config.get('model') or {}
    native = (get_current_runtime(config) == 'codex_app_server'
              or isinstance(model_config, dict) and model_config.get('api_mode') == 'codex_app_server')
    route_options = {'fallback': False, 'record_notice': False} if native else {}
    model, runtime = authority.runner._resolve_session_agent_runtime(
        source=live.source, session_key=live.route, **route_options)
    if runtime.get('api_mode') == 'codex_app_server':
        return prepare_native_compress(authority, live, request, prepared, policy, config, model, runtime)
    store = authority_persistence(authority)
    history = [m.as_openai_message() for m in store.messages.read_conversation(snapshot['target'])]
    messages = [m for m in history if m.get('role') in {'user', 'assistant', 'tool'}]
    head, tail = messages, []
    if request.partial:
        head, tail = split_history_for_partial_compress(messages, request.keep_last)
        if not tail:  # degenerate split: nothing to keep verbatim → full compression
            head = messages
    if request.preview:
        # Read-only: the report is the whole result; the caller commits nothing.
        return compress_preview_fields(messages, request)
    # The session's resident agent owns its memory providers; give them the same pre-compress
    # turn (and the same best-effort contract) the in-process compressor does. No resident agent
    # (cold session, or a managed worker that runs out of process) means no provider to call.
    cached_agent = getattr(authority.runner, '_cached_agent_for', None)
    resident = cached_agent(live.route) if callable(cached_agent) else None
    # The compressing engine's agent-shaped owner: the post-commit notification reads it, and a one-off
    # engine's SessionDB lives on it until ``_end_engine``.
    owner = SimpleNamespace(context_compressor=None, platform=_platform(live.source), _gateway_session_key=live.route)

    def summarize():
        with policy_scope(policy, authority=authority):
            from agent.conversation_compression import _pre_compress_memory_context
            memory_context = _pre_compress_memory_context(resident, head, False) if resident is not None else ''
            engine = _plugin_engine(authority, policy, config, model, runtime, resident, snapshot['target'], owner)
            if engine is not None:
                try:
                    return _engine_compress(engine, head, tail, messages, request, memory_context), engine
                except BaseException:
                    if resident is None:
                        _end_engine(owner, snapshot['target'], messages)
                    raise
            compressor = ContextCompressor(model, base_url=runtime.get('base_url') or '',
                api_key=runtime.get('api_key') or '', provider=runtime.get('provider') or '',
                api_mode=runtime.get('api_mode') or '', quiet_mode=True, abort_on_summary_failure=True,
                protect_first_n=options.get('protect_first_n', 3), protect_last_n=options.get('protect_last_n', 20),
                min_tail_user_messages=max(1, _parse_config_int(options.get('min_tail_user_messages', 1), 1)),
                custom_providers=config.get('custom_providers'))
            compressed = compressor.compress(json.loads(json.dumps(head)), force=True,
                                               focus_topic=request.focus_topic, memory_context=memory_context)
            if not any(m.get('_compressed_summary') for m in compressed):
                return None, compressor
            return rejoin_compressed_head_and_tail(compressed, tail), compressor
    compressed, compressor = await asyncio.to_thread(summarize)
    owner.context_compressor = compressor
    owner.owned = resident is None and not isinstance(compressor, ContextCompressor)
    # The same report every native /compress prints ("Compressed: N → M messages").
    from agent.manual_compression_feedback import summarize_manual_compression
    if compressed is None:
        if owner.owned:
            await asyncio.to_thread(_end_engine, owner, snapshot['target'], messages)
        # Nothing removable (a short session keeps every message): main's read-only
        # "No changes from compression" report, estimated like main's (system prompt + tools).
        record = None if resident is not None else store.sessions.get(snapshot['target'])  # resident: row unused
        row = None if record is None else {'system_prompt': record.system_prompt, 'tool_names': json.dumps(record.tool_pin)}
        tokens = _request_tokens(resident, messages, row)
        return {'status': 'noop', 'summary': summarize_manual_compression(
            messages, messages, tokens, tokens, compression_state=compressor)}
    summary = summarize_manual_compression(messages, compressed, estimate_request_tokens_rough(messages),
                                           estimate_request_tokens_rough(compressed), compression_state=compressor)
    from agent.model_metadata import estimate_messages_tokens_rough
    hook = None if policy.safe_mode else {  # same rough basis as the agent path's compaction record
        'before_tokens': estimate_messages_tokens_rough(messages),
        'after_tokens': estimate_messages_tokens_rough(compressed), 'messages_removed': len(messages) - len(compressed)}
    # The committed boundary is announced to the engine that compressed (``on_session_start``
    # with boundary_reason="compression"), as the agent path does after its own commit.
    return dict(prepared, messages=compressed, summary=summary, post_compaction=hook, engine_owner=owner,
                in_place=is_truthy_value(options.get('in_place'), default=True))


def prepare_native_compress(authority, live, request, prepared, policy, config, model, runtime):
    """Native preparation is read-only; the irreversible RPC runs under the commit lock."""
    from gateway.session_persistence import authority_persistence
    if request.partial or request.focus_topic:
        raise AuthorityRefusal('unsupported_compress_options', detail='Codex native compression supports full threads only')
    if request.preview:
        return {'status': 'preview', 'native': True,
                'lines': ['Preview: Codex will compact its existing thread; Hermes chat history is preserved.']}
    store = authority_persistence(authority)
    target = prepared['snapshot']['target']
    cached_agent = getattr(authority.runner, '_cached_agent_for', None)
    resident = cached_agent(live.route) if callable(cached_agent) else None
    session = getattr(resident, '_codex_session', None)
    thread_id = store.sessions.get_model_config_value(target, CODEX_THREAD_ID_MODEL_CONFIG_KEY)
    # An idle, resident thread may not yet have a durable binding (no projected rows).
    active_id = getattr(session, '_thread_id', None)
    thread_id = thread_id or active_id
    if not isinstance(thread_id, str) or not thread_id:
        raise AuthorityRefusal('runtime_coordination_required', detail='No existing Codex thread to compress')
    if active_id is not None and active_id != thread_id:
        raise AuthorityRefusal('runtime_coordination_required', detail='Resident Codex thread differs from the saved binding')
    if session is not None and active_id is None and getattr(session, '_resume_thread_id', None) != thread_id:
        raise AuthorityRefusal('runtime_coordination_required',
            detail='The unstarted Codex adapter is not bound to the saved thread')
    if session is None and policy.ignore_user_config:
        # These sessions execute in a private managed worker. The owner cannot install that
        # process-wide bootstrap policy in a thread without changing its other sessions.
        raise AuthorityRefusal('runtime_coordination_required',
            detail='Cold config-only/safe sessions require their isolated worker for native compression')
    if store.sessions.get_model_config_value(target, CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY):
        raise AuthorityRefusal('unknown_execution', detail='A previous native compression has no confirmed outcome')
    return dict(prepared, native=True, native_policy=policy, native_config=config, native_model=model,
                native_runtime=runtime, native_thread_id=thread_id, native_resident=resident,
                native_session=session, native_live=live)


async def run_native_compress(authority, prepared):
    """Keep ownership until the synchronous native RPC AND subprocess cleanup have finished.

    A durable pending marker makes a process crash an unknown outcome rather than permission to
    repeat a possibly completed provider operation. The receipt transaction removes it on success.
    """
    from agent.codex_runtime import _ensure_codex_session, codex_turn_timeout
    from agent.runtime_scope import bind_profile_scope
    from agent.transports.codex_app_server import CodexAppServerError
    from gateway.session_context import scoped_current_session_id, scoped_session_key
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_scope
    store = authority_persistence(authority)
    target = prepared['snapshot']['target']
    claim = uuid.uuid4().hex
    prepared['native_claim'] = claim

    def compact():
        policy = prepared['native_policy']
        # Bind even on a single-profile host: off-turn work must never borrow launch-home state.
        with bind_profile_scope(Path(authority.profile_id), hydrate_secrets=not policy.ignore_user_config):
            with (policy_scope(policy, authority=authority),
                  scoped_session_key(prepared['native_live'].route), scoped_current_session_id(target)):
                session = prepared['native_session']
                owned = session is None
                owner = None
                if owned:
                    runtime = prepared['native_runtime']
                    owner = SimpleNamespace(
                        model=prepared['native_model'], provider=runtime.get('provider') or '',
                        requested_provider=(prepared['native_config'].get('model') or {}).get('provider'),
                        # Resume keeps the thread's original developer instructions, including
                        # ephemeral launch additions absent from sessions.system_prompt.
                        session_cwd=policy.cwd, _cached_system_prompt='',
                        session_id=target, _session_db=store, persistence=store,
                        # _ensure_codex_session reads the existing durable binding; a live-only
                        # thread with no binding cannot be recovered by a new connection.
                    )
                    _ensure_codex_session(owner, config=prepared['native_config'])
                    session = owner._codex_session
                try:
                    live = prepared['native_live']
                    # Share Stop's lock: it either latches before registration or reaches
                    # the bound adapter, with no unchecked gap between the two paths.
                    with live.event_stream.lock:
                        live.native_compression = session
                        if live.compression_interrupt_requested:
                            raise AuthorityRefusal('runtime_coordination_required', detail='Codex compression interrupted')
                    # Unlike an ordinary new turn, compression MUST NOT recover a failed resume
                    # by starting an empty thread. ensure_started raises on a different/missing ID.
                    if session.ensure_started() != prepared['native_thread_id']:
                        raise AuthorityRefusal('runtime_coordination_required', detail='Codex thread identity changed')
                    store.sessions.patch_model_config(target, {
                        CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY: claim, USAGE_ANCHOR_MODEL_CONFIG_KEY: None})
                    resident = prepared['native_resident']
                    if resident is not None:
                        resident._usage_anchor = resident._turn_base_usage_anchor = None
                        compressor = getattr(resident, 'context_compressor', None)
                        if compressor is not None:
                            compressor.last_prompt_tokens, compressor.last_completion_tokens = -1, 0
                            compressor.awaiting_real_usage_after_compression = True
                    result = session.compact_thread(turn_timeout=codex_turn_timeout())
                    if result.interrupted or result.error or result.should_retire:
                        if not result.interrupted and not result.should_retire:
                            # A confirmed provider failure is retryable; an interrupted/retired
                            # connection cannot prove whether the remote operation finished.
                            store.sessions.patch_model_config(target, {CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY: None})
                        raise AuthorityRefusal('runtime_coordination_required', detail=result.error or 'Codex compression interrupted')
                    prepared['native_result'] = result
                except BaseException:
                    # Closing joins/kills this subprocess before the claim gate can be released.
                    session.close()
                    resident = prepared['native_resident']
                    if resident is not None and getattr(resident, '_codex_session', None) is session:
                        resident._codex_session = None
                    raise
                finally:
                    if owned:
                        session.close()
                    with live.event_stream.lock:
                        live.native_compression = None

    task = asyncio.create_task(asyncio.to_thread(compact))
    try:
        await asyncio.shield(task)
    except (CodexAppServerError, TimeoutError) as exc:
        # Provider diagnostics can contain private thread/configuration data. Cleanup
        # already retired the failed adapter; never retry ensure_started on it here.
        raise AuthorityRefusal('runtime_coordination_required', detail=(
            'Codex native compression failed while restoring or compacting the existing thread')) from exc
    except asyncio.CancelledError:
        # Cancellation of a waiter never releases a thread still executing compact_thread.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.exception()  # observe a failure that completed alongside cancellation
        raise
    messages = [m.as_openai_message() for m in store.messages.read_conversation(target)]
    from agent.usage_anchor import capture_usage_anchor
    result = prepared['native_result']
    usage = result.token_usage_last or {}
    prepared['native_anchor'] = capture_usage_anchor(
        usage.get('inputTokens', 0), usage.get('outputTokens', 0), messages)
    prepared['message_count'] = len(messages)
    prepared['summary'] = {'headline': 'Codex native compression completed; chat history preserved.',
                           'native': True, 'noop': False}


def project_native_compress(authority, ref, live, result, prepared):
    """Only the just-committed operation updates live gauges; receipt replays do nothing."""
    resident = prepared.get('native_resident')
    if resident is not None:
        resident._usage_anchor = resident._turn_base_usage_anchor = prepared.get('native_anchor')
        compressor = getattr(resident, 'context_compressor', None)
        if compressor is not None:
            compressor.compression_count = getattr(compressor, 'compression_count', 0) + 1
            compressor.last_prompt_tokens = (prepared.get('native_anchor') or {}).get('prompt_tokens', -1)
            compressor.last_completion_tokens = 0
            compressor.awaiting_real_usage_after_compression = prepared.get('native_anchor') is None
    if live is not None:
        from gateway.session_usage import carried_compression_count
        live.compression_count = max(getattr(live, 'compression_count', 0) + 1,
                                     carried_compression_count(live, resident))


def _engine_compress(engine, head, tail, messages, request, memory_context):
    """One forced ``compress()`` on a plugin engine; None when it changed nothing or would grow the
    conversation (the agent path refuses a growing result the same way)."""
    from agent.conversation_compression import _supported_compression_kwargs
    from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
    from hermes_cli.partial_compress import rejoin_compressed_head_and_tail
    engine._last_compress_refused_would_grow = False
    compressed = engine.compress(json.loads(json.dumps(head)), **_supported_compression_kwargs(
        engine.compress, current_tokens=estimate_request_tokens_rough(head),
        focus_topic=request.focus_topic, force=True, memory_context=memory_context))
    if compressed == head:
        return None
    compressed = rejoin_compressed_head_and_tail(compressed, tail)
    if estimate_messages_tokens_rough(compressed) > estimate_messages_tokens_rough(messages):
        engine._last_compress_refused_would_grow = True  # read by the /compress report
        return None
    return compressed


def _end_engine(owner, session_id, messages):
    """End a one-off engine's session, then close the SessionDB it was bound with."""
    from agent.conversation_compression import close_context_engine_session_db
    try:
        owner.context_compressor.on_session_end(session_id, messages)
    except Exception:  # health: allow BLE001 -- releasing a one-off engine must not fail /compress
        logger.warning('context engine on_session_end failed', exc_info=True)
    close_context_engine_session_db(owner)


def _configured_context_length(config, model, provider, base_url, custom_providers):
    """The configured window agent init hands a plugin engine: ``model.context_length`` when it
    describes this runtime, else the matching custom provider's entry."""
    from agent.agent_init import _scope_context_length_to_default_runtime
    from hermes_cli.config import get_custom_provider_context_length
    model_cfg = config.get('model') if isinstance(config.get('model'), dict) else {}
    try:
        configured = int(model_cfg['context_length']) if model_cfg.get('context_length') is not None else None
    except (TypeError, ValueError):
        configured = None
    if configured is not None:
        route = SimpleNamespace(model=model, provider=provider, base_url=base_url)
        configured = _scope_context_length_to_default_runtime(
            route, config, model_cfg, custom_providers, configured, base_url)
    if configured is None and custom_providers:
        configured = get_custom_provider_context_length(
            model=model, base_url=base_url, custom_providers=custom_providers)
    return int(configured) if configured else None


def _plugin_engine(authority, policy, config, model, runtime, resident, target, owner):
    """The session's configured plugin context engine, or None for the built-in compressor.

    A resident agent's engine is the one bound to this session. A cold or managed-worker session
    gets the engine its frozen policy names, selected and bound the way agent init does, so a
    plugin engine compresses its own history instead of having it rewritten underneath it. That
    engine becomes ``owner``'s, which holds the plugin's SessionDB until ``_end_engine``."""
    from agent.context_compressor import ContextCompressor
    if resident is not None:
        engine = getattr(resident, 'context_compressor', None)
        return None if engine is None or isinstance(engine, ContextCompressor) else engine
    if policy.safe_mode:
        return None
    from agent.agent_init import _select_context_engine
    engine = _select_context_engine(config)
    if engine is None:
        return None
    from agent.model_metadata import get_model_context_length
    thresholds = (config.get('compression') or {}).get('model_thresholds')
    if isinstance(thresholds, dict) and thresholds:  # before update_model, like agent init
        engine.model_thresholds = {str(k): float(v) for k, v in thresholds.items()}
    from hermes_cli.config import get_compatible_custom_providers
    base_url, api_key = runtime.get('base_url') or '', runtime.get('api_key') or ''
    provider = runtime.get('provider') or ''
    providers = get_compatible_custom_providers(config)
    context_length = get_model_context_length(
        model, base_url=base_url, api_key=api_key, provider=provider, custom_providers=providers,
        config_context_length=_configured_context_length(config, model, provider, base_url, providers))
    engine.update_model(model=model, context_length=context_length, base_url=base_url, api_key=api_key,
                        provider=provider, api_mode=runtime.get('api_mode') or '')
    owner.context_compressor = engine
    bind = getattr(engine, 'bind_session_state', None)
    if callable(bind):
        from agent.conversation_compression import context_engine_persistence, context_engine_session_db
        from gateway.session_persistence import authority_persistence
        store = authority_persistence(authority)
        bind(session_db=context_engine_session_db(owner, store), session_id=target,
             **context_engine_persistence(bind, store))
    return engine


def _platform(source):
    platform = getattr(source, 'platform', None)
    return getattr(platform, 'value', platform) or 'cli'


async def finish_compress_engine(authority, prepared, result):
    """After the receipt transaction: a committed ``/compress`` (``result``) gets the agent path's
    post-commit notification, the engine's compression boundary plus the relay/metrics segment
    hand-off. A cold session's engine was built for this compression only, so it gets the session
    end a resident agent's boundary eviction gives, committed or not. An exact retry (no
    ``engine_owner``) notifies nothing."""
    from agent.conversation_compression import _notify_context_engine_compression_complete
    from gateway.run import _async_profile_runtime_scope
    owner = (prepared or {}).get('engine_owner')
    if owner is None or (result is None and not owner.owned):
        return

    def notify():
        if result is not None:
            _notify_context_engine_compression_complete(owner, new_session_id=result['target_session_id'],
                                                        old_session_id=result['previous_target_session_id'])
        if owner.owned:
            target = result['target_session_id'] if result is not None else prepared['snapshot']['target']
            _end_engine(owner, target, prepared['messages'])
    try:
        async with _async_profile_runtime_scope(Path(authority.profile_id)):
            await asyncio.to_thread(notify)
    except Exception:  # health: allow BLE001 -- the compaction is committed; an engine failure must not fail the reply
        logger.warning('context engine compression notification failed', exc_info=True)


async def fire_post_compaction_hook(authority, prepared, result):
    """``post_compaction`` for a committed ``/compress``: this path summarizes outside the agent's
    ``compress_context``, so it fires here, after the commit, in the session's profile."""
    from agent.compaction_events import fire_post_compaction
    from gateway.run import _async_profile_runtime_scope
    target, previous = result['target_session_id'], result['previous_target_session_id']
    try:
        async with _async_profile_runtime_scope(Path(authority.profile_id)):
            await asyncio.to_thread(
                fire_post_compaction, session_id=target, old_session_id='' if previous == target else previous,
                kind='summarize', reason='manual', **prepared['post_compaction'])
    except Exception:  # the compaction is committed; a plugin-side failure must not fail the reply
        logger.warning('post_compaction hook delivery failed', exc_info=True)


def _request_tokens(agent, messages, row=None):
    """Main's /compress request estimate: the agent's system prompt and tool schemas plus the messages.
    No resident agent (a cold session): the prompt and tools[] pin the session row stores, which the
    next agent restores and sends, so the figure matches what main's resident agent reported."""
    from agent.model_metadata import estimate_request_tokens_rough
    prompt = getattr(agent, '_cached_system_prompt', '') or ''
    tools = getattr(agent, 'tools', None) or None
    if agent is None and isinstance(row, dict):
        prompt = row.get('system_prompt') or ''
        try:
            pin = json.loads(row.get('tool_names') or 'null')
        except (TypeError, ValueError):
            pin = None  # a pin hash whose row was swept resolves to itself
        from agent.tool_snapshot import pinned_tool_defs
        tools = pinned_tool_defs(pin) or None
    return estimate_request_tokens_rough(messages, system_prompt=prompt, tools=tools)
