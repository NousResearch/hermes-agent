"""A viewer's model and reasoning picks on a messaging chat (Telegram, Discord, ...), #141152.

Desktop and the TUI send ``session.mutate`` ``model`` / ``reasoning`` for whatever session they show.
A LOCAL session commits the pick into its frozen policy; a messaging chat has no frozen policy, so
that path refused it with ``runtime_coordination_required`` and the reasoning pill waited forever for
a level. The chat's own ``/model`` and ``/reasoning`` set a per-chat override that its next turn
resolves (``_record_model_switch``, ``_apply_reasoning_selection``). A viewer's pick sets that same
override, so the chat and every viewer see one setting.

The mutation names the session a viewer resumed, which for a compressed chat is its lineage root
(``messaging_owner_ref``): the fences are checked on that row and the override is keyed by the lane's
route, so it applies to the compression tip the next turn writes.
"""
import asyncio

from gateway.model_switch_mark import mark_switch
from persistence.core.errors import AuthorityRefusal

CHAT_PICKS = frozenset({'model', 'reasoning'})


def is_chat_pick(live, operation):
    from gateway.config import Platform
    return operation in CHAT_PICKS and live is not None and live.source.platform != Platform.LOCAL


def _platform_key(live):
    from gateway.run import _platform_config_key
    return _platform_config_key(live.source.platform)


def _apply_reasoning(runner, live, effort):
    """``/reasoning <level>`` (``None``: ``/reasoning reset``) as the chat would run it."""
    if effort == 'persistent':
        from gateway.session_mutation_model import refuse_persistent
        route = _messaging_route(runner, live)
        refuse_persistent(effort, *route, 'payload.effort')
        return runner._apply_reasoning_selection(live.route, _platform_key(live), effort, resolved_route=route)
    return runner._apply_reasoning_selection(live.route, _platform_key(live), 'reset' if effort is None else effort)


async def _pick_model(authority, owner, live, payload, row):
    """The chat's ``/model <name> [--provider p]`` resolution, guarded like a LOCAL pick, then committed
    as its session override. Returns the receipt fields, or the guard's confirmation request."""
    from gateway.session_mutation_model import _Route, _selection_guard_refusal, is_model_reset, resolve_model_pick
    from gateway.slash_commands_model import _ModelSwitchContext, _model_switch_skew_guard
    from hermes_constants import get_hermes_home
    runner = authority.runner
    ctx = _ModelSwitchContext(session_key=live.route, source=live.source,
                              config_path=get_hermes_home() / 'config.yaml', persist_global=False)
    ctx.read_config()
    if is_model_reset(payload):  # the chat's own `/model reset`: its override goes, its reply is the note
        note = await runner._handle_model_reset(None, ctx)
        return {'model': (await asyncio.to_thread(messaging_route_info, runner, live))['model'], 'note': note}
    # After a restart the chat's saved provider/base_url is only on disk: resolve against it, not
    # config.yaml's provider, or the record step overwrites it (as run_turn_prepare rehydrates).
    runner._rehydrate_session_model_override(live.route)
    ctx.apply_override(runner._session_model_override(live.route) or {})
    # The slash-command wrapper formats failures as text and drops the resolved provider.
    if error := _model_switch_skew_guard():
        raise AuthorityRefusal('model_resolution_failed', detail=error)
    result = await asyncio.to_thread(resolve_model_pick, raw_input=payload['model'],
        current_provider=ctx.current_provider, current_model=ctx.current_model, current_base_url=ctx.current_base_url,
        current_api_key=ctx.current_api_key, explicit_provider=payload.get('provider', ''), is_global=False,
        user_providers=ctx.user_provs, custom_providers=ctx.custom_provs)
    if payload.get('reasoning') == 'persistent':
        from gateway.session_mutation_model import refuse_persistent
        refuse_persistent(payload['reasoning'], result.target_provider, result.new_model,
                          result.base_url, result.api_mode, 'payload.reasoning')
    snapshot = {'target': owner.session_id, 'target_revision': row.revision}
    current = _Route(ctx.current_provider, ctx.current_model, ctx.current_base_url, ctx.current_api_key)
    refusal = await _selection_guard_refusal(authority, live, payload, snapshot, current, result)
    if refusal is not None:
        return refusal
    # No in-place swap of the cached agent: a turn may be running on it. The override is what the
    # next turn builds from, and the record step evicts the cached agent.
    await runner._record_model_switch(result, ctx, source=live.source, one_turn=False, picker=True)
    await asyncio.to_thread(mark_switch, runner, live.route)
    fields = {'model': result.new_model, 'provider': result.target_provider}
    if result.retires_on:
        fields['retires_on'] = result.retires_on
    if 'reasoning' in payload:
        _apply_reasoning(runner, live, payload['reasoning'])
        fields['effort'] = payload['reasoning']
    return fields


async def apply_chat_pick(authority, ref, owner, live, params, *, principal_id):
    """Apply a ``model`` / ``reasoning`` mutation to the messaging chat *live* mounted on *owner* (the
    caller authorized control and holds its mutation lock). The fences are the mount's, the ones
    ``session.resume`` handed the viewer; comparing them with a compression segment's row refused a
    pick on a compressed chat with ``stale_generation``. The receipt is keyed on that mount too: an
    exact retry answers its stored receipt without re-applying the override, and the commit bumps the
    mount's revision, so a retry of an older pick refuses ``revision_conflict``."""
    from gateway.session_persistence import authority_persistence
    from persistence.authority.runtime import ChatPickParams, SessionRuntimeState, chat_pick_key, parse_mutation
    operation, payload = params['operation'], params['payload']
    parse_mutation(operation, payload)
    pick = ChatPickParams(request_id=params['request_id'], operation=operation, payload=payload,
                          expected_revision=params['expected_revision'],
                          expected_generation=params.get('expected_generation'))
    key, digest = chat_pick_key(principal_id, owner.session_id, pick)
    runtime = authority_persistence(authority).runtime
    fenced = dict(key=key, digest=digest, session_id=owner.session_id, params=pick)
    row = await asyncio.to_thread(runtime.prepare_chat_pick, authority.epoch, **fenced)
    if not isinstance(row, SessionRuntimeState):
        return row  # an exact retry's stored receipt
    runner = authority.runner
    if operation == 'reasoning':
        await asyncio.to_thread(_apply_reasoning, runner, live, payload['effort'])
        fields = {'effort': payload['effort']}
    else:
        async with runner._model_switch_lock():
            fields = await _pick_model(authority, owner, live, payload, row)
    if fields.get('status') == 'confirmation_required':
        return {'session_id': ref.session_id, 'operation': operation, **fields}
    retires_on = fields.pop('retires_on', None)  # for the reply only, never the stored receipt
    result = {'session_id': ref.session_id, 'operation': operation, 'revision': row.revision,
              'execution_generation': row.generation, **fields}
    result = await asyncio.to_thread(runtime.commit_chat_pick, authority.epoch, **fenced, result=result)
    from gateway.session_local import publish_local_session_info
    # Every viewer repaints its model and reasoning pill, as after a LOCAL pick.
    publish_local_session_info(authority, owner, live=live)
    return {**result, 'retires_on': retires_on} if retires_on else result


def messaging_route_info(runner, live):
    """``model`` and the effort fields a messaging chat's next turn resolves, without building an agent
    or resolving credentials: session ``/model`` > ``channel_overrides`` > config.yaml, and the session
    ``/reasoning`` > per-model > global level (``_resolve_session_reasoning_config``)."""
    from gateway.session_local import effort_fields
    provider, model, base_url, api_mode = _messaging_route(runner, live)
    reasoning = runner._resolve_session_reasoning_config(source=live.source, session_key=live.route, model=model)
    tier = runner._resolve_session_service_tier(source=live.source, session_key=live.route)
    return {'model': model, 'provider': provider, **effort_fields(reasoning, tier, model, provider, base_url, api_mode)}


def _messaging_route(runner, live):
    from gateway.run import _load_gateway_config, _resolve_gateway_model
    from gateway.session_local import _resolved_provider_identity
    config = _load_gateway_config()
    block = config.get('model')
    block = block if isinstance(block, dict) else {}
    model, provider, base_url = _resolve_gateway_model(config), block.get('provider'), block.get('base_url')
    channel = runner._channel_override_for(live.source)
    if channel is not None:
        model, provider = channel.model or model, channel.provider or provider
    override = runner._session_model_override(live.route) or runner.session_store.get_model_override(live.route) or {}
    model = override.get('model') or model
    provider = override.get('provider') or provider
    # A channel or session provider without an explicit endpoint uses its own default.
    base_url = override.get('base_url') or (base_url if provider == block.get('provider') else None)
    # The wire level clamps per api_mode (a Codex app-server route keeps ``ultra``); config.yaml's
    # api_mode belongs to its own provider only.
    api_mode = override.get('api_mode') or (block.get('api_mode') if provider == block.get('provider') else None)
    resolved_provider = _resolved_provider_identity(provider, None, base_url, model, config=config)
    return resolved_provider, model, base_url, api_mode
