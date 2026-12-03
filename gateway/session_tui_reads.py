"""Main's TUI text for the session reads its sidecar answered itself: /status, /context.

On main the TUI's ``slash.exec`` never reached the messaging gateway's handlers: ``/status`` was
``session.status`` (``Hermes TUI Status``), ``/context`` was ``_format_live_context_output`` (the
conversation counts, then the desktop gauge's category table). A TUI session on the shared owner
gets the same lines here, read from the owner's live agent and stored row; every other surface keeps
the gateway's own handlers (``gateway/session_commands.py``). ``/cron``, the classic CLI's handler
that main's TUI ran in its slash worker, is gateway/session_cron_commands.py.
"""
from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from pathlib import Path

from gateway.session_persistence import authority_persistence
from persistence.conversation.messages import ConversationRequest

# The TUI surfaces whose /status and /context read as main's TUI sidecar did.
_TUI_SOURCES = frozenset({'tui'})


def tui_read(policy, name: str, arg: str):
    """The renderer for a TUI session's read of *name*, or None to keep the gateway handler."""
    if policy is None or policy.source not in _TUI_SOURCES:
        return None
    if name == 'status':
        return _status
    if name == 'context':
        return _context
    return None


def _stored_id(authority, ref) -> str:
    with contextlib.suppress(Exception):
        return authority_persistence(authority).bindings.receipt(ref.session_id).entry['session_id'] or ref.session_id
    return ref.session_id


def _context_id(authority, ref) -> str:
    """The compression tip the session's model context lives in; the runtime id may still name a parent."""
    return authority_persistence(authority).lineage.tip(_stored_id(authority, ref))


def _model_history(store, tip) -> list:
    """The tip's working context: its active rows as live replay loads them, minus the ``session_meta``
    bookkeeping the gateway strips before the model sees history. Superseded segments are not read."""
    return [m.as_openai_message() for m in store.messages.read_conversation(
        tip, ConversationRequest(repair_alternation=True, include_row_ids=True)) if m.role != 'session_meta']


def _status(authority, ref, live, policy, agent, arg) -> str:
    """``tui_gateway/methods_session.py`` ``session.status`` on main, for the owner's session."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.status_report import build_status_fields, egress_status_lines, status_lines
    from tui_gateway import server
    stored = _stored_id(authority, ref)
    row = {}
    with contextlib.suppress(Exception):
        if (record := authority_persistence(authority).sessions.get(stored)) is not None:
            row = {'started_at': record.started_at, 'last_activity_at': record.last_activity_at, 'title': record.title}
    running = authority._handle(ref).execution_state != 'idle'
    fields = build_status_fields(
        stored, agent, row, model=policy.current_model(authority) if agent is None else None,
        provider=policy.provider if agent is None else None,
        tokens=getattr(agent, 'session_total_tokens', 0) if agent is not None else None,
        agent_running=running, home=authority.profile_id)
    if fields['provider'] == 'custom':  # the adapter's billing class: show the entry the session runs on
        from hermes_cli.runtime_provider_custom import session_provider_identity
        with _profile_runtime_scope(Path(authority.profile_id)):
            fields['provider'] = session_provider_identity('custom', getattr(agent, 'requested_provider', None),
                getattr(agent, 'base_url', None) or policy.base_url, fields['model'])
    project = server._project_info_for_cwd(policy.cwd)
    with _profile_runtime_scope(Path(authority.profile_id)):  # /egress's section reads the owner's profile
        egress = egress_status_lines()
    return '\n'.join([
        'Hermes TUI Status', '', *status_lines(fields, 'session_id', 'path'),
        *([f"Project: {project['name']}"] if project else []),
        *status_lines(fields, 'title', 'model', 'created', 'last_activity', 'tokens', 'agent_running'), *egress])


def _context(authority, ref, live, policy, agent, arg) -> str:
    """Main's ``_format_live_context_output``: counts by role, model/provider, then the category
    table off the live agent (``render_context_breakdown_lines(grid=False)``), else the stored usage."""
    stored = _context_id(authority, ref)
    rows = []
    with contextlib.suppress(Exception):
        rows = [m.as_openai_message() for m in authority_persistence(authority).messages.read_conversation(
            stored, ConversationRequest(include_lineage=True, include_row_ids=True))]
    from gateway.session_controls import display_projection
    messages = display_projection(rows, authority.profile_id) if rows else []
    breakdown: list[str] = []
    if agent is not None:
        with contextlib.suppress(Exception):
            from agent.context_breakdown import (
                compute_context_details, compute_session_context_breakdown, render_context_breakdown_lines)
            payload = compute_session_context_breakdown(agent, _model_history(authority_persistence(authority), stored))
            details = None
            if arg.strip().lower() in {'all', 'full', 'details'}:
                with contextlib.suppress(Exception):
                    details = compute_context_details(agent)
            breakdown = render_context_breakdown_lines(payload, details=details, grid=False)
    lines = [f'Conversation: {len(messages)} messages' if messages else 'Conversation is empty (no messages yet).']
    roles = Counter(str(msg.get('role') or 'unknown') for msg in messages)
    lines.append('  ' + ', '.join(f'{r}: {roles.get(r, 0)}' for r in ('user', 'assistant', 'tool', 'system')))
    if model := (getattr(agent, 'model', '') if agent is not None else '') or policy.current_model(authority):
        lines.append(f'Model: {model}')
    # Main read the provider off the compute-host metadata mirror, which a local session never
    # filled, so its TUI always printed ``auto`` here; kept as main's text.
    lines.append('Provider: auto')
    if breakdown:
        return '\n'.join([*lines, '', *breakdown])
    compressor = getattr(agent, 'context_compressor', None) if agent is not None else None
    used, maximum = (int(getattr(compressor, name, 0) or 0) for name in ('last_prompt_tokens', 'context_length'))
    if used and maximum:
        lines.append(f'Context usage: {used:,} / {maximum:,} tokens ({used / maximum * 100:.1f}%)')
    elif used:
        lines.append(f'Context usage: {used:,} tokens')
    if count := int(getattr(compressor, 'compression_count', 0) or 0):
        lines.append(f'Compressions: {count:,}')
    return '\n'.join(lines)


async def run_tui_read(authority, ref, live, policy, render, arg) -> dict:
    """Render off the owner loop, inside the owning profile and the session's workspace."""
    from gateway.session_authorities import owner_scope
    from gateway.session_commands import _session_workspace
    agent = authority.agent(ref)

    def build():
        with owner_scope(authority), _session_workspace(authority.runner, live.source):
            return render(authority, ref, live, policy, agent, arg)
    return {'type': 'exec', 'output': await asyncio.to_thread(build)}


async def context_breakdown(connection, ref, params) -> dict:
    """``session.context_breakdown`` on the owner: the category estimate (``compute_session_context_
    breakdown``) and context-file manifest of this session's resident agent over its compression tip's
    model history, built in the session's workspace. With no resident agent (not run since the gateway
    started, or reaped): the same categories from what the session froze (``_stored_breakdown``) beside
    its stored usage."""
    from gateway.session_busy_controls import authorize
    from persistence.core.errors import AuthorityRefusal
    if set(params) - {'session_id', 'profile'} or not isinstance(ref.session_id, str) or not ref.session_id:
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:read')
    authority = connection.authority
    live = authority.sessions.get(ref.session_id)
    if live is None:
        raise AuthorityRefusal('not_found')
    agent = authority.agent(ref)
    usage = None
    if agent is None:
        from gateway.session_usage import stats
        usage = await stats(connection, ref, {'session_id': ref.session_id})
        usage = usage.get('usage') if isinstance(usage.get('usage'), dict) else usage
    from gateway.session_authorities import owner_scope
    from gateway.session_commands import _session_workspace

    def build():
        from agent.context_breakdown import compute_session_context_breakdown
        from agent.context_file_sources import context_file_sources_for_agent
        store = authority_persistence(authority)
        with owner_scope(authority), _session_workspace(authority.runner, live.source):
            tip = _context_id(authority, ref)
            # Agentless, the categories come from the frozen prompt and tools pin, which a compute worker
            # can rewrite (session.prompt / session.tools) without moving the transcript.
            row = None if agent is not None else store.sessions.get(tip)
            # A revision probe is two indexed reads; the rebuild walks the whole transcript and the
            # system prompt. Reuse the payload while neither the transcript nor the agent moved.
            key = (id(agent), _agent_context_marks(agent), store.messages.conversation_revision(tip),
                   *((row.system_prompt, row.tool_pin, row.prompt_cache_clock, row.model, row.model_config)
                     if row is not None else (None,) * 5))
            cached = live.context_breakdown
            if cached is not None and cached[0] == key:
                return dict(cached[1])
            conversation = _model_history(store, tip)
            if agent is None:
                payload = _stored_breakdown(row, conversation, usage, tip=tip, store=store)
            else:
                payload = compute_session_context_breakdown(agent, conversation)
                payload['context_files'] = context_file_sources_for_agent(agent)
            live.context_breakdown = (key, payload)
            return dict(payload)

    def gauge(payload):
        # Outside the cache: the window follows the profile's config, which no cache key covers.
        with owner_scope(authority):
            return {**payload, **_idle_gauge(payload, _idle_window(authority, live))}
    payload = await asyncio.to_thread(build)
    return await asyncio.to_thread(gauge, payload) if agent is None else payload


def _stored_breakdown(row, conversation, usage, *, tip, store) -> dict:
    """``stored_context_breakdown`` over the session row's frozen system prompt and tools[] pin (*row*, a
    ``SessionRecord`` or None), beside its stored usage and saved prompt-cache clock. Tools are measured as
    the next agent restores them (``pinned_tool_defs``); a pin hash whose row was swept reads as no pin."""
    from agent.context_breakdown import stored_context_breakdown
    from agent.prompt_cache_clock import current_generation, stored_cache_window
    from agent.tool_snapshot import pinned_tool_defs
    breakdown = {'categories': [], 'estimated_total': 0}
    # No prompt until an agent first built one: nothing to measure yet, the contract's pre-build shape.
    if prompt := (row.system_prompt if row is not None else None):
        breakdown = stored_context_breakdown(prompt, pinned_tool_defs(row.tool_pin), conversation)
    return {**breakdown, 'context_max': int(usage.get('context_max') or 0),
            'context_percent': int(usage.get('context_percent') or 0), 'context_used': int(usage.get('context_used') or 0),
            'context_estimated': bool(usage.get('context_estimated', False)),
            'context_source': str(usage.get('context_source') or 'provider_usage'), 'model': str(usage.get('model') or ''),
            'prompt_cache': stored_cache_window(row.prompt_cache_clock if row is not None else None, session_id=tip,
                                                generation=current_generation(store.usage, tip),
                                                saved_route=_saved_route(row))}


def _idle_gauge(payload: dict, window: int) -> dict:
    """The meter fields for a session no agent holds. Stored usage keeps cumulative counters, never the
    window, so the meter had no capacity to draw against and showed a bare token total until a turn rebuilt
    the agent. With a locally known *window* it draws the breakdown's estimate against it."""
    used = int(payload.get('estimated_total') or 0)
    if payload.get('context_max') or not used or not window:
        return {}
    used = min(used, window)
    return {'context_max': window, 'context_percent': max(0, min(100, round(used / window * 100))),
            'context_used': used, 'context_estimated': True, 'context_source': 'local_estimate'}


def _idle_window(authority, live) -> int:
    """The window the session's next turn would get, from LOCAL knowledge only. The status bar reads this
    on every open, so it never asks a provider (a cold resolver probes endpoints, and Bedrock's probe is a
    model call), never reads a credential, and an unknown window is 0 (the token total), never a guess."""
    from gateway.session_policy import policy_for_source
    try:
        policy = policy_for_source(authority.runner, live.source)
        if policy is None:
            return 0
        config, model = policy.effective(authority, secrets=False)
        return _local_context_length(config, str(model or ''), *_idle_route(config))
    except Exception:  # health: allow BLE001 -- an unreadable route leaves the read's token total
        return 0


def _local_context_length(config: dict, model: str, provider: str, base_url: str) -> int:
    """``get_model_context_length``'s answer from its offline steps only, in its order: the configured
    pin for this route, ``model_overrides`` / ``custom_providers``, the endpoint-scoped table, the provider
    profile's own bound, the window this machine persisted for the endpoint, OpenRouter's catalog as last
    fetched (an OpenRouter or unknown provider), the offline models.dev catalog, the shipped table. 0 when none knows it (the resolver would probe, then guess 256K)."""
    from agent import model_metadata as mm
    from agent.models_dev import lookup_models_dev_context
    from gateway.session_mutation_compress import _configured_context_length
    from hermes_cli.config import get_compatible_custom_providers
    from providers import get_provider_profile
    custom = get_compatible_custom_providers(config)
    bare = mm._strip_provider_prefix(model) if model else ''
    if not bare:
        return 0
    effective = provider  # the resolver's step-5 provider: a generic route is named by its URL
    if base_url and provider in {'', 'openrouter', 'custom'}:
        effective = mm._infer_provider_from_url(base_url) or provider
    steps = (
        lambda: _configured_context_length(config, model, provider, base_url, custom),
        lambda: mm._config_override_context_length(bare, base_url, provider, custom),
        lambda: mm._endpoint_scoped_context_length(bare, base_url) if base_url else None,
        lambda: (profile := get_provider_profile(provider)) and profile.get_model_context_length(bare),
        lambda: (mm.get_cached_context_length(bare, base_url)
                 if base_url and not mm._skip_persistent_context_cache(base_url, provider) else None),
        lambda: ((mm._load_model_metadata_disk_cache().get(bare) or {}).get('context_length')
                 if effective in {'openrouter', ''} else None),
        lambda: lookup_models_dev_context(effective, bare) if effective else None,
        lambda: (hit := mm._longest_key_match(mm.DEFAULT_CONTEXT_LENGTHS, bare.lower())) and hit[1],
    )
    return next((int(ctx) for step in steps if type(ctx := step()) is int and ctx > 0), 0)


def _idle_route(config: dict) -> tuple[str, str]:
    """``(provider, base_url)`` of the route *config* names: its ``model.base_url``, else the endpoint the
    provider routes to."""
    model_cfg = config.get('model') if isinstance(config.get('model'), dict) else {}
    provider = str(model_cfg.get('provider') or '')
    return provider, str(model_cfg.get('base_url') or '') or _provider_url(provider, config)


def _provider_url(provider: str, config: dict) -> str:
    """The endpoint *provider* routes to, from config and the provider tables (no credential read): a
    session switched to a named endpoint persists only the provider name. OpenRouter is the one built-in
    the registry leaves out; its canonical URL is the one its windows are persisted under."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider_custom import _entry_url, _get_named_custom_provider
    from hermes_constants import OPENROUTER_BASE_URL
    if not provider:
        return ''
    entry = _get_named_custom_provider(provider, config=config, resolve_credentials=False)
    if entry:
        return str(_entry_url(entry) or '').rstrip('/')
    name = provider.strip().lower()
    if name == 'openrouter':
        return OPENROUTER_BASE_URL
    return str(getattr(PROVIDER_REGISTRY.get(name), 'inference_base_url', '') or '').rstrip('/')


def _saved_route(row) -> tuple:
    """``(provider, base_url, model)`` as the row persists them (``session.mutate`` writes the model and
    ``model_config.provider``; ``update_session_model`` also the base_url)."""
    if row is None:
        return None, None, None
    config = row.model_config
    return config.get('provider'), config.get('base_url'), row.model


def _agent_context_marks(agent) -> tuple:
    """What the breakdown reads off the agent besides the transcript: model, toolset size, window,
    measured prompt tokens, compressions and the usage anchors."""
    comp = getattr(agent, 'context_compressor', None)
    return (getattr(agent, 'model', None), getattr(agent, 'provider', None), len(getattr(agent, 'tools', None) or ()),
            *(getattr(comp, name, None) for name in ('context_length', 'last_prompt_tokens', 'compression_count')),
            repr(getattr(agent, '_turn_base_usage_anchor', None)), repr(getattr(agent, '_usage_anchor', None)))
