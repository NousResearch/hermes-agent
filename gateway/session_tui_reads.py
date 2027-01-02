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
import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from gateway.session_persistence import authority_persistence
from persistence.conversation.messages import ConversationRequest
from persistence.gateway.routing import gateway_runtime

if TYPE_CHECKING:
    from agent.codex_responses_adapter import NativeReplayRoute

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
    from hermes_cli.status_report import build_status_fields, status_lines, status_sections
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
        sections = status_sections(fields["provider"])
    return '\n'.join([
        'Hermes TUI Status', '', *status_lines(fields, 'session_id', 'path'),
        *([f"Project: {project['name']}"] if project else []),
        *status_lines(fields, 'title', 'model', 'created', 'last_activity', 'tokens', 'agent_running'), *sections])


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
            from agent.compaction.ui.display import (
                compute_context_details, live_context_breakdown, render_context_breakdown_lines)
            payload = live_context_breakdown(agent, _model_history(authority_persistence(authority), stored),
                                             replay=_resident_replay(authority, live, agent))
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
    from agent.compaction.ui.display import context_snapshot
    snapshot = context_snapshot(agent) if agent is not None else None
    if snapshot is not None and snapshot.has_reading:
        lines.append(f'Context usage: {snapshot.used_tokens:,} / {snapshot.context_window:,} tokens '
                     f'({snapshot.percent}%)')
    elif snapshot is not None and snapshot.prompt_tokens:
        lines.append(f'Context usage: {snapshot.used_tokens:,} tokens')
    if snapshot is not None and (count := snapshot.compression_count):
        lines.append(f'Compressions: {count:,}')
    if agent is None:  # a resident agent's breakdown carries its own miss line
        from agent.prompt_cache_lifecycle.miss import render_miss_line
        from gateway.session_usage import held_cache_miss
        if miss_line := render_miss_line(held_cache_miss(authority, ref, stored)):
            lines.append(miss_line)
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
    from gateway.session_local_migration import local_segment_owner
    ref = local_segment_owner(connection.authority, connection.actor, ref)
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
        from agent.compaction.ui.display import live_context_breakdown
        from agent.context_file_sources import context_file_sources_for_agent
        store = authority_persistence(authority)
        with owner_scope(authority), _session_workspace(authority.runner, live.source):
            tip = _context_id(authority, ref)
            # Agentless, the categories come from the frozen prompt and tools pin, which a compute worker
            # can rewrite (session.prompt / session.tools) without moving the transcript.
            row = None if agent is not None else store.sessions.get(tip)
            window, replay = (_idle_context(authority, live, row) if agent is None
                              else (0, _resident_replay(authority, live, agent)))
            # A revision probe is two indexed reads; the rebuild walks the whole transcript and the
            # system prompt. Reuse the payload while neither the transcript nor the agent moved.
            key = (id(agent), replay, _agent_context_marks(agent), store.messages.conversation_revision(tip),
                   *((row.system_prompt, row.tool_pin, row.prompt_cache_clock, row.model, row.model_config)
                     if row is not None else (None,) * 5))
            cached = live.context_breakdown
            if cached is not None and cached[0] == key:
                payload = cached[1]
            else:
                conversation = _model_history(store, tip)
                if agent is None:
                    payload = _stored_breakdown(row, conversation, usage, tip=tip, store=store, replay=replay)
                else:
                    payload = live_context_breakdown(agent, conversation, replay=replay)
                    payload['context_files'] = context_file_sources_for_agent(agent)
                live.context_breakdown = (key, payload)
            if agent is not None:
                return dict(payload)
            # A window edit alone doesn't change the categories, and a worker publishes its miss ledger without
            # moving the transcript: apply both on every read, never inside the cached categories.
            result = {**payload, **_idle_gauge(payload, window)}
            from gateway.session_usage import held_cache_miss
            if (miss := held_cache_miss(authority, ref, tip)) is not None:
                result['prompt_cache_miss'] = miss
            return result

    return await asyncio.to_thread(build)


def _stored_breakdown(row, conversation, usage, *, tip, store, replay: NativeReplayRoute | None) -> dict:
    """``stored_context_breakdown`` over the session row's frozen system prompt and tools[] pin (*row*, a
    ``SessionRecord`` or None), beside its stored usage and saved prompt-cache clock. Tools are measured as
    the next agent restores them (``pinned_tool_defs``); a pin hash whose row was swept reads as no pin."""
    from agent.compaction.ui.display import stored_context_breakdown
    from agent.prompt_cache_clock import current_generation, stored_cache_window
    from agent.tool_snapshot import pinned_tool_defs
    from agent.compaction.context_accounting import anchored_reading
    from persistence.workers.vocabulary import USAGE_ANCHOR_MODEL_CONFIG_KEY
    breakdown = {'categories': [], 'estimated_total': 0}
    # No prompt until an agent first built one: nothing to measure yet, the contract's pre-build shape.
    if prompt := (row.system_prompt if row is not None else None):
        breakdown = stored_context_breakdown(prompt, pinned_tool_defs(row.tool_pin), conversation, replay=replay)
    # The last provider reading while it still prices this transcript (what a resident agent would show).
    used, source = anchored_reading(conversation, (row.model_config if row is not None else {}).get(
        USAGE_ANCHOR_MODEL_CONFIG_KEY)) or (int(usage.get('context_used') or 0), usage.get('context_source'))
    return {**breakdown, 'context_max': int(usage.get('context_max') or 0),
            'context_percent': int(usage.get('context_percent') or 0), 'context_used': used,
            'context_estimated': bool(usage.get('context_estimated', False)) or source == 'provider_usage_plus_estimate',
            'context_source': str(source or 'provider_usage'), 'model': str(usage.get('model') or ''),
            'prompt_cache': stored_cache_window(row.prompt_cache_clock if row is not None else None, session_id=tip,
                                                generation=current_generation(store.usage, tip),
                                                saved_route=_saved_route(row))}


def _idle_gauge(payload: dict, window: int) -> dict:
    """The meter fields for a session no agent holds. Stored usage keeps cumulative counters, never the
    window, so the meter had no capacity to draw against and showed a bare token total until a turn rebuilt
    the agent. With a locally known *window* it draws the stored reading against it: the last provider
    reading while it still prices the transcript, else the breakdown's estimate."""
    measured = bool(payload.get('context_used')) and payload.get('context_source') in (
        'provider_usage', 'provider_usage_plus_estimate')
    used = int(payload['context_used']) if measured else int(payload.get('estimated_total') or 0)
    if payload.get('context_max') or not used or not window:
        return {}
    used = min(used, window)
    return {'context_max': window, 'context_percent': max(0, min(100, round(used / window * 100))),
            'context_used': used, 'context_estimated': not measured or payload['context_source'] != 'provider_usage',
            'context_source': payload['context_source'] if measured else 'local_estimate'}


def _idle_context(authority, live, row) -> tuple[int, NativeReplayRoute | None]:
    """Resolve window and checkpoint eligibility from the same owner-scoped route as the next turn."""
    from gateway.session_policy import policy_for_source, profile_read_scope
    try:
        policy = policy_for_source(authority.runner, live.source)
        if policy is None:
            return 0, None
        with profile_read_scope(policy, authority, for_turn=True):
            config, model = policy.effective(authority, secrets=False)
            launch_url = json.loads(policy.request_json).get('base_url')
            window = _idle_lookup(config, model, row, launch_url=launch_url)
            return window, _idle_replay(authority, policy, config, model, row, launch_url)
    except Exception:  # health: allow BLE001 -- an unreadable route leaves the breakdown without a gauge
        return 0, None


def _resident_replay(authority, live, agent) -> NativeReplayRoute | None:
    from gateway.session_policy import policy_for_source
    if getattr(agent, 'api_mode', None) != 'codex_responses':
        return None
    policy = policy_for_source(authority.runner, live.source)
    return _policy_replay(authority, policy, agent)


def _idle_replay(authority, policy, config, model, row, launch_url) -> NativeReplayRoute | None:
    """Only reuse a saved Responses transport while it still describes the session's route."""
    if row is None or not model:
        return None
    runtime = gateway_runtime(row.model_config)
    if runtime.api_mode != 'codex_responses':
        return None
    provider, url = _idle_route(config, model, row)
    block = config.get('model') if isinstance(config.get('model'), dict) else {}
    if runtime.provider != provider or (runtime.base_url or '').rstrip('/') != url.rstrip('/'):
        return None
    mode = block.get('api_mode') or runtime.api_mode
    if provider == 'openai-codex':
        from hermes_cli.runtime_provider import _pool_entry_mode_and_url
        _, configured = _pool_entry_mode_and_url(provider, None, block, model, '')
    else:
        from hermes_cli.runtime_provider import _detect_api_mode_for_url
        from hermes_cli.runtime_provider_custom import _get_named_custom_provider
        # The named runtime resolves both api_mode and transport on the selected entry,
        # not on the model block. Changing only the protocol leaves the saved URL intact.
        entry = _get_named_custom_provider(provider, config=config, resolve_credentials=False)
        configured = _configured_url(config, provider, launch_url)
        if entry:
            mode = entry.get('api_mode') or _detect_api_mode_for_url(configured) or 'chat_completions'
    if configured.rstrip('/') != url.rstrip('/') or mode != runtime.api_mode:
        return None
    # The route fields native compaction reads off a live agent, at a fresh agent's values.
    route = SimpleNamespace(provider=provider, base_url=url, model=model, api_mode=runtime.api_mode,
                            runtime_capabilities=None, capabilities={}, _native_compaction_rejected=False)
    return _policy_replay(authority, policy, route, config)


def _policy_replay(authority, policy, route, config=None) -> NativeReplayRoute | None:
    """As on a local turn, refresh compression even when the session froze the model."""
    from agent.compaction.ui.display import breakdown_replay_route
    from agent.compaction.modes.native import apply_live_compaction_settings
    from gateway.session_policy import profile_config
    if policy is not None and policy.source in ('cli', 'tui', 'gui') and not policy.ignore_user_config:
        config = policy.read_profile(authority) if policy.follows_profile else profile_config(authority)
    if config is None:
        return breakdown_replay_route(route)
    compression = config.get('compression', {})
    if not isinstance(compression, dict):
        return None
    route = copy.copy(route)
    apply_live_compaction_settings(route, compression)
    return breakdown_replay_route(route)


def _idle_lookup(config: dict, model, row=None, *, launch_url=None) -> int:
    """The turn's own resolver for the session's *config* and *model*, on the endpoint its last call ran
    on (*row*'s persisted route, while its model and provider still hold), with the network, credentials
    and cache writes off and *config* (not the ambient profile's) read for overrides. The status bar reads
    this on every open, so it never asks a provider (Bedrock's probe is a model call) and never refreshes
    a credential. 0 (the token total) where that answer is the resolver's guess. *launch_url* is the
    session's creation-request ``base_url``, which the turn still calls while ``model.base_url`` names it."""
    from agent.context_default_record import last_context_unconfirmed, last_defaulted_context_length
    from agent.model_metadata import get_model_context_length
    from agent.model_metadata_http import offline
    from gateway.session_mutation_compress import _configured_context_length
    from hermes_cli.config import get_compatible_custom_providers
    model = str(model or '')
    if not model:
        return 0
    provider, base_url = _idle_route(config, model, row)
    custom = get_compatible_custom_providers(config)
    pinned = _configured_context_length(config, model, provider, base_url, custom)
    if pinned is None:
        # The modern config sources the legacy-entry view never reads: the ``providers:`` entry's own
        # window for this route/slug, then an explicit ``model_overrides`` pin (display-side; the
        # engine's resolution is untouched).
        pinned = (_modern_entry_context_length(config, model, provider, base_url)
                  or _model_overrides_context_length(config, model, provider, base_url)) or None
    local = _managed_local(provider, config)
    with offline(config):
        # A local server that is not up has no address yet. Without one the resolver would take the model's name
        # for a hosted model's; on a loopback address it knows the server decides.
        window = get_model_context_length(model, base_url=base_url or ('http://127.0.0.1/v1' if local else ''),
                                          provider=provider, custom_providers=custom, config_context_length=pinned)
        guessed, unconfirmed = last_defaulted_context_length() is not None, last_context_unconfirmed()
    if not guessed and not unconfirmed:
        return int(window or 0)
    # Each start gives the local server a new address, and the saved one already passed for this server's.
    now = base_url if local else _configured_url(config, provider, launch_url)
    if (not now and _legacy_custom(provider)
            and not (isinstance(_m := config.get('model'), dict) and _m.get('base_url'))):
        # A legacy binding that names no endpoint of its own (the shape an app settings-save leaves
        # behind): the route the next turn actually calls is the only address there is. A config that
        # does name an endpoint — directly or under a base-URL env override — still outranks the row,
        # so a moved or env-outranked server never inherits its window.
        now = base_url
    native = '' if _named_entry_url(provider, config) else provider
    saved = _saved_window(row, model, now, provider=native)
    if saved:
        return saved
    if guessed or (unconfirmed and _custom_endpoint_route(provider, base_url, config, custom)):
        # A built-in catalog name-match on a self-hosted route is a guess the endpoint never
        # confirmed: nothing may paint it confident, only dark or an authoritative source (#169395).
        return 0
    return int(window or 0)


def _legacy_custom(provider: str) -> bool:
    """Whether *provider* is the bare legacy binding (``custom``) or a legacy name-scoped one (``custom:<slug>``)."""
    name = provider.strip().lower()
    return name == 'custom' or name.startswith('custom:')


def _config_provider_entries(config: dict) -> list[tuple[str, dict]]:
    """``(slug, raw entry)`` for every enabled ``providers:`` map entry and legacy ``custom_providers:``
    row, before normalisation — which keeps only ``context_length`` and drops the modern ``context_window``.
    No credential read."""
    from hermes_cli.config_providers import is_provider_enabled
    entries: list[tuple[str, dict]] = []
    providers = config.get('providers')
    if isinstance(providers, dict):
        entries += [(str(key), entry) for key, entry in providers.items() if isinstance(entry, dict)]
    legacy = config.get('custom_providers')
    if isinstance(legacy, list):
        entries += [(str(entry.get('name') or ''), entry) for entry in legacy if isinstance(entry, dict)]
    return [(slug, entry) for slug, entry in entries if is_provider_enabled(entry)]


def _entry_context_window(entry: dict, model: str) -> int:
    """A raw provider entry's window for *model*: its ``models.<id>`` window (the webapp model settings
    writes ``context_window`` there), else the entry-level window; 0 when it declares neither."""
    models = entry.get('models')
    models = models if isinstance(models, dict) else {}
    model_cfg = models.get(model)
    if not isinstance(model_cfg, dict):
        model_cfg = next((v for k, v in models.items()
                          if isinstance(k, str) and isinstance(v, dict) and k.lower() == model.lower()), None)
    for source in (model_cfg, entry):
        for key in ('context_window', 'context_length'):
            value = source.get(key) if isinstance(source, dict) else None
            if type(value) is int and value > 0:
                return value
    return 0


def _modern_entry_context_length(config: dict, model: str, provider: str, base_url: str) -> int:
    """The ``providers:``-map window for this route: the entry the provider slug names (a legacy
    ``custom:<slug>`` binding included), else the entry whose ``base_url`` is the route. The
    legacy-shape normalizer drops ``context_window``, so neither the pinned lookup nor the offline
    resolver ever saw a modern pin; reading it here serves the badge only."""
    if not model:
        return 0
    from hermes_cli.route_identity import normalize_route_base_url
    slug = provider.strip().lower().removeprefix('custom:')
    want = normalize_route_base_url(base_url) if base_url else ''
    by_slug = by_route = 0
    for key, entry in _config_provider_entries(config):
        if not by_slug and slug and key.strip().lower() == slug:
            by_slug = _entry_context_window(entry, model)
        if not by_route and want and normalize_route_base_url(entry.get('base_url')) == want:
            by_route = _entry_context_window(entry, model)
    return by_slug or by_route


def _model_overrides_context_length(config: dict, model: str, provider: str, base_url: str) -> int:
    """An EXPLICIT ``model_overrides`` window for this route (the supported self-unblock pin, #84482).
    A legacy binding names no entry of its own, so an override keyed by the route's own ``providers:``
    slug counts as much as one keyed by the provider spelling itself."""
    from agent.models_dev import _explicit_model_override, _override_int
    from hermes_cli.route_identity import normalize_route_base_url
    names = [provider]
    want = normalize_route_base_url(base_url) if base_url else ''
    if want:
        route_slug = next((key.strip().lower() for key, entry in _config_provider_entries(config)
                           if normalize_route_base_url(entry.get('base_url')) == want
                           and key.strip().lower() not in ('', 'custom')), '')
        if route_slug:
            names.append(route_slug)
    for name in names:
        override = _explicit_model_override(name, model, config=config)
        window = _override_int(override, 'context_window') if override is not None else None
        if window:
            return window
    return 0


def _custom_endpoint_route(provider: str, base_url: str, config: dict, custom: list) -> bool:
    """Whether the next turn calls a self-hosted endpoint: a legacy binding, a configured named entry,
    or an address one of the configured entries declares. There the endpoint's own ``/models`` decides
    the window, so a built-in catalog name-match is a guess that may never paint confident."""
    if _legacy_custom(provider) or _named_entry_url(provider, config):
        return True
    from hermes_cli.route_identity import normalize_route_base_url
    want = normalize_route_base_url(base_url)
    if not want:
        return False
    return any(normalize_route_base_url(entry.get('base_url')) == want
               for entry in custom if isinstance(entry, dict))


def _saved_window(row, model: str, configured_url: str, *, provider: str = '') -> int:
    """The window the session's agent last resolved for this model on this endpoint (saved beside its last
    provider reading), else 0: what a turn got where offline the resolver could only guess (a custom
    endpoint's own ``/models`` decides its window). The saved endpoint must match *configured_url* (the
    route config names now, not the saved one :func:`_idle_route` reuses), so a ``base_url`` edit never
    inherits the previous server's window; an unknown current endpoint keeps no saved window. *provider* is
    '' for a configured entry, whatever built-in name it carries: its turns run as ``custom``."""
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    ran = (row.model_config if row is not None else {}).get(CONTEXT_ROUTE_MODEL_CONFIG_KEY) or {}
    window = ran.get('context_length')
    saved_url = str(ran.get('base_url') or '').rstrip('/')
    # Native Codex's extended cap is specific to its provider.
    if provider.strip().lower() == 'openai-codex' and str(ran.get('provider') or '').strip().lower() != 'openai-codex':
        return 0
    same = ran.get('model') == model and bool(configured_url) and saved_url == configured_url.rstrip('/')
    return window if same and type(window) is int and window > 0 else 0


def _configured_url(config: dict, provider: str, launch_url=None) -> str:
    """The endpoint *config* names for the next turn, or '' where an environment base-URL override (which
    the runtime resolver ranks above config) makes it uncertain. As the turn's resolver (``route_runtime``)
    ranks them: the creation request's *launch_url* while ``model.base_url`` still names it, then a named
    custom provider's entry URL, then ``model.base_url``."""
    from agent.secret_scope import get_secret_str
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.route_identity import normalize_route_base_url
    model_cfg = config.get('model')
    configured = model_cfg.get('base_url') if isinstance(model_cfg, dict) else ''
    if launch_url and normalize_route_base_url(launch_url) == normalize_route_base_url(configured):
        return str(launch_url).rstrip('/')
    if named := _named_entry_url(provider, config):
        return named
    if provider.strip().lower() == 'openai-codex':
        from hermes_cli.runtime_provider import _pool_entry_mode_and_url
        return _pool_entry_mode_and_url('openai-codex', None, model_cfg if isinstance(model_cfg, dict) else {}, '', '')[1]
    env_vars = ['CUSTOM_BASE_URL', 'OPENROUTER_BASE_URL', 'OPENAI_BASE_URL',
                getattr(PROVIDER_REGISTRY.get(provider.strip().lower()), 'base_url_env_var', '')]
    if any(name and get_secret_str(name, '').strip() for name in env_vars):
        return ''
    return str(configured or '') or _provider_url(provider, config)


def _idle_route(config: dict, model: str, row) -> tuple[str, str]:
    """``(provider, base_url)`` the next turn calls: the endpoint the session's last API call ran on (the
    runtime resolver chose it, mirrors and env included) while the session's model and provider are still
    the ones it ran; else the route *config* names (a switch not sent on yet) — or, where config names none,
    the route the session row itself holds. A session whose profile (or pick) moved on shows the route it
    runs now: config never loses to a route the row recorded earlier."""
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
    block = config.get('model')
    model_cfg = block if isinstance(block, dict) else {}
    provider = _turn_provider(str(model_cfg.get('provider') or ''), config)
    model_config = row.model_config if row is not None else {}
    ran = model_config.get(CONTEXT_ROUTE_MODEL_CONFIG_KEY) or {}
    ran_url = str(ran.get('base_url') or '')
    # The endpoint the call actually used wins over any reading of config: the runtime resolver ranks env
    # (CUSTOM_BASE_URL, OPENROUTER_BASE_URL) above config, so config cannot say which one it picked. An
    # endpoint edit with the model unchanged therefore shows on the next turn, never a persistently wrong one.
    if ran_url and ran.get('model') == model and str(ran.get('provider') or '').lower() in ('', provider.lower()):
        return provider or str(ran.get('provider') or ''), ran_url
    if _managed_local(provider, config):
        # Its runtime is a bare ``custom``; the name the turn asked for, or (a chat saved without it) the
        # route saved beside the call, names the local server.
        held = gateway_runtime(model_config)
        name, url = str(ran.get('requested_provider') or held.provider or ''), ran_url
        if (url and held.base_url == url and ran.get('model') == model and _managed_local(name, config)
                and str(model_cfg.get('base_url') or url).rstrip('/') == url.rstrip('/')):
            return provider, url
    if not provider and not model_cfg.get('base_url'):
        # Config names no provider and no endpoint. A session picked on a named entry (its turns record a bare
        # ``custom``, #171933) runs the route the row holds, at the address config declares for that entry
        # now: a moved entry answers at its new address, never the one a turn recorded before the move.
        picked, picked_url = _row_pick(model_config)
        if picked:
            return (_turn_provider(picked, config),
                    _named_entry_url(picked, config) or picked_url or _provider_url(picked, config))
    return provider, str(model_cfg.get('base_url') or '') or _provider_url(provider, config)


def _row_pick(model_config: dict) -> tuple[str, str]:
    """``(provider, base_url)`` the session row holds as its own selection, '','' when it follows the profile:
    the top-level keys every pick writer stamps (a committed pick leaves a stale nested route behind), else
    the ``gateway_runtime`` route a resume reads."""
    picked = str(model_config.get('provider') or '')
    if picked:
        return picked, str(model_config.get('base_url') or '')
    held = gateway_runtime(model_config)
    return str(held.provider or ''), str(held.base_url or '')


def _turn_provider(provider: str, config: dict) -> str:
    """The provider a turn records for a configured alias (``chatgpt`` runs as ``openai-codex``). A configured
    entry keeps its name, and so does a local server, which would only read as a bare ``custom``."""
    from hermes_cli.auth import _plugin_aliases
    name = _plugin_aliases().get(provider.strip().lower(), 'custom')
    return provider if name == 'custom' or _named_entry_url(provider, config) else name


def _managed_local(provider: str, config: dict) -> bool:
    """Whether *provider* is the local server Hermes runs or detects (its address is runtime state)."""
    from hermes_cli.providers import LLAMACPP_ALIASES
    return provider.strip().lower() in LLAMACPP_ALIASES and not _named_entry_url(provider, config)


def _provider_url(provider: str, config: dict) -> str:
    """The endpoint *provider* routes to, from config and the provider tables (no credential read): a
    session switched to a named endpoint persists only the provider name. OpenRouter is the one built-in
    the registry leaves out."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_constants import OPENROUTER_BASE_URL
    if not provider:
        return ''
    if named := _named_entry_url(provider, config):
        return named
    name = provider.strip().lower()
    if name == 'openrouter':
        return OPENROUTER_BASE_URL
    return str(getattr(PROVIDER_REGISTRY.get(name), 'inference_base_url', '') or '').rstrip('/')


def _named_entry_url(provider: str, config: dict) -> str:
    """The URL of the ``providers:`` / ``custom_providers:`` entry *provider* names, else ''. No credential read."""
    from hermes_cli.runtime_provider_custom import _entry_url, _get_named_custom_provider
    entry = _get_named_custom_provider(provider, config=config, resolve_credentials=False) if provider else None
    return str(_entry_url(entry) or '').rstrip('/') if entry else ''


def _saved_route(row) -> tuple:
    """``(provider, base_url, model)`` as the row persists them (``session.mutate`` writes the model and
    ``model_config.provider``; ``update_session_model`` also the base_url)."""
    if row is None:
        return None, None, None
    config = row.model_config
    return config.get('provider'), config.get('base_url'), row.model


def _agent_context_marks(agent) -> tuple:
    """What the breakdown reads off the agent besides the transcript: model, toolset size, its
    ``ContextSnapshot`` (window, measured prompt tokens, compressions, awaiting-real-usage) and the
    usage anchors."""
    from agent.compaction.ui.display import context_snapshot
    return (getattr(agent, 'model', None), getattr(agent, 'provider', None), len(getattr(agent, 'tools', None) or ()),
            context_snapshot(agent),
            repr(getattr(agent, '_turn_base_usage_anchor', None)), repr(getattr(agent, '_usage_anchor', None)))
