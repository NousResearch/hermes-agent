"""Per-admission turn inputs the classic CLI sends with ``prompt.submit`` (CALLMAP W2).

Main's HermesCLI calls ``AIAgent.run_conversation`` with an API-only message (voice prefix,
model-switch / skills-reload notes) while persisting the clean text, names the turn's author for
memory attribution, and runs ``/model --once`` and ``/moa`` as a one-turn runtime swap. Over the
session authority those are facts about ONE admitted turn, committed with the admission row as
``cli_turn_v1`` so a retry or a queued drain runs exactly what was admitted, and bound for that
admission's execution only, never for a later turn.
"""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TypeGuard

from persistence.core.errors import AuthorityRefusal
from session_rules.automation import automation_descriptor

_SUBMIT_FIELDS = ('turn_author', 'api_text', 'model_override', 'clarify_batch', 'spend_ceiling')
_API_TEXT_LIMIT = 1_000_000
_cli_turn: ContextVar[tuple | None] = ContextVar('cli_turn', default=None)


def submit_cli_turn_fields(params):
    """The raw per-turn CLI fields of a ``prompt.submit`` request, forwarded to admission."""
    return {key: params[key] for key in _SUBMIT_FIELDS if key in params}


def _dollars(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def admit_cli_turn(params):
    """Wire fields -> committed ``cli_turn_v1`` (``{}`` when absent); malformed values are refused."""
    committed = {}
    if params.get('turn_author') is not None:
        from agent.turn_author import parse_turn_author
        author = parse_turn_author(params['turn_author'])
        if author is None:
            raise AuthorityRefusal('invalid_params')
        committed['turn_author'] = author
    api_text = params.get('api_text')
    if api_text is not None:
        if not isinstance(api_text, str) or len(api_text) > _API_TEXT_LIMIT:
            raise AuthorityRefusal('invalid_params')
        if api_text:
            committed['api_text'] = api_text
    override = params.get('model_override')
    if override is not None:
        from hermes_constants import parse_reasoning_effort
        if (not isinstance(override, dict) or set(override) - {'model', 'provider', 'reasoning'}
                or not isinstance(override.get('model'), str) or not override['model'].strip()
                or not isinstance(override.get('provider', ''), str)
                or ('reasoning' in override and (not isinstance(override['reasoning'], str)
                                                 or parse_reasoning_effort(override['reasoning']) is None))):
            raise AuthorityRefusal('invalid_params')
        # ``reasoning``: ``/model B --once --reasoning X`` runs X for this admission only; the session's
        # reasoning policy (and its ``session_pins``) is never written.
        committed['model_override'] = {'model': override['model'].strip(),
                                       **({'provider': override['provider']} if override.get('provider') else {}),
                                       **({'reasoning': override['reasoning']} if 'reasoning' in override else {})}
    batch = params.get('clarify_batch')
    if batch is not None and type(batch) is not bool:
        raise AuthorityRefusal('invalid_params')
    if batch:
        # The submitting viewer answers the clarify tool's whole batch in one ``clarify`` server
        # request (main's batch panel: classic CLI, Ink TUI). Viewers that never set it (an ACP
        # editor, a raw WebSocket client) answer per-question cards.
        committed['clarify_batch'] = True
    ceiling = params.get('spend_ceiling')
    if ceiling is not None:
        usd = ceiling.get('usd') if isinstance(ceiling, dict) else None
        spent = ceiling.get('spent_usd', 0.0) if isinstance(ceiling, dict) else None
        if (not isinstance(ceiling, dict) or set(ceiling) - {'usd', 'require_pricing', 'spent_usd', 'unmetered', 'spend_unresolved'}
                or not _dollars(usd) or not 0 < usd < float('inf') or not _dollars(spent) or not 0 <= spent < float('inf')
                or type(ceiling.get('require_pricing', False)) is not bool
                or type(ceiling.get('unmetered', False)) is not bool
                or type(ceiling.get('spend_unresolved', False)) is not bool):
            raise AuthorityRefusal('invalid_params')
        # `hermes chat -q --max-budget-usd`: this admission's ceiling, never the session's (a resume
        # carries its own flags, or none). ``spent_usd`` / ``unmetered``: what the same invocation's
        # earlier turns spent, so its follow-ups share one balance instead of each getting a fresh one.
        # ``spend_unresolved``: one of them abandoned a subagent still in flight (its spend has no known
        # amount yet), so no follow-up may make a model call, whatever ``require_pricing`` says.
        committed['spend_ceiling'] = {'usd': float(usd), 'require_pricing': ceiling.get('require_pricing', False),
                                      'spent_usd': float(spent), 'unmetered': ceiling.get('unmetered', False),
                                      **_unresolved(ceiling.get('spend_unresolved'))}
    return {'cli_turn_v1': committed} if committed else {}


@contextmanager
def cli_turn_scope(admission_id, committed):
    # Bound even with no committed fields: a ``/moa`` in the admitted text binds its one-turn preset
    # to this execution (``rebind_model_override``).
    token = _cli_turn.set((admission_id, committed or {}))
    try:
        yield
    finally:
        _cli_turn.reset(token)


def _executing(message_id):
    """The bound ``(admission_id, fields)`` when ``message_id`` is the executing admission's event id."""
    bound = _cli_turn.get()
    if bound is None or message_id is None or str(message_id) != bound[0]:
        return None
    return bound


def cli_turn(message_id):
    """The CLI turn fields of the executing admission whose event id is ``message_id``: its committed
    fields plus any this execution rebound (expanded ``api_text``, a ``/moa`` ``model_override``);
    ``{}`` for any other turn, so a follow-up drained on the same task never inherits them."""
    bound = _executing(message_id)
    return {} if bound is None else bound[1]


def rebind_api_text(message_id, text):
    """This admission's ``api_text`` with its ``@`` references expanded, for the rest of this execution
    (``session_context_refs.turn_references``). The committed row keeps what the CLI sent, so a retry
    expands it afresh rather than twice."""
    bound = _executing(message_id)
    if bound is not None:
        _cli_turn.set((bound[0], {**bound[1], 'api_text': text}))


def rebind_model_override(message_id, override):
    """``/moa`` typed in a local session's admitted text: ``override`` runs this execution in place of
    any committed ``model_override``, as the classic CLI's own ``/moa`` does. The committed row keeps
    the raw command, so a ``/moa`` queued behind a running turn binds its preset when it drains. False
    when ``message_id`` is not the executing admission: nothing would run the override."""
    bound = _executing(message_id)
    if bound is None:
        return False
    _cli_turn.set((bound[0], {**bound[1], 'model_override': override}))
    return True


def one_turn_runtime(override, model, runtime_kwargs, config):
    """``(model, runtime_kwargs)`` of a committed ``model_override`` for this one turn, resolved by the
    same ``switch_model`` pipeline ``/model`` uses against the session's current route. Nothing is
    written: the session's route, policy and cached agent are untouched, so the next turn runs its own
    route again (main's ``/model --once`` restore). Raises ``RuntimeError`` with the switch's own
    sentence when the target cannot be resolved; the caller fails the turn with it."""
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.model_switch import switch_model
    result = switch_model(
        raw_input=override['model'], current_provider=runtime_kwargs.get('provider') or '',
        current_model=model or '', current_base_url=runtime_kwargs.get('base_url') or '',
        current_api_key=runtime_kwargs.get('api_key') or '', is_global=False,
        explicit_provider=override.get('provider', ''), user_providers=(config or {}).get('providers'),
        custom_providers=get_compatible_custom_providers(config or {}))
    if not result.success:
        raise RuntimeError(result.error_message or f"model {override['model']!r} could not be resolved")
    runtime = dict(runtime_kwargs)
    current_provider = runtime_kwargs.get('provider') or ''
    same_provider = (result.target_provider or '').strip().lower() == current_provider.strip().lower()
    # Only a ``model_aliases`` entry with its own ``base_url`` routes away from the session, as switch_model
    # applied it to this result (``_apply_direct_alias_endpoint``); a built-in shortcut, an endpointless entry
    # or a process provider's declared id names a model like a plain pick.
    if same_provider and not result.alias_endpoint_applied:
        # A plain model pick on the session's provider: the explicit provider re-resolved that provider's
        # default endpoint and key, and the session already has both (a mirror, a proxy, a pool), so keep
        # them. The wire follows the target only where the provider picks it per model (a profile's
        # ``api_mode_for_model``, Nous Portal, OpenCode; ``_rederive_per_model_route``); otherwise ``result.api_mode`` describes the
        # default host, not this session's endpoint, and the session's wire stays.
        from hermes_cli.model_switch import model_derived_api_mode
        from hermes_cli.models import normalize_opencode_base_url, opencode_provider_family
        if model_derived_api_mode(result.target_provider, result.new_model) is not None and result.api_mode:
            runtime['api_mode'] = result.api_mode
        api_mode = runtime.get('api_mode') or None
        runtime['api_mode'] = api_mode
        if runtime.get('base_url') and opencode_provider_family(result.target_provider):
            runtime['base_url'] = normalize_opencode_base_url(result.target_provider, api_mode, runtime['base_url'])
    else:
        # A different provider, or an alias that names its own endpoint and key (``model_aliases``), does
        # not keep this session's pool, endpoint, or key: the route ``switch_model`` resolved runs whole.
        runtime.update(credential_pool=None, command=None, args=[],
                       api_key=result.api_key, base_url=result.base_url, api_mode=result.api_mode or None,
                       request_overrides=dict(result.request_overrides or {}),
                       capabilities=dict(result.runtime_capabilities or {}))
    runtime.update(provider=result.target_provider, requested_provider=result.target_provider)
    return result.new_model, runtime


# run_conversation keys main's HermesCLI reads that the gateway's own projection does not carry
# (CALLMAP §3.3 step 4): the transform-preview original, the billing descriptor and the turn's
# last reasoning / preview flags.
_RESULT_PASSTHROUGH = ('pre_transform_response', 'billing_block', 'last_reasoning', 'response_previewed',
                       'response_transformed', 'turn_exit_reason', 'spend_ceiling')


def classic_cli_turn(turn):
    """A local-viewer turn on a classic-CLI surface session (``cli`` / ``oneshot`` / ``tool``): the
    viewer is main's HermesCLI, which reads the run_conversation-shaped result itself."""
    from gateway.run_turn_progress import local_viewer_turn
    if not local_viewer_turn(turn):
        return False
    from gateway.session_policy import policy_for_source
    try:
        policy = policy_for_source(turn._runner, turn._ctx.source)
    except AuthorityRefusal:  # a route whose frozen policy is not restored: not a CLI viewer turn
        return False
    return policy is not None and policy.platform == 'cli'


def clarify_batch_turn(turn):
    """The clarify tool's batch goes to main's batch panel as one request: a local-viewer turn whose
    submitter declared it answers the whole set (``clarify_batch`` committed with its admission).
    Main's classic CLI, Ink TUI and Desktop all showed every question at once (TUI-18); a viewer that
    never asks (an ACP editor, a raw WebSocket client) keeps one ``clarify.request`` card per question."""
    from gateway.run_turn_progress import local_viewer_turn
    return local_viewer_turn(turn) and bool(
        cli_turn(getattr(turn._ctx, 'inbound_message_id', None)).get('clarify_batch'))


def take_cli_result_fields(result, *, aux_before=None, session_db=None, session_id=None, persistence=None):
    """The receipt-only fields of a classic CLI turn, taken from the agent's raw result.

    ``pending_steer`` is REMOVED from ``result``: main's CLI queues a leftover /steer as its own
    next turn (``delivering leftover steer``), so the gateway must not also run it as a follow-up
    inside this admission. ``final_response`` is the agent's raw text: main renders its own
    ``chat_error_copy`` for an empty failed turn instead of the gateway's chat copy."""
    if not isinstance(result, dict):
        return {}
    fields = {key: result.get(key) for key in _RESULT_PASSTHROUGH if key in result}
    fields['final_response'] = result.get('final_response') or ''
    steer = result.pop('pending_steer', None)
    fields['pending_steer'] = steer or None
    if aux_before is not None:
        from hermes_cli.oneshot import _attach_auxiliary_usage
        holder = {'session_id': result.get('session_id') or session_id}
        _attach_auxiliary_usage(holder, session_db, aux_before, fallback_session_id=session_id, persistence=persistence)
        fields['auxiliary_usage'] = holder.get('auxiliary_usage') or {}
    return fields


def one_turn_route(turn, policy, model, runtime_kwargs):
    """The executing admission's ``model_override`` applied to the resolved route (unchanged without one)."""
    override = cli_turn(turn._ctx.inbound_message_id).get('model_override')
    if not override:
        return model, runtime_kwargs
    from gateway.session_authorities import active_authority
    config = policy.config(active_authority(turn._runner)) if policy else turn._ctx.user_config
    return one_turn_runtime(override, model, runtime_kwargs, config)


def turn_selects_route(turn) -> bool:
    """True when the turn names its own route (``/model --once``, an API request's model, provider or route): it is
    that selection, never a resolution-time fallback, even when it lands on the backup's exact route."""
    from gateway.session_api_turn import api_execution
    api = (api_execution.get() or {}).get('settings') or {}
    return bool(cli_turn(turn._ctx.inbound_message_id).get('model_override') or api.get('requested_model')
                or api.get('requested_provider') or api.get('route'))


def bind_turn_spend_ceiling(turn, agent):
    """Bind the executing admission's spend ceiling to the (possibly cached) agent, or clear it: a
    ceiling never outlives the admission that carried it. Returns the turn's refusal result when the
    agent's runtime cannot enforce it, else None."""
    from agent.spend_ceiling import bind, unenforceable_refusal
    ceiling = cli_turn(turn._ctx.inbound_message_id).get('spend_ceiling') or {}
    bind(agent, ceiling.get('usd'), bool(ceiling.get('require_pricing')), ceiling.get('spent_usd', 0.0),
         bool(ceiling.get('unmetered')), unattributed=bool(ceiling.get('unattributed')),
         unresolved=bool(ceiling.get('spend_unresolved')))
    return unenforceable_refusal(agent)


def proxy_spend_refusal(message_id):
    """The turn's refusal when the executing admission carries a spend ceiling but the gateway forwards
    turns to a remote Hermes (``GATEWAY_PROXY_URL``), else None. The remote runs its own agent and never
    receives the ceiling, so the turn is refused before anything is sent (exit 5, the receipt shape of
    ``unenforceable_refusal``), never run without the requested ceiling."""
    ceiling = cli_turn(message_id).get('spend_ceiling')
    if not ceiling:
        return None
    from agent.spend_ceiling import UNENFORCEABLE_EXIT_REASON
    report = {'ceiling_usd': ceiling['usd'], 'estimated_usd': 0.0, 'model_calls': 0, 'stop': 'unenforceable',
              'api_mode': 'gateway_proxy', 'model': None}
    message = (f"Spend ceiling ${ceiling['usd']:.2f} cannot be enforced while this gateway forwards turns to a "
               "remote Hermes (GATEWAY_PROXY_URL); nothing was sent. Run without --max-budget-usd, or run "
               "this turn on a gateway that is not in proxy mode.")
    return {'final_response': message, 'messages': [], 'api_calls': 0, 'completed': False, 'failed': False,
            'turn_exit_reason': UNENFORCEABLE_EXIT_REASON, 'spend_ceiling': report}


def note_budgeted_admission(authority, ref, live, subscription, admission_id, ceiling):
    """A ``--max-budget-usd`` submission admitted: its admission row is the session's durable mark of a
    budgeted run (``had_budgeted_run``) whatever happens to the connection. Still attached through
    *subscription* (gateway-assigned per attach, so a reconnect never inherits it): its limit, and the
    higher of the client's reported total and the balance this gateway already settled for it."""
    live.budgeted_run = True
    if subscription is None or subscription not in live.subscribers:
        return
    held = live.spend_limits.setdefault(subscription, {'spent_usd': 0.0, 'unmetered': False})
    held.update(usd=ceiling['usd'], require_pricing=bool(ceiling.get('require_pricing')),
                spent_usd=max(held['spent_usd'], float(ceiling.get('spent_usd') or 0.0)),
                unmetered=held['unmetered'] or bool(ceiling.get('unmetered')),
                **_unresolved(held.get('spend_unresolved'), ceiling.get('spend_unresolved')))
    live.spend_owners[admission_id] = subscription


async def had_budgeted_run(authority, ref, live):
    """*ref*'s session ever admitted a ``--max-budget-usd`` run: read from its own admission rows in the
    profile's store (kept until the session itself is deleted, written by this gateway only), once per
    live session; a later budgeted admission sets it (``note_budgeted_admission``). The cold read runs
    in a worker (a held store must not freeze every session); a budgeted admission marked on the loop
    meanwhile is newer than that read, so it wins over a False from it."""
    from gateway.session_persistence import authority_persistence
    if live is not None and live.budgeted_run is not None:
        return live.budgeted_run
    found = await asyncio.to_thread(authority_persistence(authority).admissions.has_budgeted_run,
                                    session_id=ref.session_id)
    seen = [s for s in (live, authority.sessions.get(ref.session_id)) if s is not None]
    found = bool(found) or any(s.budgeted_run is True for s in seen)
    for held in seen:
        held.budgeted_run = found
    return found


def _profile_home(authority):
    """The profile directory of *authority*'s store (one gateway serves every profile), None to use the
    active home."""
    from gateway.session_persistence import authority_persistence
    try:
        return authority_persistence(authority).scope.profile_dir
    except AttributeError:  # an authority built without a store
        return None


def drop_spend_subscription(live, subscription):
    """*subscription* detached: its balance and every admission it owns go (a reconnect never inherits
    them; what those admissions already started stays budgeted through ``agent/spend_ceiling``)."""
    live.spend_limits.pop(subscription, None)
    for admission_id in [a for a, owner in live.spend_owners.items() if owner == subscription]:
        del live.spend_owners[admission_id]


def _unresolved(*flags):
    """``spend_unresolved`` for a run balance or ceiling: present (True) only once any carrier set it, so a
    run without an abandoned in-flight subagent keeps its exact shape."""
    return {'spend_unresolved': True} if any(flag is True for flag in flags) else {}


def invocation_balance(live, subscription):
    """The gateway-held balance of *subscription*'s budgeted run (its own turns plus the completions
    of work it started), None for any other caller: one subscription never reads another's."""
    held = live.spend_limits.get(subscription) if live is not None and subscription else None
    if held is None:
        return None
    return {'spent_usd': round(float(held['spent_usd']), 6), 'unmetered': bool(held['unmetered']),
            **_unresolved(held.get('spend_unresolved'))}


# Automation identity types (``session_automation._IDENTITY_ORIGINS``) whose producer id is background
# work a turn started: a process (exit, watch match, liveness tick) or an async delegation.
_BACKGROUND_KINDS = {'completion': 'process', 'watch_match': 'process', 'watch_disabled': 'process',
                     'heartbeat': 'process', 'async_delegation': 'delegation'}
_UNKNOWN = object()


def _background_producers(automation, home=None):
    """The recorded producer of every piece of background work this automation row carries (a fold
    carries several), ``_UNKNOWN`` for one recorded nowhere. Empty for any other automation."""
    import json
    from agent.spend_ceiling import producers_of
    keys = []
    for raw in {automation.get('identity'), *(automation.get('identities') or ())}:
        try:
            parts = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            continue
        if not isinstance(parts, list) or len(parts) != 3 or not isinstance(parts[0], str):
            continue
        kind = _BACKGROUND_KINDS.get(parts[0])
        if kind is None or (parts[0] == 'heartbeat' and 'tick' not in automation):
            continue  # a session heartbeat is not a process's
        keys.append((kind, str(parts[1])))
    return [producer or _UNKNOWN for producer in producers_of(keys, home)]


def _refused(usd):
    return {'usd': usd, 'require_pricing': True, 'spent_usd': 0.0, 'unmetered': True, 'unattributed': True}


def _could_settle_into(earlier, row):
    """*earlier* (an admission record that executed) is work whose spend may have settled into *row*'s
    run: a budgeted turn of the same principal, or gateway-admitted background work (the ledger does
    not name its producer)."""
    payload = earlier.payload if isinstance(earlier.payload, dict) else {}
    if automation_descriptor(payload):
        return True
    turn = payload.get('cli_turn_v1')
    budgeted = bool(turn.get('spend_ceiling')) if isinstance(turn, dict) else bool(turn)
    return budgeted and earlier.principal_id == row.get('principal_id')


async def _ran_ahead_of(authority, ref, row):
    """False only when the ledger proves no work that could have settled into *row*'s run executed ahead
    of it, so its client's submitted total is still the run's balance. Read off the owner loop; a read
    that fails raises (the turn fails, never runs on a stale total)."""
    from gateway.session_persistence import authority_persistence
    seq = row.get('seq')
    if not isinstance(seq, int):
        return True
    rows = await asyncio.to_thread(authority_persistence(authority).admissions.list,
                                   session_id=ref.session_id, pending_only=False)
    return any(r.seq < seq and r.generation is not None and _could_settle_into(r, row) for r in rows)


async def attached_spend_row(authority, ref, row):
    """``(cli_turn_v1 fields to bind, producer, subscription to settle into)`` for executing *row*.

    A submitted turn is its own producer: ``(subscription, limit)`` for a ``--max-budget-usd`` run,
    ``(None, None)`` otherwise; background work it starts records that (``agent/spend_ceiling``). A
    budgeted turn whose run's gateway-held balance is gone (detach, restart) runs on its client's
    submitted total only when the ledger proves nothing that could settle into it ran ahead; else it
    is refused (the balance it would need lived only in the old gateway's memory). A
    gateway-admitted completion, watch match or process tick (a fold too) runs as its producers did:
    all known unbudgeted runs unbound, even beside an attached budgeted viewer; all one budgeted run
    still attached runs under that run's limit and balance and settles into it. Anything else is
    refused before its first model call, never charged to a guess or run unbounded: a budgeted run
    that has since detached (no bypass by exiting), two runs' work folded together, or a producer
    recorded nowhere while a budgeted viewer is attached or in a session that ever admitted a budgeted
    run (a restart, an evicted record, a worker that recorded nothing). Bound for this execution only."""
    committed = row['payload'].get('cli_turn_v1') or {}
    live = authority.sessions.get(ref.session_id)
    limits = live.spend_limits if live is not None else {}
    own = committed.get('spend_ceiling')
    if own is not None:
        subscription = live.spend_owners.get(row.get('admission_id')) if live is not None else None
        held = limits.get(subscription)
        if held is None:  # its run's balance is gone (detach, restart, eviction): what it starts stays budgeted
            if not await _ran_ahead_of(authority, ref, row):
                return committed, (subscription or row.get('admission_id'), own['usd']), None
            return {**committed, 'spend_ceiling': _refused(own['usd'])}, None, None
        ceiling = {**own, 'spent_usd': max(float(own.get('spent_usd') or 0.0), held['spent_usd']),
                   'unmetered': bool(own.get('unmetered')) or held['unmetered'],
                   **_unresolved(own.get('spend_unresolved'), held.get('spend_unresolved'))}
        return {**committed, 'spend_ceiling': ceiling}, (subscription, held['usd']), subscription
    automation = automation_descriptor(row['payload'])
    if not automation:
        return committed, (None, None), None
    home = _profile_home(authority)
    producers = await asyncio.to_thread(_background_producers, automation, home)
    live = authority.sessions.get(ref.session_id)  # attachment can change during the durable read
    limits = live.spend_limits if live is not None else {}
    if not producers:
        return committed, None, None  # plugin injections, notices, a session heartbeat
    budgeted = {p for p in producers if p is not _UNKNOWN and p[0] is not None}
    if not budgeted and _UNKNOWN not in producers:
        return committed, (None, None), None
    if not budgeted:  # unknown producer: refused only where a budgeted run could be its owner
        ever = False
        if not limits:
            ever = await had_budgeted_run(authority, ref, live)
            live = authority.sessions.get(ref.session_id)  # a budgeted run may have attached meanwhile
            limits = live.spend_limits if live is not None else {}
        if limits:
            return {**committed, 'spend_ceiling': _refused(min(h['usd'] for h in limits.values()))}, None, None
        if ever:
            return {**committed, 'spend_ceiling': _refused(0.0)}, None, None
        return committed, None, None
    subscription, _usd = next(iter(budgeted))
    held = limits.get(subscription)
    if len(budgeted) > 1 or _UNKNOWN in producers or held is None:
        return {**committed, 'spend_ceiling': _refused(min(u for _s, u in budgeted))}, None, None
    ceiling = {'usd': held['usd'], 'require_pricing': held['require_pricing'], 'spent_usd': held['spent_usd'],
               'unmetered': held['unmetered'], **_unresolved(held.get('spend_unresolved'))}
    return {**committed, 'spend_ceiling': ceiling}, (subscription, held['usd']), subscription


def settle_attached_spend(authority, ref, subscription, captured):
    """Carry an executed turn's invocation total into its run's gateway-held balance (still attached
    only). *captured*: its ``pending_results`` entry, None when it raised: spend unknown."""
    live = authority.sessions.get(ref.session_id)
    held = live.spend_limits.get(subscription) if live is not None and subscription else None
    if held is None:
        return
    result = (captured or {}).get('result') or {}
    report = result.get('spend_ceiling')
    spent = report.get('estimated_usd') if isinstance(report, dict) else None
    if isinstance(report, dict) and report.get('spend_unresolved') is True:
        held['spend_unresolved'] = True  # a subagent it abandoned in flight: every follow-up is refused
    if captured is None or not (_dollars(spent) or not result.get('api_calls')):
        held['unmetered'] = True
    elif isinstance(report, dict) and _dollars(spent):
        held['spent_usd'] = max(held['spent_usd'], float(spent))
        if report.get('cost_status') == 'unknown' and (report.get('model_calls') or 0) > 0:
            held['unmetered'] = True


def turn_message_id(row):
    """The id the executing turn reads its CLI fields by (``cli_turn``): a gateway-admitted turn's event
    carries its producer identity (``restore_local_automation``), any other its admission id."""
    return automation_descriptor(row['payload']).get('identity', row.get('admission_id'))


def one_turn_reasoning(turn, reasoning_config):
    """The executing admission's one-turn reasoning level (``model_override.reasoning``), else
    *reasoning_config* (the session's)."""
    override = cli_turn(turn._ctx.inbound_message_id).get('model_override') or {}
    if 'reasoning' not in override:
        return reasoning_config
    from hermes_constants import parse_reasoning_effort
    return parse_reasoning_effort(override['reasoning']) or reasoning_config


def run_classic_cli_turn(turn, run):
    """``run()`` (the turn's run_conversation) for any turn; on a classic CLI turn the receipt-only
    fields are taken from its raw result and kept on ``turn`` for the committed receipt."""
    if not classic_cli_turn(turn):
        return run()
    from gateway.session_finite import finite_turn_required
    aux_before = cli_persistence = None
    if finite_turn_required() is True:
        # `chat -q --usage-file` / stream-json: this turn's auxiliary spend, as oneshot.py read it.
        from hermes_cli.oneshot import _auxiliary_usage
        cli_persistence = getattr(turn._runner, "persistence", None)
        aux_before = _auxiliary_usage(cli_persistence, turn._ctx.session_id, persistence=cli_persistence)
    result = run()
    turn._cli_result_fields = take_cli_result_fields(
        result, aux_before=aux_before, session_id=turn._ctx.session_id, persistence=cli_persistence)
    return result
