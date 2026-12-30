"""The messaging setting handlers (``/reasoning`` ``/busy`` ``/verbose`` ``/fast`` ...) on a LOCAL session.

``slash.exec`` runs the same ``_handle_<name>_command`` a messaging chat runs. A local session's
next turn reads its settings from its live session and frozen policy, not from the runner's
per-platform snapshot, so a handler that changes a setting also applies it here: one behaviour
for every surface, held by the gateway.
"""
import logging
from types import SimpleNamespace

logger = logging.getLogger(__name__)


def local_live(runner, source):
    """The ``LiveSession`` of the local session ``source`` belongs to, else None (messaging chats)."""
    return local_authority_live(runner, source)[1]


def local_policy(runner, source):
    """The frozen policy of a local session, else None."""
    if local_live(runner, source) is None:
        return None
    from gateway.session_policy import policy_for_source
    return policy_for_source(runner, source)


def policy_busy_mode(authority, policy):
    """The busy mode a session's launch policy implies, else ``None`` when it sets none.

    ``display`` is frozen into the launch policy at creation, so a chat that predates an edit to
    ``display.busy_input_mode`` would keep its creation-time value across restarts. For the chats the
    resume refresh follows (``SURFACES``), the owning profile's current ``config.yaml`` wins. A key the
    readable profile no longer sets (or sets to an unknown value) means "no value", like every other
    followed key; the frozen snapshot stands only when the profile cannot be read, and for bypass
    launches (``--safe-mode`` / ``--ignore-user-config``) and non-surface chats, which never read it."""
    from gateway.session_policy import SURFACES, _read_profile_config
    modes = ('interrupt', 'steer', 'queue')
    frozen = (policy.config().get('display') or {}).get('busy_input_mode')
    frozen = frozen if frozen in modes else None
    if getattr(policy, 'ignore_user_config', False) or authority is None \
            or getattr(policy, 'source', None) not in SURFACES:
        return frozen
    live_cfg = _read_profile_config(authority)
    if live_cfg is None:
        return frozen
    value = (live_cfg.get('display') or {}).get('busy_input_mode')
    return value if value in modes else None


def session_busy_mode(runner, live, authority=None):
    """The busy mode a local session's next input runs under (what ``config.get busy`` reports)."""
    value = getattr(live, 'busy_input_mode', None)
    if value in ('interrupt', 'steer', 'queue'):
        return value
    from gateway.session_policy import policy_for_source
    policy = policy_for_source(runner, live.source)
    # Main's TUI defaulted to ``queue`` (``ui-tui/src/app/useConfigSync.ts`` TUI_BUSY_DEFAULT): in a
    # full-screen composer the next prompt is authored while the agent streams, and an unintended
    # interrupt loses work. Only an explicit ``display.busy_input_mode`` overrides it; every other
    # surface keeps the framework default ``interrupt``.
    fallback = 'queue' if policy is not None and getattr(policy, 'source', None) == 'tui' else 'interrupt'
    if policy is None:
        return runner._effective_busy_input_mode(live.source)
    if authority is None:
        authority = local_authority_live(runner, live.source)[0]
    return policy_busy_mode(authority, policy) or fallback


def local_live_for_route(runner, session_key):
    """The local ``LiveSession`` whose route is ``session_key``, else None."""
    if not session_key:
        return None
    from gateway.config import Platform
    from gateway.session_authorities import all_authorities
    for authority in all_authorities(runner):
        for live in list(getattr(authority, 'sessions', {}).values()):
            if live.route == session_key and getattr(live.source, 'platform', None) == Platform.LOCAL:
                return live
    return None


def local_authority_live(runner, source):
    """``(authority, live)`` owning the local session ``source`` belongs to, else ``(None, None)``."""
    from gateway.config import Platform
    if source is None or getattr(source, 'platform', None) != Platform.LOCAL:
        return None, None
    from gateway.session_authorities import all_authorities
    for authority in all_authorities(runner):
        live = getattr(authority, 'sessions', {}).get(source.chat_id)
        if live is not None and live.source.platform == Platform.LOCAL:
            return authority, live
    return None, None


_FENCE_ATTEMPTS = 3


def _reasoning_mutation(ref, row, effort):
    """The owner's fenced ``reasoning`` mutation of a ``/reasoning`` command, on *row*'s current fences."""
    import uuid
    return {'session_id': ref.session_id, 'request_id': 'reasoning-command:' + uuid.uuid4().hex,
            'expected_revision': row.runtime_revision, 'expected_generation': row.runtime_generation,
            'operation': 'reasoning', 'payload': {'effort': effort}}


async def commit_reasoning_command(authority, actor, ref, value, persist_global):
    """``/reasoning <level>`` in either scope, or ``reset``, on a LOCAL session (``config.set`` and
    ``slash.exec``): the owner's fenced ``reasoning`` mutation, before the handler replies or writes
    config.yaml (``--global``). The level is the session's durable choice and a reset gives it back to the
    profile, whatever an older pick said, after an owner restart too. Display words and reads commit nothing,
    and so does a messaging chat (no session policy). While a turn runs, the handler applies it for the next
    turn as on main and the drain commits it at that turn's end (``apply_pending_reasoning``)."""
    import asyncio
    from gateway.config import Platform
    from gateway.session_mutations import mutate_session
    from gateway.session_persistence import authority_persistence
    from hermes_constants import parse_reasoning_effort
    from persistence.core.errors import MUTATION_GUARD_REFUSALS, AuthorityRefusal
    if value == 'reset' and not persist_global:  # ``reset --global`` is the handler's named refusal
        effort = None
    elif value != 'reset' and parse_reasoning_effort(value) is not None:
        effort = value
    else:
        return
    live = authority.sessions[ref.session_id]
    if live.source.platform != Platform.LOCAL:
        return
    # The fences are read here, not sent by a client: another viewer's mutation landing in between
    # (``revision_conflict``) is no verdict on this command, so it re-reads them. A fence that keeps
    # moving defers to the turn boundary like a busy session, as main always applied the command.
    for _attempt in range(_FENCE_ATTEMPTS):
        row = await asyncio.to_thread(authority_persistence(authority).sessions.get, ref.session_id)
        if row is None:
            raise AuthorityRefusal('not_found')
        try:
            await mutate_session(authority, actor, ref, _reasoning_mutation(ref, row, effort))
            return
        except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
            reason = getattr(exc, 'reason', 'session_busy')
            if reason == 'revision_conflict':
                continue
            if reason not in ('session_busy', 'unknown_execution'):
                raise
            break
    live.pending_reasoning = (actor.subject, effort)


async def apply_pending_reasoning(authority, ref, live):
    """Commit a reasoning command that arrived while a turn ran. The drain calls this at the turn boundary,
    under the claim gate and mutation lock, before a deferred model pick (whose level wins, as on main)."""
    import asyncio
    from gateway.session_mutations import write_mutation
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import MUTATION_GUARD_REFUSALS, AuthorityRefusal
    pending, live.pending_reasoning = live.pending_reasoning, None
    if pending is None:
        return
    try:
        row = await asyncio.to_thread(authority_persistence(authority).sessions.get, ref.session_id)
        await write_mutation(authority, ref, _reasoning_mutation(ref, row, pending[1]), None, principal_id=pending[0])
    except (AuthorityRefusal, *MUTATION_GUARD_REFUSALS) as exc:
        if getattr(exc, 'reason', 'session_busy') in ('session_busy', 'unknown_execution'):
            live.pending_reasoning = live.pending_reasoning or pending  # a worker still runs: the next boundary
        else:
            logger.warning('Reasoning command on %s not committed: %s', ref.session_id, exc.reason)
    except Exception:
        # Before the claim: escaping would kill or wedge the drain (the in-memory level still applies).
        logger.exception('Reasoning command on %s failed to commit', ref.session_id)


def leave_rejected_persistent(runner, source, session_key, model, result, session_reasoning):
    """A turn that ended because the endpoint refused Persistent (``failure_reason`` ``persistent_rejected``):
    the chat's level becomes its ordinary effort, so the resent message is not refused again. Only when
    Persistent is the chat's own level (*session_reasoning*, what the turn started from before a one-turn
    level or a request option): a refused Persistent that only this turn asked for changes nothing stored,
    and the resent message runs at the level the chat has. The chat gives
    its level back to the profile, as ``/reasoning reset`` does; a profile that itself says ``persistent``
    cannot take it back, so that chat is set to ``medium`` (what an unset effort sends where Persistent
    runs). A local session's drain commits it to the policy at the turn boundary, so a restart keeps it; a
    messaging chat holds it as its session override. The profile's config file is never written."""
    from agent.codex_persistent_turn import PERSISTENT_REJECTED
    if not isinstance(result, dict) or result.get('failure_reason') != PERSISTENT_REJECTED:
        return
    from hermes_cli.reasoning_persistent import is_persistent
    if not (isinstance(session_reasoning, dict) and session_reasoning.get('enabled') is not False
            and is_persistent(session_reasoning.get('effort'))):
        return
    try:
        from gateway.run import _load_gateway_config
        from gateway.session_persistence import authority_persistence
        from gateway.session_policy import profile_config
        from hermes_cli.reasoning_persistent import ordinary_reasoning_config
        from hermes_constants import resolve_reasoning_config
        authority, live = local_authority_live(runner, source)
        profile = profile_config(authority) if live is not None else _load_gateway_config()
        # The profile's level is the ordinary one unless the helper had to leave ``persistent`` out of it.
        reset = ordinary_reasoning_config(profile, model) == resolve_reasoning_config(profile, model or '')
        if live is None:
            runner._set_session_reasoning_override(session_key, None if reset else {'enabled': True, 'effort': 'medium'})
            runner._evict_cached_agent(session_key)
        elif live.pending_reasoning is None:  # a level typed while the turn ran is the newer choice
            owner = authority_persistence(authority).bindings.receipt(source.chat_id).principal_id
            live.pending_reasoning = (owner, None if reset else 'medium')
    except Exception:
        # The turn already ended with its notice; a level that could not be stored is refused once more.
        logger.exception('Could not turn Persistent off after its refusal on %s', session_key)


def defer_local_model_pick(authority, live, result, effort=''):
    """A typed ``/model`` on a local session: the resolved target becomes the session's canonical
    ``model`` mutation, committed by the owner at the next turn boundary (the typed command is
    itself the running admission). One writer, so the next request, ``sessions.model`` and
    ``session.info`` move together, or the commit is announced as a refusal."""
    import uuid
    from gateway.session_contract import SessionRef
    from gateway.session_deferred_pick import defer_pick
    from gateway.session_persistence import authority_persistence
    sid = live.source.chat_id
    owner = SimpleNamespace(subject=authority_persistence(authority).bindings.receipt(sid).principal_id)
    # The alias the user typed, not the bare model it names: two aliases may name one model on one
    # provider at different endpoints, and re-resolving the bare id picks the first such alias.
    payload = {'model': result.resolved_via_alias or result.new_model}
    if result.target_provider:
        payload['provider'] = result.target_provider
    if effort:
        payload['reasoning'] = effort  # `--reasoning <level>`: committed in the same selection
    defer_pick(authority, owner, SessionRef(authority.profile_id, sid),
               {'request_id': 'typed-model:' + uuid.uuid4().hex, 'payload': payload})
