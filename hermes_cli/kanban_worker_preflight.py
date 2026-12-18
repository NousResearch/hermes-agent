"""A claimed card's model, resolved once for the dispatcher's pre-spawn refusal and the owner's launch
policy, and the refusal itself. Imports no gateway runner: the dispatcher reads config only."""
import logging

from hermes_cli.auth_constants import OAUTH_BASE_URL_ENV_VARS as _RUNTIME_BASE_URL_ENV

logger = logging.getLogger(__name__)


def task_model(task, config) -> tuple[str, bool]:
    """``(model, unresolved)`` the card runs: its ``--model`` (a card's ``--provider`` never comes
    without one); else the profile's own (``model.default``, the claimed welcome trial), the named
    endpoint's model, then the provider's catalog default. ``auto`` and a self-hosted (loopback, LAN)
    server stay ``''`` for the turn to resolve, as the gateway does, before any catalog default, and a
    fallback chain answers an empty primary: nothing here probes a credential or a server."""
    from gateway.session_route_identity import profile_route_identity
    from hermes_cli.anon_auth import trial_model
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.models import get_default_model_for_provider
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    if task.model_override:
        return task.model_override, False
    block = config.get('model')
    if isinstance(block, str) and block.strip():
        return block.strip(), False
    held = dict(block) if isinstance(block, dict) else {}
    model = held.get('default') or held.get('model')
    model = (model.strip() if isinstance(model, str) else '') or trial_model()
    if model:
        return model, False
    identity = profile_route_identity(dict(config, model=held))
    entry = (_get_named_custom_provider(str(held.get('provider') or ''), config=config, resolve_credentials=False)
             if identity.startswith('custom:') else None) or {}
    if not entry and identity not in ('auto', 'custom', 'openrouter'):
        identity = _turn_provider(held, identity)
    if str(entry.get('model') or '').strip():
        return str(entry['model']).strip(), False
    if identity == 'auto':
        return '', False
    base_url = _route_base_url(identity, held, entry)
    if base_url and _self_hosted(base_url):
        return '', False
    model = '' if entry else get_default_model_for_provider(identity)
    return model, not model and not get_fallback_chain(config)


def _turn_provider(held, identity) -> str:
    """The built-in provider the turn's own resolver (``auth.resolve_provider``) runs the held name as, where the
    catalog's aliases may differ: ``qwen`` is Alibaba there but Qwen OAuth for the turn, whose catalog is empty."""
    from hermes_cli.auth import AuthError, resolve_provider
    try:
        return resolve_provider(str(held.get('provider') or ''))
    except AuthError:
        return identity


def _route_base_url(identity, held, entry) -> str:
    from agent.secret_scope import get_secret_str
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    # A named entry owns its own URL; the bare custom and OpenRouter runtime also honor scoped .env.
    base_url = str(entry.get('base_url') or held.get('base_url') or '').strip()
    if entry:
        return base_url
    if identity not in ('custom', 'openrouter'):
        return _builtin_base_url(identity, base_url, get_secret_str)
    if str(held.get('provider') or '').strip().lower() in LLAMACPP_ALIASES:
        return 'http://127.0.0.1'  # the managed llama.cpp server, whatever model.base_url says (_resolve_llamacpp_runtime)
    return (get_secret_str('CUSTOM_BASE_URL').strip() or base_url
            or get_secret_str('OPENROUTER_BASE_URL').strip())


def _builtin_base_url(identity, base_url, get_secret_str) -> str:
    """Where a built-in provider's turn may go. Its scoped ``*_BASE_URL``, ``model.base_url`` and registry default win
    in a different order on each runtime branch (pool row, alias, Anthropic, Foundry), so a self-hosted one of them
    decides; otherwise the first one set, which is public like the rest."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider_custom import _DIRECT_API_BASE_URLS
    pconfig = PROVIDER_REGISTRY.get(identity)
    env_var = (getattr(pconfig, 'base_url_env_var', '') or _RUNTIME_BASE_URL_ENV.get(identity)
               or ('OPENAI_BASE_URL' if identity in _DIRECT_API_BASE_URLS else ''))
    urls = [url for url in ((get_secret_str(env_var).strip() if env_var else ''), base_url,
                            str(getattr(pconfig, 'inference_base_url', '') or '')) if url]
    return next((url for url in urls if _self_hosted(url)), urls[0] if urls else '')


def _self_hosted(base_url) -> bool:
    """A loopback, private-network or tailnet (``*.ts.net``) server, or a private-use name: ``*.home.arpa`` plus every
    name model validation already treats as a user's own endpoint (``*.localhost``, ``*.local``, ``*.lan``,
    ``*.internal``, ``*.home``, ``*.localdomain``, single-label). Such a server may pick its own model."""
    import ipaddress

    from agent.model_metadata import is_local_endpoint  # loads the provider registry: only a model-less URL pays
    from hermes_cli.models_validate import _non_public_host
    from utils import base_url_hostname
    host = base_url_hostname(base_url)
    try:
        ipaddress.ip_address(host)
    except ValueError:  # a name: model validation's private-use rules, plus the tailnet and home.arpa suffixes
        return _non_public_host(host) or host.endswith(('.ts.net', '.home.arpa')) or is_local_endpoint(base_url)
    return is_local_endpoint(base_url)  # an IP literal by its scope: a global IPv6 has no dot but is public


class ProfileConfigUnavailable(RuntimeError):
    """The assignee's config backend could not serve it: an infrastructure spawn failure, never "no model"."""


def refuse_unresolved_model(task, workspace: str, board: str | None) -> None:
    """Raise (the caller records ``spawn_failed``) when the owner would refuse the card for a missing
    model, with the reason in the task's worker log. Reads the assignee's effective config only (no
    launch policy, credential or provider probe). A config backend outage (``ConfigBackendUnavailable``,
    a ``SystemExit`` the dispatcher would not catch) raises ``ProfileConfigUnavailable`` instead."""
    from pathlib import Path
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.kanban_worker_log import open_task_worker_log
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    profile = normalize_profile_name(task.assignee)
    try:
        home = resolve_profile_env(profile)
    except FileNotFoundError:
        return  # no profile dir: the worker client resolves it (and refuses) itself
    try:
        with dispatch._worker_profile_scope(home):  # the spawn binds it too: an outage defers even a pinned card
            if task.model_override:  # a pinned card runs its own model: no config read
                return
            _, unresolved = task_model(task, load_user_config_effective(Path(home) / 'config.yaml', fail_closed=True))
    except ConfigBackendUnavailable as exc:
        raise ProfileConfigUnavailable(f"config backend unavailable for profile {profile}: {exc}") from exc
    except Exception:  # health: allow BLE001 -- unreadable config included: the owner decides; logged
        logger.debug("kanban model preflight for %s skipped", task.id, exc_info=True)
        return
    if not unresolved:
        return
    # A refusal spends the retry budget; once it blocks the card, set-model alone does not re-run it.
    unblock = f"hermes kanban{f' --board {board}' if board else ''} unblock {task.id}"  # from any current board
    message = f"{missing_model_detail(profile, home)}; then `{unblock}` if it was blocked"
    with open_task_worker_log(task, board) as log:
        log.write(f"Kanban worker refused: {message}\n".encode())
    raise RuntimeError(message)


def unresolved_profile_skills(profile, skills):
    """Skill names among ``skills`` that do NOT resolve under the assignee
    profile's skill tree (operator-disabled counts as unresolved: ``-s``
    preload refuses to force-load those). ``None`` = cannot tell — the
    profile has no home, or the tree failed to read: every caller fails open
    and lets the launch itself decide. Reads exactly what a session launch
    reads (``build_preloaded_skills_prompt``), bound to the assignee's scope,
    so the two can never disagree."""
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    try:
        home = resolve_profile_env(normalize_profile_name(str(profile)))
    except FileNotFoundError:
        return None
    try:
        with dispatch._worker_profile_scope(home):
            from agent.skill_commands import build_preloaded_skills_prompt
            _, _loaded, missing = build_preloaded_skills_prompt(list(skills))
    except Exception:  # health: allow BLE001 -- unreadable skill tree: the launch decides; logged
        logger.debug("kanban skill preflight for profile %s skipped", profile, exc_info=True)
        return None
    return list(missing)


def guard_launch_skills(conn, claimed, lane, result, *, board, failure_limit) -> bool:
    """The claim-side preflight a doomed card must not survive: injects the review
    lane's ``sdlc-review``, then names every listed skill unresolved in the
    assignee's profile on a visible ``worker_skill_missing`` card event. When
    NONE resolve — the exact launch the owner-gateway refuses with
    ``AuthorityRefusal('unknown_skill')``, whose only board evidence used to be
    ``[kanban-worker-exit] rc=1`` after 3 dispatcher retries — records a
    named ``spawn_failed`` failure instead of spawning; the circuit breaker
    blocks the card with the reason already on it. A partial miss still
    spawns: the launch loads what resolves and warns, as the CLI does.
    Returns True = do not spawn this tick."""
    if lane == "review":
        # Force-load sdlc-review; the kanban lifecycle is already in every
        # worker's system prompt via KANBAN_GUIDANCE.
        claimed.skills = list(dict.fromkeys([*(claimed.skills or []), "sdlc-review"]))
    skills = list(claimed.skills or [])
    if not skills:
        return False
    unresolved = unresolved_profile_skills(claimed.assignee or "", skills)
    if not unresolved:  # None = cannot tell (fail open); [] = every tag resolves
        return False
    fatal = len(unresolved) >= len(skills)
    from hermes_cli import kanban_db as _kbd
    payload = {"skills": sorted(unresolved), "fatal": fatal}
    with _kbd.write_txn(conn):
        last = conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (claimed.id,)).fetchone()
        if (last is None or last["kind"] != "worker_skill_missing"
                or last["payload"] != _kbd._json_or_null(payload)):
            _kbd._append_event(conn, claimed.id, "worker_skill_missing", payload)
    if not fatal:
        return False
    from hermes_cli import kanban_db_dispatch as dispatch
    named = ", ".join(sorted(unresolved))
    if dispatch._record_task_failure(
        conn, claimed.id,
        f"card skills {named} resolve to none of profile {claimed.assignee}'s installed skills; "
        f"re-tag the card or install the skill, then `{(f'hermes kanban' + (f' --board {board}' if board else ''))} unblock {claimed.id}`",
        outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
    ):
        result.auto_blocked.append(claimed.id)
    return True


def missing_model_detail(profile, home):
    """The refusal text: the card's own remedy first (the owner clips ``detail`` at 160 characters),
    then the profile's, with the assignee's root spelled out rather than in one shell's syntax."""
    from hermes_cli.profiles import profile_root_for_env_home
    from pathlib import Path
    root = profile_root_for_env_home(str(home), Path(home))
    return (f"No model configured for profile {profile}; pin one on this card with `hermes kanban set-model`, "
            f"or run `hermes -p {profile} model` with HERMES_HOME={root}")
