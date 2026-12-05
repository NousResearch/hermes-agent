"""A claimed card's model, resolved once for the dispatcher's pre-spawn refusal and the owner's launch
policy, and the refusals themselves: an unresolvable model, and a provider whose endpoint cannot serve
the model its profile names. Imports no gateway runner: the dispatcher reads config only."""
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def task_model(task, config) -> tuple[str, bool]:
    """``(model, unresolved)`` the card runs: its ``--model`` (a card's ``--provider`` never comes
    without one); else the profile's own (``model.default``, the claimed welcome trial), the named
    endpoint's model, then the provider's catalog default. ``auto`` and a self-hosted (loopback, LAN)
    server stay ``''`` for the turn to resolve, as the gateway does, before any catalog default, and a
    fallback chain answers an empty primary: nothing here probes a credential or a server."""
    from hermes_cli.anon_auth import trial_model
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.models import get_default_model_for_provider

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
    identity, entry = _route(held, config)
    if str(entry.get('model') or '').strip():
        return str(entry['model']).strip(), False
    if identity == 'auto':
        return '', False
    base_url = _route_base_url(identity, held, entry)
    if base_url and _self_hosted(base_url):
        return '', False
    model = '' if entry else get_default_model_for_provider(identity)
    return model, not model and not get_fallback_chain(config)


def _route(held, config) -> tuple[str, dict]:
    """``(identity, named entry)`` the turn runs: the route identity of the held ``model:`` block, and
    the ``custom_providers`` entry it names (else ``{}``). ``identity`` is the provider the turn's own
    resolver runs, which is not always the catalog's (``qwen`` is Qwen OAuth there)."""
    from gateway.session_route_identity import profile_route_identity
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    identity = profile_route_identity(dict(config, model=held))
    entry = (_get_named_custom_provider(str(held.get('provider') or ''), config=config, resolve_credentials=False)
             if identity.startswith('custom:') else None) or {}
    if not entry and identity not in ('auto', 'custom', 'openrouter'):
        identity = _turn_provider(held, identity)
    return identity, entry



def _turn_provider(held, identity) -> str:
    """The built-in provider the turn's own resolver (``auth.resolve_provider``) runs the held name as, where the
    catalog's aliases may differ: ``qwen`` is Alibaba there but Qwen OAuth for the turn, whose catalog is empty."""
    from hermes_cli.auth import AuthError, resolve_provider
    try:
        return resolve_provider(str(held.get('provider') or ''))
    except AuthError:
        return identity


# Overrides the runtime reads in a provider's own resolver rather than through its registry ``base_url_env_var``.
_RUNTIME_BASE_URL_ENV = {'openai-codex': 'HERMES_CODEX_BASE_URL', 'nous': 'NOUS_INFERENCE_BASE_URL',
                         'qwen-oauth': 'HERMES_QWEN_BASE_URL'}


def _route_base_url(identity, held, entry, read=None) -> str:
    """Where the turn's request goes. *read* answers a variable's value: the bound profile's scope by
    default, or the profile's own ``.env`` when the caller is judging that file."""
    from agent.secret_scope import get_secret_str
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    read = read or get_secret_str
    # A named entry owns its own URL; the bare custom and OpenRouter runtime also honor scoped .env.
    base_url = str(entry.get('base_url') or held.get('base_url') or '').strip()
    if entry:
        return base_url
    if identity not in ('custom', 'openrouter'):
        return _builtin_base_url(identity, base_url, read)
    if str(held.get('provider') or '').strip().lower() in LLAMACPP_ALIASES:
        return 'http://127.0.0.1'  # the managed llama.cpp server, whatever model.base_url says (_resolve_llamacpp_runtime)
    return (read('CUSTOM_BASE_URL').strip() or base_url
            or read('OPENROUTER_BASE_URL').strip())


def _builtin_base_url(identity, base_url, read) -> str:
    """Where a built-in provider's turn may go. Its scoped ``*_BASE_URL``, ``model.base_url`` and registry default win
    in a different order on each runtime branch (pool row, alias, Anthropic, Foundry), so a self-hosted one of them
    decides; otherwise the first one set, which is public like the rest."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from hermes_cli.runtime_provider_custom import _DIRECT_API_BASE_URLS
    pconfig = PROVIDER_REGISTRY.get(identity)
    env_var = (getattr(pconfig, 'base_url_env_var', '') or _RUNTIME_BASE_URL_ENV.get(identity)
               or ('OPENAI_BASE_URL' if identity in _DIRECT_API_BASE_URLS else ''))
    urls = [url for url in ((read(env_var).strip() if env_var else ''), base_url,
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


# -- Provider preflight -------------------------------------------------------
#
# A provider misconfiguration in ONE profile's files used to reach the fleet as a bare 401 from the
# worker: every card on that profile blocked with `last_failure_error` naming the provider and the KEY
# ("Ollama Cloud rejected your API key") while the key was valid and the URL was wrong. Nothing on the
# board named the profile, the variable or the file. These checks run before a worker exists, so the
# refusal IS the diagnosis — and each is confirmed by the profile's own files or by the endpoint
# itself, never by a remote catalog that may be stale (a catalog miss is deliberately not a refusal:
# `hermes_cli.models_validate` soft-accepts one, and refusing it at dispatch would stop profiles that
# work).

_PROBE_TIMEOUT = 2.0
# A daemon whose model store is not traversable answers HTTP 500 on /api/tags while /api/ps still says
# 200, so it looks half-alive and every model reads as missing. These are its own words.
_STORE_FAILURE_MARKERS = ('ensure path elements are traversable', 'cannot create a file when that file already exists',
                          'mkdir ', 'access is denied')
# `:cloud`/`-cloud` ids are proxied by the local daemon to Ollama Cloud and have no local blob, so the
# daemon's own listing can never contain them: judging them there would refuse every working profile.
_CLOUD_PROXIED_SUFFIXES = (':cloud', '-cloud')


@dataclass(frozen=True)
class EndpointProbe:
    """What a self-hosted endpoint said about itself. ``status`` is ``ok`` (it listed its models),
    ``store_failed`` (it answers but cannot read its model store), ``not_native`` (not Ollama's
    ``/api/tags``) or ``unreachable`` (down, or the probe was refused)."""

    status: str
    models: tuple[str, ...] = ()
    detail: str = ''


def probe_endpoint(base_url: str, *, timeout: float = _PROBE_TIMEOUT) -> EndpointProbe:
    """Ask *base_url*'s Ollama-native API what it serves, separating a broken model store from a dead
    server. Read-only and bounded; never raises — an endpoint that will not answer is ``unreachable``,
    which is left to the turn, because a daemon that is simply down is not a configuration fault."""
    import json
    import urllib.error
    import urllib.request

    from hermes_cli.models_local import _parse_ollama_tags, _root_for_ollama_native_api

    root = _root_for_ollama_native_api(base_url)
    if not root:
        return EndpointProbe('not_native')

    def fetch(path: str) -> tuple[int, bytes]:
        with urllib.request.urlopen(root.rstrip('/') + path, timeout=timeout) as resp:
            return int(getattr(resp, 'status', 0) or 0), resp.read()

    try:
        _, body = fetch('/api/tags')
    except urllib.error.HTTPError as exc:
        body = _read_all(exc)
        if _store_failure(body) or (int(exc.code or 0) >= 500 and _answering(fetch)):
            return EndpointProbe('store_failed', detail=_first_line(body) or f'HTTP {exc.code}')
        return EndpointProbe('not_native' if int(exc.code or 0) in (404, 405) else 'unreachable',
                             detail=_first_line(body))
    except (OSError, ValueError) as exc:  # URLError, TimeoutError and an unusable URL all mean "asked, no answer"
        return EndpointProbe('unreachable', detail=type(exc).__name__)
    try:
        models = _parse_ollama_tags(json.loads(body.decode('utf-8', 'replace')))
    except ValueError:
        models = None
    return EndpointProbe('not_native') if models is None else EndpointProbe('ok', models=tuple(models))


def _read_all(exc) -> str:
    try:
        return (exc.read() or b'').decode('utf-8', 'replace')
    except Exception:  # health: allow BLE001 -- a body we cannot read only shortens the detail
        return ''


def _first_line(text: str, limit: int = 150) -> str:
    line = next((ln.strip() for ln in str(text or '').splitlines() if ln.strip()), '')
    return line if len(line) <= limit else line[:limit - 1] + '…'


def _store_failure(text: str) -> bool:
    low = str(text or '').lower()
    return any(marker in low for marker in _STORE_FAILURE_MARKERS)


def _answering(fetch) -> bool:
    """Whether the daemon answers a liveness probe at all (``/api/ps``): the other half of the
    store-failure signature, which separates a broken store from a server that is simply failing."""
    try:
        status, _ = fetch('/api/ps')
    except Exception:  # health: allow BLE001 -- no answer here IS the answer
        return False
    return 200 <= status < 300


def _model_block(config) -> dict:
    """The ``model:`` block as a dict (a bare string is the model id)."""
    block = config.get('model') if isinstance(config, dict) else None
    if isinstance(block, str):
        return {'default': block.strip()} if block.strip() else {}
    return dict(block) if isinstance(block, dict) else {}


def _endpoint_serves(model_id: str, served) -> bool:
    """Whether this listing can judge *model_id*: a ``:cloud``/``-cloud`` id is proxied to Ollama Cloud
    and is left to the turn, since the daemon's own listing never carries it."""
    return model_id.endswith(_CLOUD_PROXIED_SUFFIXES) or model_id in set(served)


def _missing_key_var(identity: str, held: dict, secret) -> str:
    """The credential variable this profile resolves to nothing, else ``''``. Only an ``api_key``
    provider is judged: OAuth, external-CLI and AWS-SDK rows mint their credential elsewhere, and any
    of a row's declared variables satisfies it (``zai`` accepts GLM_/ZAI_/Z_AI_API_KEY)."""
    from hermes_cli.auth import PROVIDER_REGISTRY

    declared = str(held.get('key_env') or held.get('api_key_env') or '').strip()
    if declared:
        return '' if secret(declared) else declared
    pconfig = PROVIDER_REGISTRY.get(identity) if identity else None
    if pconfig is None or str(getattr(pconfig, 'auth_type', 'api_key') or 'api_key') != 'api_key':
        return ''
    names = [str(n).strip() for n in (getattr(pconfig, 'api_key_env_vars', ()) or ()) if str(n or '').strip()]
    if not names or any(secret(n) for n in names):
        return ''
    return names[0]


def _refusal(profile: str, code: str, body: str, remedy: str) -> str:
    # The dispatcher stores at most 500 characters of a refusal, so the profile, the code, the variable
    # and the file all have to survive inside that: the full text goes to the task's worker log.
    return f"Provider preflight failed: profile '{profile}' ({code}): {body} {remedy}"


def _secret_reader(profile: str, dotenv: dict, *, bound_scope: bool):
    """``name -> value`` as *profile*'s runtime resolves it.

    ``bound_scope`` is the dispatcher's case: the caller entered the assignee's profile scope
    (``_worker_profile_scope``), so a variable the file lacks may still resolve from that profile's
    own store. A FLEET run judges profiles other than the bound one, so its ``.env`` is the ONLY
    source — inheriting the running profile's value would hide precisely the fault being looked for
    (a sibling profile's working value answering for a broken one). The default profile is the single
    home a single-profile process lets read its environment, so there it counts too."""
    import os

    if bound_scope:
        from agent.secret_scope import get_secret_str

        return lambda name: (dotenv.get(name, '') or get_secret_str(name) or '').strip()
    if profile == 'default':
        return lambda name: (dotenv.get(name, '') or os.environ.get(name, '') or '').strip()
    return lambda name: (dotenv.get(name, '') or '').strip()


def provider_refusal(profile: str, home, config: dict, *, model_id: str = '', bound_scope: bool = True) -> str:
    """The refusal text when *profile*'s provider cannot serve the model its config names, else ``''``.
    Every message names the profile, the variable or field, and the file to edit — the bare 401 named
    none of the three, which is why the same fault survived for weeks.

    Read-only and bounded: the profile's config, its own ``.env``, and (for a self-hosted endpoint) one
    loopback probe. A pinned card is judged by its own model, so callers skip this for one."""
    from pathlib import Path

    from agent.secret_scope import load_env_file
    from hermes_cli.providers import endpoint_trap

    home_path = Path(home)
    env_path = home_path / '.env'
    dotenv = load_env_file(env_path)
    secret = _secret_reader(profile, dotenv, bound_scope=bound_scope)

    held = _model_block(config)
    if not held:
        return ''
    model_id = model_id or str(held.get('default') or held.get('model') or '').strip()
    identity, entry = _route(held, config)
    requested = str(held.get('provider') or '').strip()

    # (1) The endpoint is reached by OMISSION. This is the fault that read as a bad API key.
    trap = endpoint_trap(identity or requested)
    if trap is not None:
        stated = (str(entry.get('base_url') or '').strip() or str(held.get('base_url') or '').strip()
                  or secret(trap.env_var))
        if not stated:
            return _refusal(
                profile, 'base_url_unstated',
                f"{trap.env_var} is absent from {env_path}, so '{model_id}' on '{identity or requested}' "
                f"would go to {trap.fallback_url}, where {trap.reason}.",
                f"Add {trap.env_var}=<endpoint> to that file, or set model.base_url.")

    base_url = _route_base_url(identity, held, entry, secret)
    self_hosted = _self_hosted(base_url) if base_url else False

    # (2) A self-hosted endpoint's own store decides. A broken store is an environment fault, not a
    # model or key rejection, and has to say so.
    if self_hosted:
        probe = probe_endpoint(base_url)
        if probe.status == 'store_failed':
            return _refusal(
                profile, 'store_failed',
                f"{base_url} answers but cannot read its model store (GET /api/tags: {_first_line(probe.detail, 110)}).",
                "A store-path failure, not a rejected model or key: fix the store path (a dangling "
                "~/.ollama/models symlink is usual).")
        if probe.status == 'ok' and model_id and not _endpoint_serves(model_id, probe.models):
            return _refusal(
                profile, 'model_not_at_endpoint',
                f"model.default '{model_id}' is not one {base_url} serves (its /api/tags lists: "
                f"{', '.join(probe.models[:4]) or 'nothing'}).",
                f"Fix model.default in {home_path / 'config.yaml'} to an id that endpoint reports.")

    # (3) A declared credential variable that resolves to nothing can only be refused: the request
    # would go out unauthenticated and come back as "rejected your API key".
    missing = '' if self_hosted else _missing_key_var(identity, held, secret)
    if missing:
        return _refusal(
            profile, 'key_env_missing',
            f"{missing} is absent from {env_path}, so provider '{identity}' would send no credential.",
            f"Add {missing} to that file.")
    return ''


@dataclass(frozen=True)
class ProfileFault:
    """One profile whose provider configuration cannot serve a worker, and the text that says so."""

    profile: str
    home: str
    message: str


@dataclass(frozen=True)
class FleetPreflightReport:
    """``checked`` profiles that passed, and the ``faults`` that would refuse a dispatch."""

    checked: tuple[str, ...] = ()
    faults: tuple[ProfileFault, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.faults


def fleet_preflight(names=None) -> FleetPreflightReport:
    """Judge every profile's provider configuration the way a dispatch would, without spawning one.

    This is the fleet-level counterpart of the dispatcher's per-card refusal: tonight's fault was one
    profile's missing variable, and nothing surfaced it until 55 cards had blocked. Each profile is
    judged against its OWN ``.env`` (see :func:`_secret_reader`) so a working sibling can never answer
    for a broken one. Read-only; a profile whose config the backend cannot serve is reported, never
    skipped silently — an unreadable profile is a fault, not a pass."""
    from pathlib import Path

    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.profiles import list_profile_names, resolve_profile_env

    checked: list[str] = []
    faults: list[ProfileFault] = []
    for name in [str(n) for n in (names or list_profile_names())]:
        try:
            home = resolve_profile_env(name)
        except FileNotFoundError:
            continue  # no profile dir: nothing can be dispatched for it either
        config_path = Path(home) / 'config.yaml'
        try:
            config = load_user_config_effective(config_path, fail_closed=True)
        except Exception as exc:  # health: allow BLE001 -- an unreadable profile is a fault, not a pass
            faults.append(ProfileFault(name, str(home), _refusal(
                name, 'config_unreadable', f"{config_path} could not be read: {exc}",
                'Fix that file (and any ${VAR} it expands) before dispatching to this profile.')))
            continue
        message = provider_refusal(name, home, config, bound_scope=False)
        if message:
            faults.append(ProfileFault(name, str(home), message))
        else:
            checked.append(name)
    return FleetPreflightReport(checked=tuple(checked), faults=tuple(faults))


def _refuse(task, board, message: str) -> None:
    """Record the refusal in the task's worker log and raise: the dispatcher books ``spawn_failed``."""
    unblock = f"hermes kanban{f' --board {board}' if board else ''} unblock {task.id}"  # from any current board
    text = f"{message}; then `{unblock}` if it was blocked"
    from hermes_cli.kanban_worker_log import open_task_worker_log

    with open_task_worker_log(task, board) as log:
        log.write(f"Kanban worker refused: {text}\n".encode())
    raise RuntimeError(text)


def refuse_unresolved_model(task, workspace: str, board: str | None) -> None:
    """Raise (the caller records ``spawn_failed``) when the owner would refuse the card for a missing
    model or a provider that cannot serve it, with the reason in the task's worker log. Reads the
    assignee's effective config plus its own ``.env``; probes only a self-hosted endpoint. A config
    backend outage (``ConfigBackendUnavailable``, a ``SystemExit`` the dispatcher would not catch)
    raises ``ProfileConfigUnavailable`` instead."""
    from pathlib import Path
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective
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
            config = load_user_config_effective(Path(home) / 'config.yaml', fail_closed=True)
            _, unresolved = task_model(task, config)
            provider_message = provider_refusal(profile, home, config)
    except ConfigBackendUnavailable as exc:
        raise ProfileConfigUnavailable(f"config backend unavailable for profile {profile}: {exc}") from exc
    except Exception:  # health: allow BLE001 -- unreadable config included: the owner decides; logged
        logger.debug("kanban model preflight for %s skipped", task.id, exc_info=True)
        return
    # A refusal spends the retry budget; once it blocks the card, set-model alone does not re-run it.
    if provider_message:
        _refuse(task, board, provider_message)
    if not unresolved:
        return
    _refuse(task, board, missing_model_detail(profile, home))


def missing_model_detail(profile, home):
    """The refusal text: the card's own remedy first (the owner clips ``detail`` at 160 characters),
    then the profile's, with the assignee's root spelled out rather than in one shell's syntax."""
    from hermes_cli.profiles import profile_root_for_env_home
    from pathlib import Path
    root = profile_root_for_env_home(str(home), Path(home))
    return (f"No model configured for profile {profile}; pin one on this card with `hermes kanban set-model`, "
            f"or run `hermes -p {profile} model` with HERMES_HOME={root}")
