"""Borrow frozen config credentials from the existing profile source, not a vault."""
import hashlib
import hmac
import json
import logging
from dataclasses import asdict

from agent.credential_persistence import fingerprint_secret_value
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)
# (reference, key) pairs already reported (a dropped path, the auxiliary task or fallback it disabled): the
# ref is never pruned, so without this every turn of a long-lived session re-logs the same mismatch. Keyed by
# the reference (it names its session), so a re-bind that drops again is a new report.
_REPORTED_DROPS = set()
PREFIX = 'profile-config-v1:'
_ABSENT = object()


def _defined(root, path):
    """The value *root* defines at *path*, else ``_ABSENT`` when the key is simply not there."""
    value = root
    for key in path:
        if isinstance(value, list) and type(key) is int:
            if not 0 <= key < len(value):
                return _ABSENT
        elif not isinstance(value, dict) or key not in value:
            return _ABSENT
        value = value[key]
    return value


def route_entry_path(config):
    """The config path of the ``providers:`` / ``custom_providers:`` entry *config*'s ``model:`` route uses, else None."""
    from hermes_cli.runtime_provider_custom import (custom_provider_config_path_for_url,
                                                    named_custom_provider_config_path)
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    provider = str(model.get('provider') or '')
    if provider.strip().lower() == 'custom':
        # A bare custom route authenticates with the entry owning its base_url (the pool's owner).
        return custom_provider_config_path_for_url(model.get('base_url'), config)
    return named_custom_provider_config_path(provider, config)


def _route_paths(policy):
    """Secret paths the session's own route authenticates with: its ``model:`` block, a direct alias's
    key (``api_key_from``) and the one ``providers:`` / ``custom_providers:`` entry the runtime's own
    named-provider selection routes its provider through."""
    config = json.loads(policy.config_json)
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    paths = {('model', key) for key in model}
    if isinstance(model.get('api_key_from'), list):
        paths.add(tuple(model['api_key_from']))
    selected = route_entry_path(config)
    entry = _defined(config, selected) if selected else _ABSENT
    if selected and isinstance(entry, dict):
        paths |= {selected + (field,) for field in entry}
    return paths


def _on_default_alias(policy):
    """*policy* on the route of the alias its unpicked default names, so that alias's key counts as its route's own."""
    from dataclasses import replace
    from gateway.session_policy import picks_own_route
    from hermes_cli.model_switch_providers import expand_default_alias
    config = json.loads(policy.config_json)
    if picks_own_route(policy, config, json.loads(policy.request_json)):
        return policy
    return replace(policy, config_json=json.dumps(expand_default_alias(config)))


# Request-header blocks a route sends next to its key. One the profile REMOVED is simply no longer sent
# (as a new session would not send it): no other credential fills a missing header, unlike a missing key.
_HEADER_BLOCKS = ('headers', 'extra_headers')


def _is_header_block(path):
    return isinstance(path[-1], str) and path[-1].lower() in _HEADER_BLOCKS


class RecoveredSecrets(dict):
    """The frozen secrets still valid, plus ``dropped``: the paths whose value changed or was removed
    in config.yaml since the session started (never supplied; the policy disables what used them)."""
    dropped = ()
    dead_route: tuple = ()  # the dropped paths of the chat's own route, for an explicit switch away from it
    session = None
    reported_as = None  # the _REPORTED_DROPS key of this reference


def policy_identity(policy, unhashed=()):
    data = asdict(policy)
    data.pop('credential_ref')
    data.pop('config_secret_ref')
    # Fields added after release are hashed only when set, so an older session's reference still matches.
    if data.get('editor_mcp_json') is None:
        data.pop('editor_mcp_json', None)
    if not data.get('coding_posture'):
        data.pop('coding_posture', None)
    for name in ('client_env_json', 'client_env_rules_json'):
        if data.get(name) is None:
            data.pop(name, None)
    if not data.get('client_env_remote'):
        data.pop('client_env_remote', None)
    if data.get('edit_approval_policy', 'ask') == 'ask':
        data.pop('edit_approval_policy', None)
    for name in unhashed:  # _legacy_identities: a field the stamping gateway did not have yet
        data.pop(name, None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


# Policy fields a release added after frozen config secrets shipped, hashed unconditionally by the
# gateway that added them. A reference an older gateway stamped never hashed them; at their defaults
# they carry nothing that gateway could have seen, so the same policy without them is its policy.
# The commit that added each, to audit this list against the stamping releases:
_LATER_POLICY_FIELDS = (('skills_prompt', None),          # 2ee1cd1ebb02
                        ('kanban_json', None),            # c8f8d9ae6384
                        ('safe_mode', False),             # 53d362e18741
                        ('ignore_user_config', False))    # 53d362e18741


def _legacy_identities(policy):
    """Every whole-policy hash a gateway older than ``bound`` could have stamped for *policy*: the
    current hash, plus each subset of the later fields dropped while they are at their defaults."""
    from itertools import combinations
    unset = [name for name, default in _LATER_POLICY_FIELDS if getattr(policy, name) == default]
    return {policy_identity(policy, dropped)
            for size in range(len(unset) + 1) for dropped in combinations(unset, size)}


def _fingerprint(value):
    return fingerprint_secret_value(value if isinstance(value, str) else json.dumps(value, sort_keys=True))


# What a frozen secret authenticates: the endpoint fields of the block that holds it (``model:``, a
# ``providers:`` entry, an MCP server), plus the endpoint its route RESOLVES to when that lives in another
# block. A secret is bound to these, never to the rest of the policy. ``api`` is an entry's URL field
# (runtime_provider_custom._entry_url reads it before ``url``/``base_url``).
_ENDPOINT_KEYS = ('provider', 'base_url', 'api', 'url', 'command', 'args', 'api_mode')
_ENTRY_SECTIONS = ('providers', 'custom_providers')
# An auxiliary route naming no provider of its own (or ``main``/``auto``) goes where the session's
# ``model:`` route goes, so its key authenticates that endpoint too.
_AUX_FOLLOWS_MAIN = ('', 'auto', 'main')


def _route_owner(config, path):
    """The config path of the ROUTE block a secret at *path* rides with, else None. Every route shape a
    consumer reads: ``model:`` and its aliases (``model.aliases.<n>``, ``model_aliases.<n>``), both
    fallback sections in dictionary (one route) and list form, and each ``auxiliary.<task>`` route with
    its ``fallback_chain`` entries. A secret nested deeper in a route (headers, extra_body) rides with it."""
    head, rest = path[0], tuple(path[1:])
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    if isinstance(model.get('api_key_from'), list) and tuple(model['api_key_from']) == tuple(path):
        # ``/model <alias>`` with a literal key: config() projects the alias entry's key into ``model.api_key``,
        # so it authenticates the session's ``model:`` route, not the alias entry it is stored under.
        return ('model',)
    if head == 'model':
        if rest[:1] == ('aliases',) and len(rest) > 2:
            return ('model', 'aliases', rest[1])
        return ('model',)
    if head == 'model_aliases' and len(rest) > 1:
        return ('model_aliases', rest[0])
    if head in ('fallback_model', 'fallback_providers'):
        if isinstance(config.get(head), list) and rest and type(rest[0]) is int:
            return (head, rest[0])
        return (head,)
    if head == 'auxiliary' and len(rest) > 1:
        task = rest[0]
        if rest[1] == 'fallback_chain' and len(rest) > 3 and type(rest[2]) is int:
            return ('auxiliary', task, 'fallback_chain', rest[2])
        return ('auxiliary', task)
    return None


def _owner_block(config, path):
    """The config path of the block whose endpoint the secret at *path* authenticates: a route block
    (_route_owner) or a provider entry as a whole, else the secret's own parent block."""
    route = _route_owner(config, path)
    if route is not None:
        return route
    if path[0] in _ENTRY_SECTIONS:
        return tuple(path[:2])
    return tuple(path[:-1])


def _resolved(owner, block, config, resolve=None):
    """``(provider_identity, url)`` the route *block* at *owner* is actually sent to (*resolve*: the
    route resolver, ``resolved_route`` unless a check reconstructs an older build's spelling)."""
    from gateway.session_route_identity import resolved_route
    resolve = resolve or resolved_route
    if owner[0] == 'auxiliary':
        provider = str(block.get('provider') or '').strip().lower()
        if provider in _AUX_FOLLOWS_MAIN and not str(block.get('base_url') or '').strip():
            main = config.get('model') if isinstance(config.get('model'), dict) else {}
            return ['main', *resolve(main, config)]
    return list(resolve(block, config))


# Endpoint fields holding a URL: digested in normalize_route_base_url's form, so a re-spelling of the same
# endpoint (host case, a trailing slash, the scheme's default port) is not a moved endpoint.
_URL_KEYS = ('base_url', 'api', 'url')


def _url(value):
    from hermes_cli.route_identity import normalize_route_base_url
    return normalize_route_base_url(str(value or '').strip())


def _endpoint_snapshot(config, path, resolve=None):
    """The ``[path, endpoint]`` payload ``_binding`` digests for the secret at *path*."""
    owner = _owner_block(config, path) if path and path[0] is not None else None
    block = _defined(config, owner) if owner else _ABSENT
    endpoint = {k: block[k] for k in _ENDPOINT_KEYS if k in block} if isinstance(block, dict) else {}
    if isinstance(block, dict) and _route_owner(config, path) is not None:
        # A route's key authenticates what it resolves to: a named ``providers:`` entry's URL included.
        endpoint['resolved'] = _resolved(owner, block, config, resolve)
        endpoint['resolved'][-1] = _url(endpoint['resolved'][-1])
    elif isinstance(block, dict) and path[0] in _ENTRY_SECTIONS:
        from hermes_cli.runtime_provider_custom import _entry_url
        endpoint['resolved'] = _url(_entry_url(block))
    for key in _URL_KEYS:
        if isinstance(endpoint.get(key), str):
            endpoint[key] = _url(endpoint[key])
    return [list(path), endpoint]


def _digest_binding(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _binding(config, path):
    """Digest of the endpoint the secret at *path* authenticates in the frozen *config* (a terminal-scope
    secret, ``path[0] is None``, authenticates no endpoint)."""
    return _digest_binding(_endpoint_snapshot(config, path))


def _profile_env_reader(home):
    """``name -> value`` for the endpoint overrides the runtime resolver reads with ``get_secret``, from
    the session's own profile *home*: ``owner_secret_scope`` (the launch profile keeps its launcher-
    injected env under multiplexing, a secondary sees only its own files), then (single-profile only,
    as ``get_secret`` falls through) the process env. Built on first use: most checks never ask."""
    import os

    from agent.secret_scope import is_multiplex_active
    from tui_gateway.launch_profile_policy import owner_secret_scope
    scope = []

    def read(name):
        if not scope:
            scope.append(owner_secret_scope(home))
        value = scope[0].get(name)
        if value is None and not is_multiplex_active():
            value = os.environ.get(name)
        return str(value or '').strip()
    return read


def _builtin_effective_url(identity, own, read_env, main):
    """Where the built-in resolver sends a route naming built-in *identity* with *own* ``base_url``
    (``''`` for none): the launch route's effective endpoint, env override included, never only the
    compiled-in default host (an ``OPENROUTER_BASE_URL`` mirror is where that key went). *main*: the
    block is the ``model:`` route; every other route (auxiliary task, fallback, alias) hands its own
    ``base_url`` to the client as ``explicit_base_url``, which wins over every override."""
    if identity == 'openrouter':
        from hermes_constants import OPENROUTER_BASE_URL
        # _resolve_openrouter_runtime's precedence: explicit > CUSTOM_BASE_URL > the block's own > mirror > default.
        explicit = '' if main else own
        return (explicit or read_env('CUSTOM_BASE_URL') or own or read_env('OPENROUTER_BASE_URL')
                or OPENROUTER_BASE_URL)
    from hermes_cli.auth import PROVIDER_REGISTRY
    pconfig = PROVIDER_REGISTRY.get(identity)
    env_var = str(getattr(pconfig, 'base_url_env_var', '') or '')
    return (own or (read_env(env_var) if env_var else '')
            or str(getattr(pconfig, 'inference_base_url', '') or ''))


def _pre_151775_route(model_cfg, config, read_env):
    """``resolved_route`` as a gateway from before #151775 stamped it, for a route block whose bare
    built-in name (``openrouter``, ``anthropic``, any case) now resolves to the user's ``providers:``
    entry keyed the same (``custom:<key>``); None for every other route, and for one whose endpoint
    #151775 really moved.

    Before #151775 such a name meant the built-in: identity = its canonical id, URL = the block's own
    ``base_url`` (``''`` when it names none). That build is accepted only when the endpoint it sent
    the key to (the built-in's effective endpoint, *read_env* supplying the profile's overrides) is
    the one the route resolves to now: a spelling change alone is not a moved endpoint (#154342), a
    built-in host or mirror replaced by another entry URL is.
    """
    from gateway.session_route_identity import _canonical, resolved_route
    from hermes_cli.runtime_provider_custom import builtin_name_user_entry
    identity, url = resolved_route(model_cfg, config)
    name = str((model_cfg or {}).get('provider') or '').strip().lower()
    if not identity.startswith('custom:') or builtin_name_user_entry(name, config.get('providers')) is None:
        return None
    builtin = _canonical(name)
    own = str(model_cfg.get('base_url') or '').strip().rstrip('/')
    main = model_cfg is config.get('model')  # the frozen tree's own block, not an equal copy
    if _url(_builtin_effective_url(builtin, own, read_env, main)) != _url(url):
        return None
    return builtin, own


def _pre_151775_binding(config, path, read_env):
    """The digest a pre-#151775 gateway stamped for *path*, when it differs from today's only by that
    route-identity change; else None."""
    if not path or path[0] is None or _route_owner(config, path) is None:
        return None
    changed = []

    def resolve(model_cfg, cfg):
        legacy = _pre_151775_route(model_cfg, cfg, read_env)
        if legacy is None:
            from gateway.session_route_identity import resolved_route
            return resolved_route(model_cfg, cfg)
        changed.append(legacy)
        return legacy
    payload = _endpoint_snapshot(config, path, resolve)
    return _digest_binding(payload) if changed else None


def _bound_matches(config, path, digest, read_env):
    """Whether *digest* (frozen in ``bound``) still binds the secret at *path* to the endpoint the frozen
    *config* routes it to: today's binding, or the one a pre-#151775 gateway stamped for that same
    endpoint (#154342). Newly stamped bindings always use today's spelling."""
    if hmac.compare_digest(_binding(config, path), digest):
        return True
    legacy = _pre_151775_binding(config, path, read_env)
    return legacy is not None and hmac.compare_digest(legacy, digest)


def config_reference(authority, session_id, policy, secrets):
    from gateway.session_persistence import authority_persistence
    home = authority_persistence(authority).scope.profile_dir
    config = json.loads(policy.config_json)
    return PREFIX + json.dumps({'home': str(home), 'profile': authority.profile_id,
        # ``policy`` (the whole-policy hash) is still written for an older gateway reading this reference;
        # this gateway checks ``bound``: each secret against the endpoint it authenticates (CFG-10).
        'session': session_id, 'policy': policy_identity(policy),
        'bound': [[list(path), _binding(config, path)] for path in secrets],
        'entries': [[list(path), _fingerprint(value)] for path, value in secrets.items()]},
        sort_keys=True)


def _field(path):
    return '.'.join(str(part) for part in path if part is not None)


def _check_scope(authority, source, policy, home, skip):
    """Refuse, by name, a reference from another home or profile, or a secret whose endpoint the policy
    moved without re-binding it. A change to anything else in the policy (model name, reasoning, toolsets,
    an unrelated provider or MCP server, a policy field a later release added) is not a credential change."""
    for name, mine in (('home', str(home)), ('profile', authority.profile_id)):
        if source[name] != mine:
            raise AuthorityRefusal('launch_credentials_unavailable', field=name,
                                   detail=f'the frozen config credentials belong to another {name}')
    if 'bound' not in source:
        # Stamped before ``bound``: its whole-policy hash is its only endpoint guard, so it must still
        # match -- allowing for the policy fields added since, at their defaults (_legacy_identities).
        # The next re-bind writes ``bound``.
        if source['policy'] not in _legacy_identities(policy):
            raise AuthorityRefusal('launch_credentials_unavailable', field='config_secret_ref',
                                   detail='stamped by an older gateway for another session policy')
        return
    config, read_env = json.loads(policy.config_json), _profile_env_reader(home)
    for path, digest in source['bound']:
        if path[0] not in skip and not _bound_matches(config, path, digest, read_env):
            raise AuthorityRefusal('launch_credentials_unavailable', field=_field(path),
                                   detail='its endpoint moved in the session policy without a re-bind')


def secrets_moved(ref, secrets, sections):
    """Whether *secrets* (the private values of *sections*, as the profile has them now) differ from the ones
    the durable reference *ref* froze there, by fingerprint. Unknown for an in-memory reference: False."""
    if ref is not None and not ref.startswith(PREFIX):
        return False
    entries = json.loads(ref[len(PREFIX):])['entries'] if ref else []
    frozen = {tuple(path): fingerprint for path, fingerprint in entries if path[0] in sections}
    return frozen != {path: _fingerprint(value) for path, value in secrets.items()}


def _refuse_or_drop(path, value, route, session, dropped, reported_as):
    """A frozen secret at *path* the profile changed or removed (*value*): refuse the session when it is
    its own route's credential, else record it in *dropped* (never supplied again)."""
    if tuple(path) in route:
        if value is _ABSENT and _is_header_block(path):
            return  # the profile no longer sends this header block on the route: nor does the session
        raise AuthorityRefusal('launch_credentials_unavailable', field=_field(path),
                               detail=('removed from' if value is _ABSENT else 'changed in')
                               + ' config.yaml since this session started')
    # Any other secret (an MCP env token, an unused provider's key) is simply no longer
    # supplied: the frozen tree holds None there, never the profile's new value.
    _warn_once(reported_as, tuple(path), 'Session %s: frozen config secret %s no longer matches the profile '
               'config; skipping it', session, path)
    dropped.append(tuple(path))


# The references an entry authenticates with when it declares no literal key: a re-setup writes a new
# name (it is derived from the entry), so a replaced name is a replaced credential, not a moved host
# alone. ``api_key_env`` and ``key_env`` are both accepted by the runtime's entry reader.
_CREDENTIAL_REFERENCE_KEYS = ('api_key_env', 'key_env')


def _credential_references(entry, literal):
    """The env references an entry authenticates with, plus the fingerprint of its literal key."""
    return ({key: str(entry.get(key) or '').strip() for key in _CREDENTIAL_REFERENCE_KEYS}, literal)


def _route_credential_entry(config, model):
    """The provider entry the ``model:`` route in *config* takes its credential from, else None."""
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    provider = str((model or {}).get('provider') or '').strip()
    return named_custom_provider_config_path(provider, config) if provider else None


def replaced_route_endpoint(policy, home, skip=(), frozen_keys=None):
    """``(field, detail)`` when the profile replaced the endpoint of the provider this session's route
    pins AND the reference its entry authenticates with; else None.

    A receipt's route is frozen on purpose: ``session_worker_construct.route_runtime`` resolves it inside
    the frozen config, so a later ``model.base_url`` edit never carries this route's frozen credential to
    the new host (R2-M2). What that keeps still is the CREDENTIAL — while the profile still declares the
    entry the route authenticates with, the frozen route keeps dialing where its key was minted. Once the
    profile has replaced both (a re-setup points that provider at another endpoint and writes a new
    reference for its key), the frozen route can no longer authenticate where it dials: the turn runs
    against the retired endpoint with a credential the profile no longer honors, and the provider answers
    plain HTTP 401 — a failure the app cannot tell apart from a wrong key, and no refusal the user can act
    on (#168422, #132640). Refuse by name instead, the way a revoked route secret already is.

    A following session's route is the profile's, not the receipt's: its *skip* is its followed sections,
    and those always carry ``model`` together with ``providers``/``custom_providers``
    (``FOLLOW_MODEL_SECTIONS``), so a re-setup there is a key rotation the live profile supplies — the
    same read ``recover_config_secrets`` already gives every other followed secret.

    A route whose entry kept its reference keeps running (the edit moved a host, not the credential), and
    a route that names no such entry (``custom`` at its own URL, a built-in provider) is not this
    check's."""
    if 'model' in skip:
        return None
    from gateway.run import _load_gateway_config
    from hermes_cli.runtime_provider_custom import _entry_url
    config = json.loads(policy.config_json)
    model = config.get('model') if isinstance(config.get('model'), dict) else {}
    selected = _route_credential_entry(config, model)
    if selected is None:
        return None
    frozen = _defined(config, selected)
    if not isinstance(frozen, dict):
        return None
    live = _load_gateway_config(home / 'config.yaml')
    current_path = _route_credential_entry(live, model)
    current = _defined(live, current_path) if current_path else _ABSENT
    if not isinstance(current, dict):
        return ('model.base_url', "the profile no longer declares this chat's provider endpoint")
    if _url(_entry_url(frozen)) == _url(_entry_url(current)):
        return None
    # The frozen tree holds None for a literal key: compare the fingerprint the durable reference kept.
    held = (frozen_keys or {}).get((*selected, 'api_key'))
    key = current.get('api_key')
    if _credential_references(frozen, held) == _credential_references(
            current, None if key is None else _fingerprint(key)):
        return None
    return ('model.base_url', 'its endpoint and the credential this chat authenticates with were both '
            'replaced in config.yaml since this session started')



def _warn_once(reported_as, key, message, *args):
    """Log *message* the first time this process sees *key* for the reference *reported_as*: every turn
    re-reads the same never-pruned reference, so a drop and what it disables would otherwise re-log."""
    if (reported_as, key) in _REPORTED_DROPS:
        return
    _REPORTED_DROPS.add((reported_as, key))
    logger.warning(message, *args)


def recover_config_secrets(authority, policy, skip=None, *, leaving=False):
    """The frozen config secrets; entries under a *skip* section are neither re-read nor checked. Every
    caller of a following session skips its followed sections: the live profile supplies them, so a key
    rotation there is not a revoked launch credential. *leaving*: the user picked another provider, so the
    route's own dead secrets are dropped (``dead_route``) instead of refused; never for a turn on it."""
    if skip is None:
        skip = policy.followed_sections if policy.follows_profile else ()
    ref = policy.config_secret_ref
    if not ref.startswith(PREFIX):
        values = getattr(authority, '_local_config_secrets', {}).get(ref)
        if values is None:
            raise AuthorityRefusal('launch_credentials_unavailable')
        return {path: value for path, value in values.items() if path[0] not in skip}
    try:
        from gateway.session_persistence import authority_persistence
        source = json.loads(ref[len(PREFIX):])
        home = authority_persistence(authority).scope.profile_dir
        _check_scope(authority, source, policy, home, skip)
        frozen_keys = {tuple(path): fingerprint for path, fingerprint in source['entries']}
        replaced = replaced_route_endpoint(policy, home, skip, frozen_keys)
        if replaced is not None:
            raise AuthorityRefusal('launch_credentials_unavailable', field=replaced[0], detail=replaced[1])
        cached = getattr(authority, '_local_config_secrets', {}).get(ref)
        if cached is not None:
            return {path: value for path, value in cached.items() if path[0] not in skip}
        from gateway.run import _load_gateway_config
        entries = [entry for entry in source['entries'] if entry[0][0] not in skip]
        config = _load_gateway_config(home / 'config.yaml') if any(path[0] is not None for path, _ in entries) else {}
        route = None  # computed on the first mismatch only: an unchanged source never needs it
        values, dropped = RecoveredSecrets(), []
        reported_as = hashlib.sha256(ref.encode()).hexdigest()
        frozen = None  # parsed on the first legacy entry only
        for path, fingerprint in entries:
            value, lookup = config, path
            if path[0] == 'custom_providers' and len(path) > 2 and type(path[1]) is int:
                frozen = json.loads(policy.config_json) if frozen is None else frozen
                lookup = _current_custom_path(frozen, config, path)
            if path[0] is None:
                from terminal_backends.terminal_scope import build_profile_terminal_scope
                value, lookup = build_profile_terminal_scope(home), path[1:]
            value = _defined(value, lookup)
            actual = None if value is _ABSENT else _fingerprint(value)
            if actual is None or not hmac.compare_digest(actual, fingerprint):
                if route is None:
                    route = _route_paths(_on_default_alias(policy))
                if leaving and tuple(path) in route:
                    dropped.append(tuple(path))
                    values.dead_route += (tuple(path),)
                    continue
                _refuse_or_drop(path, value, route, source.get('session'), dropped, reported_as)
                continue
            values[tuple(path)] = value
        values.dropped, values.session, values.reported_as = tuple(dropped), source.get('session'), reported_as
        return values
    except AuthorityRefusal:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        logger.warning('Frozen config reference unreadable: %s', type(exc).__name__)
        raise AuthorityRefusal('launch_credentials_unavailable', field='config_secret_ref',
                               detail=f'unreadable ({type(exc).__name__})') from exc


def _current_custom_path(frozen, config, path):
    """*path* (``custom_providers[i]...``, an index into the frozen list) re-pointed at the profile's
    entry of the SAME canonical identity (``custom_provider_slug``), wherever a reorder moved it.
    An entry the profile no longer declares maps to no index (absent), never to whatever entry now
    sits at ``i``, unless that entry is the same endpoint renamed in place (the fingerprint then decides,
    as on main). A frozen entry with no name has no identity: its index is all there is."""
    from hermes_cli.providers import custom_provider_slug

    def identity(entry):
        if not isinstance(entry, dict) or not (entry.get('name') or entry.get('provider_key')):
            return None
        return custom_provider_slug(str(entry.get('name') or ''), str(entry.get('provider_key') or ''))

    held = frozen.get('custom_providers')
    mine = identity(held[path[1]]) if isinstance(held, list) and 0 <= path[1] < len(held) else None
    current = config.get('custom_providers')
    if mine is None or not isinstance(current, list):
        return path
    if 0 <= path[1] < len(current) and identity(current[path[1]]) == mine:
        return path  # unmoved (also keeps a duplicate-named later entry on its own index)
    for index, entry in enumerate(current):
        if identity(entry) == mine:  # the first match, as the runtime's own name lookup takes
            return (path[0], index, *path[2:])
    from hermes_cli.runtime_provider_custom import _entry_url, _normalize_base_url_for_match as url
    if 0 <= path[1] < len(current) and isinstance(current[path[1]], dict) \
            and url(_entry_url(current[path[1]])) == url(_entry_url(held[path[1]])):
        return path  # renamed in place: same endpoint at the same index, as main read it (the fingerprint decides)
    return (path[0], len(current), *path[2:])  # gone: past the end reads as absent


def _entry_owner_path(entry, config):
    """The ``providers:`` / ``custom_providers:`` entry a fallback entry authenticates through."""
    from hermes_cli.runtime_provider_custom import (custom_provider_config_path_for_url,
                                                    named_custom_provider_config_path)
    provider = str(entry.get('provider') or '').strip()
    if provider.lower() == 'custom':
        return custom_provider_config_path_for_url(entry.get('base_url'), config)
    return named_custom_provider_config_path(provider, config) if provider else None


def retire_dead_route(config, recovered):
    """Remove from the new receipt what the chat leaves behind: the provider entry its dead key belonged to, and
    every fallback that used it. Returns the secrets still in use. A list keeps its positions: they are the paths
    into the profile that the next cold start reads."""
    disable_dropped_secrets(config, recovered.dropped, recovered.session, recovered.reported_as, keep_slots=True)
    for section, entry in {path[:2] for path in recovered.dead_route if path[0] in _ENTRY_SECTIONS}:
        if section == 'providers':
            del config[section][entry]
        else:
            config[section][entry] = {}
    # A disabled fallback or auxiliary route must not regain its other private fields on rebind.
    return {path: value for path, value in recovered.items()
            if path[0] not in ('fallback_providers', 'fallback_model', 'auxiliary') or _defined(config, path) is not _ABSENT}


def disable_dropped_secrets(config, dropped, session=None, reported_as=None, *, keep_slots=False):
    """Disable, in the session's effective *config*, whatever authenticated with a *dropped* frozen
    secret, instead of leaving it with a null key (null means 'resolve another credential' and would
    send another account's key). A fallback using it is removed from the chain; an ``auxiliary.<task>``
    override using it is replaced by the session's primary route (``provider: main``). Never substitutes.
    Each is logged once per *reported_as* (``RecoveredSecrets.reported_as``)."""
    if not dropped:
        return config
    from agent.auxiliary_task_config import _AUX_ROUTE_KEYS
    auxiliary = config.get('auxiliary') if isinstance(config.get('auxiliary'), dict) else {}
    for task in sorted({path[1] for path in dropped if path[0] == 'auxiliary' and len(path) > 2}, key=str):
        block = auxiliary.get(task)
        if isinstance(block, dict):
            # The task's own route is gone with its key: the session's primary route, its own credential.
            auxiliary[task] = {**{k: v for k, v in block.items() if k not in _AUX_ROUTE_KEYS
                                  and k != 'fallback_chain'}, 'provider': 'main'}
            _warn_once(reported_as, ('auxiliary-route', task), 'Session %s: auxiliary task %s returned to the '
                       'primary route: its credential changed in config.yaml since this session started',
                       session, task)
    owners = {path[:2] for path in dropped if path[0] in ('providers', 'custom_providers') and len(path) > 2}
    for section in ('fallback_providers', 'fallback_model'):
        raw = config.get(section)
        if isinstance(raw, dict):
            entries, single = [raw], True
        elif isinstance(raw, list):
            entries, single = list(raw), False
        else:
            continue
        kept = []
        for index, entry in enumerate(entries):
            prefix = (section,) if single else (section, index)
            own = any(path[:len(prefix)] == prefix for path in dropped)
            owner = _entry_owner_path(entry, config) if isinstance(entry, dict) and owners else None
            if own or (owner is not None and tuple(owner) in owners):
                _warn_once(reported_as, ('fallback', section, index), 'Session %s: fallback %s/%s removed: its '
                           'credential changed in config.yaml since this session started', session,
                           (entry or {}).get('provider') if isinstance(entry, dict) else '?',
                           (entry or {}).get('model') if isinstance(entry, dict) else '?')
                if keep_slots and not single:
                    kept.append({})  # a blank fallback is ignored, later credentials keep their indices
                continue
            kept.append(entry)
        if single:
            if kept:
                config[section] = kept[0]
            else:
                config.pop(section, None)
        else:
            config[section] = kept
    return config
