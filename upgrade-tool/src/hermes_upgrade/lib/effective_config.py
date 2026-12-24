"""Read target-release settings from supplied bytes, without running a Hermes loader.

This models a fresh process with the file backend and no last-known-good snapshot. No file is
sanitized or saved. Never put this mapping (or values derived from the managed scope) in a report.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

import yaml
from ruamel.yaml import YAML, YAMLError

from hermes_upgrade import RELEASES
from hermes_upgrade.lib import envfile
from hermes_upgrade.lib.envfile import Env, EnvUnknown
from hermes_upgrade.lib.release_data import defaults

if TYPE_CHECKING:
    from hermes_upgrade.engine.api import HomeView
    from hermes_upgrade.passes.machine import Machine


class _Unavailable(Enum):
    NOT_REPRODUCIBLE = auto()


NOT_REPRODUCIBLE = _Unavailable.NOT_REPRODUCIBLE
UNRESOLVED = envfile.UNRESOLVED

_CONFIG = 'config.yaml'
_BACKEND = 'HERMES_CONFIG_BACKEND'
_IGNORE = 'HERMES_IGNORE_USER_CONFIG'
_REF = re.compile(r'\${([^}]+)}')
_SOURCE = re.compile(r'^[a-z][a-z0-9_-]*:')
_DOTENV_NAME = re.compile(r'\$\{([^}:]*)(?::-[^}]*)?\}')


@dataclass(frozen=True, slots=True)
class _Policy:
    managed_models: bool
    provider_strings: bool
    fast_managed_yaml: bool
    ruamel: bool
    backend: bool
    preserve_user_model: bool
    agent_mapping: bool


# DATA order, including 0.22.2 before 0.22.1. Each threshold is the first writer/reader with the change.
# 0.20.2: v2026.8.16 config.py:2905-2984,3614-3625: nested model IDs and managed model promotion.
# 0.21.4: v2026.9.21 config.py:1790-1848: normalize non-string provider IDs.
# 0.21.6: v0.21.6 config.py:2338-2374, managed_scope.py:107-109: ruamel and MoA preset overrides.
# 0.22.6: v0.22.6 config_backend.py:329-336: non-file backends.
# 1.0.0: v1.0.0 config.py:2039-2051,2082-2120: promote user bare models and ignore-user-config.
# 1.0.1: v1.0.1 config.py:2039-2047: reset a non-mapping agent section before merging.
# 0.21.5: v2026.9.24 managed_scope.py:107-110: use the same fast safe parser as the user file.
_POLICIES = {
    release: _Policy(
        managed_models=i >= RELEASES.index('0.20.2'),
        provider_strings=i >= RELEASES.index('0.21.4'),
        fast_managed_yaml=i >= RELEASES.index('0.21.5'),
        ruamel=i >= RELEASES.index('0.21.6'),
        backend=i >= RELEASES.index('0.22.6'),
        preserve_user_model=i >= RELEASES.index('1.0.0'),
        agent_mapping=i >= RELEASES.index('1.0.1'),
    )
    for i, release in enumerate(RELEASES)
}


def _mapping(raw: bytes | None, policy: _Policy, *, managed: bool = False) -> dict:
    if raw is None:
        return {}
    try:
        text = raw.decode('utf-8-sig' if policy.ruamel else 'utf-8')
        if policy.ruamel:
            # hermes_yaml.py:22-38 at v0.21.6: stock safe constructor, rejecting duplicates.
            parser = YAML(typ='safe', pure=True)
            parser.version = (1, 1)
            value = parser.load(text)
        else:
            # Both loaders are SafeLoader variants; the C variant mirrors fast_safe_load.
            fast = not managed or policy.fast_managed_yaml
            loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader) if fast else yaml.SafeLoader
            value = yaml.load(text, Loader=loader)
    except (UnicodeError, ValueError, TypeError, RecursionError, yaml.YAMLError, YAMLError):
        return {}
    return value if isinstance(value, dict) else {}


# Copied from hermes-agent v2026.9.7 hermes_cli/config.py:1510-1525; changes: types and shorter comments.
def _deep_merge(base: dict, override: dict) -> dict:
    result = base.copy()
    for key, value in override.items():
        over_dict = isinstance(result.get(key), dict)
        if over_dict and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        elif not (over_dict and value is None):
            result[key] = value
    return result


# Copied from hermes-agent v1.0.2 hermes_cli/config_model_section.py:36-103; changes: omit warnings,
# inline provider coercion, and select pre-flattening/pre-coercion behavior by release.
def _model(config: dict, policy: _Policy) -> dict:
    model = config.get('model')
    section = model if isinstance(model, dict) else {}
    aliases = ('default', 'model', 'name')
    roots = ('provider', 'base_url', 'context_length')
    provider = section.get('provider')
    if not (
        any(config.get(k) for k in (*roots, 'api_base'))
        or any(section.get(k) for k in ('api_base', 'model', 'name'))
        or (policy.managed_models and any(isinstance(section.get(k), dict) for k in aliases))
        or (policy.provider_strings and provider is not None and not isinstance(provider, str))
    ):
        return config
    config = dict(config)
    model = dict(model) if isinstance(model, dict) else {'default': model} if model else {}
    config['model'] = model
    if policy.managed_models:
        for key in aliases:
            if isinstance(nested := model.get(key), dict):
                model[key] = str(nested.get('model') or nested.get('default') or '').strip()
                nested_provider = str(nested.get('provider') or '').strip()
                if nested_provider and str(model.get('provider') or '').strip() in ('', 'auto'):
                    model['provider'] = nested_provider
    for key in roots:
        if (value := config.pop(key, None)) and not model.get(key):
            model[key] = value
    if policy.provider_strings and model.get('provider') is not None:
        model['provider'] = str(model['provider']).strip()
    for alias in (config.pop('api_base', None), model.pop('api_base', None)):
        if alias and not model.get('base_url'):
            model['base_url'] = alias
    if not model.get('default') and (alias := model.get('model') or model.get('name')):
        model['default'] = alias
    if model.get('default'):
        model.pop('model', None)
        model.pop('name', None)
    return config


def _turns(user: dict, policy: _Policy) -> dict:
    # Copied from hermes-agent v1.0.2 hermes_cli/config.py:2027-2031; changes: select old handling too.
    if 'max_turns' in user or (policy.agent_mapping and 'agent' in user):
        raw = user.get('agent')
        if policy.agent_mapping:
            agent = raw if isinstance(raw, dict) else {}
        else:
            try:
                agent = dict(raw or {})
            except (TypeError, ValueError):
                return {}
        if 'max_turns' in user and agent.get('max_turns') is None:
            agent['max_turns'] = user.pop('max_turns')
        user['agent'] = agent
        user.pop('max_turns', None)
    return user


def _ref_name(body: str) -> str | None:
    body = body.strip()
    if body.startswith('env:'):
        return body[4:].strip() or None
    return None if _SOURCE.match(body) else body


# Copied from hermes-agent v1.0.2 hermes_cli/config.py:1357-1407; changes: explicit lookup and
# propagate an unknown string leaf rather than replacing it with a misleading literal.
def _render(value: str, pattern: re.Pattern, get: Callable[[re.Match], str | EnvUnknown]):
    parts = []
    offset = 0
    for match in pattern.finditer(value):
        part = get(match)
        if part is UNRESOLVED:
            return UNRESOLVED
        parts.extend((value[offset:match.start()], part))
        offset = match.end()
    parts.append(value[offset:])
    return ''.join(parts)


def _expand(value: Any, env: Env) -> Any:
    if isinstance(value, str):
        def substitute(match: re.Match):
            name = _ref_name(match[1])
            return match[0] if name is None else env.get(name, UNRESOLVED)
        return _render(value, _REF, substitute)
    if isinstance(value, dict):
        return {key: _expand(v, env) for key, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    return value


def _file_backend(policy: _Policy, env: Env) -> bool:
    # Copied from hermes-agent v0.22.6 hermes_cli/config_backend.py:329-336; changes: no backend imports.
    backend = env.get(_BACKEND, '')
    return not policy.backend or (isinstance(backend, str) and (backend.strip().lower() or 'file') == 'file')


def _user(target: str, raw: bytes | None, policy: _Policy) -> dict:
    user = _turns(_mapping(raw, policy), policy)
    config = _deep_merge(defaults(target), user)
    # Copied from hermes-agent v0.21.6 hermes_cli/moa_config.py:304-322; changes: both mappings are owned.
    if policy.ruamel and isinstance(presets := lookup(user, 'moa.presets'), dict):
        config['moa']['presets'] = presets
    if not policy.agent_mapping:
        # Pre-1.0.1 canonicalization used dict(value or {}), even without legacy root max_turns.
        config['agent'] = dict(config.get('agent') or {})
    return _model(config, policy)


def effective_config(target: str, user: bytes | None, managed: bytes | None, env: Env) -> dict | _Unavailable:
    """Return the effective config; an unsupported backend gives NOT_REPRODUCIBLE.

    Dicts merge, lists replace, and a null override does not replace a dict. Config interpolation
    is one pass over string values only. Hermes leaves missing variables literal; here each such
    string is UNRESOLVED. References Hermes does not interpret at all still remain literal.
    """
    policy = _POLICIES[target]
    if not _file_backend(policy, env):
        return NOT_REPRODUCIBLE
    if policy.preserve_user_model and env.get(_IGNORE) == '1':
        user = None
    config = _expand(_user(target, user, policy), env)
    overlay = _mapping(managed, policy, managed=True)
    if not overlay:
        return config
    if policy.managed_models:
        overlay = _model(overlay, policy)
        if isinstance(overlay.get('model'), str):
            overlay['model'] = {'default': overlay['model']}
    # v1.0.0 managed_scope.py:160-169: preserve a user's bare model when admin pins a sibling.
    model = config.get('model')
    if (policy.preserve_user_model and isinstance(overlay.get('model'), dict)
            and (isinstance(model, str) or model is UNRESOLVED)):
        config['model'] = {'default': model}
    return _deep_merge(config, _expand(overlay, env))


def lookup(mapping: Mapping | _Unavailable, dotted: str, default: Any = None) -> Any:
    """Follow literal dot-separated mapping keys, preserving unknown/unavailable ancestors."""
    for key in dotted.split('.'):
        if isinstance(mapping, _Unavailable | EnvUnknown):
            return mapping
        if not isinstance(mapping, Mapping) or key not in mapping:
            return default
        mapping = mapping[key]
    return mapping


def _leaves(mapping: dict, parent: str = ''):
    # Copied from hermes-agent v2026.8.3 hermes_cli/managed_scope.py:191-199; changes: yield names.
    for key, value in mapping.items():
        dotted = f'{parent}.{key}' if parent else str(key)
        if isinstance(value, dict) and value:
            yield from _leaves(value, dotted)
        else:
            yield dotted


def managed_keys(target: str, managed: bytes | None) -> frozenset[str]:
    """Return the raw read-only pin names of the file backend, not values or canonical aliases."""
    return frozenset(_leaves(_mapping(managed, _POLICIES[target], managed=True)))


def _home_file(home: HomeView, name: str) -> bytes | None:
    return home.read_bytes(name) if home.is_file(name) else None


def _config_names(raw: bytes | None, policy: _Policy, *, managed: bool) -> set[str]:
    def walk(value):
        if isinstance(value, str):
            yield from filter(None, map(_ref_name, _REF.findall(value)))
        elif isinstance(value, dict | list):
            for item in value.values() if isinstance(value, dict) else value:
                yield from walk(item)
    return set(walk(_mapping(raw, policy, managed=managed)))


Launch = Callable[[str], str | EnvUnknown | None]


def layered_process_environment(
    platform, names: Iterable[str], inherited: Callable[[str], str | EnvUnknown | None],
    layers: Iterable[Callable[[Mapping[str, str | EnvUnknown]], Iterable[tuple[str, str | EnvUnknown]]]],
) -> dict[str, str | EnvUnknown]:
    """The target process environment after its dotenv layers, under the Windows key-case rule.

    The ONE place that rule lives here (the coordinator may swap it for the shared helper):
    - the snapshot a dotenv layer expands against holds each key only in its STORED spelling
      (Windows CPython stores and looks up upper-case keys, Lib/os.py:769-782; POSIX keeps the
      name as written), and the layer's own `${NAME}` lookup in it is exact-key (v1.0.2
      env_loader.py:422-425, dotenv_parser.py:79-102): `${mux}` does not see an inherited `MUX`;
    - `inherited` (the process environment before any layer) is asked with the stored key;
    - each layer's `(name, value)` pairs are published in order under the stored key, so a later
      spelling of the same Windows name replaces an earlier one (env_loader.py:634-651);
    - only the finished result answers every spelling in `names` the way `os.environ` lookup
      does (case-insensitively on Windows); those aliases never reach a layer's snapshot.
    """
    stored = str.upper if platform.fold_env_keys else _as_written
    env: dict[str, str | EnvUnknown] = {}
    for key in sorted({stored(name) for name in names}):
        value = inherited(key)
        if value is not None:
            env[key] = value
    for layer in layers:
        for name, value in list(layer(dict(env))):
            env[stored(name)] = value
    for name in names:
        if stored(name) in env:
            env[name] = env[stored(name)]
    return env


# The switches the releases read from the process environment themselves.
_SWITCHES = frozenset({
    _BACKEND, _IGNORE, 'HERMES_HOME', 'HERMES_MANAGED_DIR', 'HERMES_TIMEZONE', 'HERMES_MANAGED',
    'HERMES_SQLITE_JOURNAL_MODE', 'HERMES_SQLITE_WAL', 'HERMES_INSTALL_STATE_DIR',
})


def _as_written(key: str) -> str:
    return key


def _environment(
    target: str, home: HomeView, machine: Machine, user: bytes | None, managed: bytes | None,
    launch: Launch | None = None, wanted: Iterable[str] = (),
) -> dict[str, str | EnvUnknown]:
    policy = _POLICIES[target]
    local = _home_file(home, '.env') or b''
    admin = machine.managed_file('.env') or b''
    names = {_BACKEND, _IGNORE, *wanted, *_config_names(user, policy, managed=False),
             *_config_names(managed, policy, managed=True)}
    for layer in (local, admin):
        for binding in envfile.bindings(layer, target):
            names.add(binding.name)
            names.update(_DOTENV_NAME.findall(binding.raw or ''))

    fold = str.upper if machine.platform.fold_env_keys else _as_written
    asked = {fold(name) for name in wanted if fold(name).startswith('HERMES_')}

    def inherited(key: str) -> str | EnvUnknown | None:
        # The initial process environment, before any dotenv layer is evaluated (v1.0.2
        # env_loader.py:621-640 resolves each layer against it). Without a declared launch
        # environment, only the release's own HERMES_* switches and the names the caller reads
        # itself come from the Machine. Any other HERMES_* name set in the upgrade tool's own
        # environment is unknown (owner ruling L2-9): Hermes may run with another environment.
        if launch is not None:
            return launch(key)
        value = machine.hermes_env(key) if key.startswith('HERMES_') else None
        return value if value is None or key in _SWITCHES or key in asked else UNRESOLVED

    def layer(data: bytes):
        # The home's dotenv overrides the process; the administrator's layer overrides both.
        def publish(snapshot):
            values = {b.name: b.resolved for b in envfile.bindings(data, target, snapshot)
                      if b.resolved is not None or not policy.agent_mapping}
            for key, value in values.items():
                if value is None:
                    continue
                if isinstance(value, str) and key.endswith(('_API_KEY', '_TOKEN', '_SECRET', '_KEY')):
                    # v1.0.2 env_loader.py:384-388, v2026.8.3 env_loader.py:298-319.
                    value = value.encode('ascii', errors='ignore').decode('ascii')
                yield key, value
        return publish

    return layered_process_environment(machine.platform, names, inherited, (layer(local), layer(admin)))


def build_environment(
    target: str, home: HomeView, machine: Machine, *,
    launch: Launch | None = None, wanted: Iterable[str] = (),
) -> dict[str, str | EnvUnknown]:
    """Read this home's .env (not its parent's), approved machine switches and the admin .env.

    No launch/profile state, project dotenv, or secret source is inferred. Values from the
    administrator's scope are for decisions only, never for persistence, logging, or reporting.
    Use the original managed/config inputs with this environment; or call read_home directly.

    `launch`, when given, is the declared launch environment of the target's process: for every
    name (not only `HERMES_*`) it gives the initial value (None: absent), which both dotenv layers
    interpolate against and override, exactly like an inherited process variable. It replaces
    `machine.hermes_env`. `wanted` adds names the caller reads besides those the inputs reference.
    """
    return _environment(target, home, machine, _home_file(home, _CONFIG), machine.managed_file(_CONFIG),
                        launch, wanted)


def read_home(target: str, home: HomeView, machine: Machine) -> dict | _Unavailable:
    """Read effective settings using the staged view and the injected machine boundary."""
    user, managed = _home_file(home, _CONFIG), machine.managed_file(_CONFIG)
    return effective_config(target, user, managed, _environment(target, home, machine, user, managed))


def user_config(target: str, user: bytes | None, managed: bytes | None, env: Env) -> dict | _Unavailable:
    """The no-defaults reader: user config -> ``${VAR}`` expansion -> managed overlay -> model-key
    canonicalization, with NO default merge (and so none of the default-merge coercions such as the
    ``agent`` section's): a key absent from both layers stays absent, and an unrelated malformed
    section is never touched. A string stays a string after expansion (an unset variable gives
    UNRESOLVED, as everywhere in this module), never a bool.
    Copied from hermes-agent v0.22.0 hermes_cli/config_effective.py:33-36,52-56 (``_effective``,
    ``load_user_config_effective``); changes: fresh process (no last-known-good copy, no cache).
    """
    policy = _POLICIES[target]
    if not _file_backend(policy, env):
        return NOT_REPRODUCIBLE
    config = _expand(_mapping(user, policy), env)
    overlay = _expand(_mapping(managed, policy, managed=True), env)
    return _model(_deep_merge(config, overlay) if overlay else config, policy)


def read_home_user(target: str, home: HomeView, machine: Machine) -> dict | _Unavailable:
    """``user_config`` of the staged view with the injected machine boundary."""
    user, managed = _home_file(home, _CONFIG), machine.managed_file(_CONFIG)
    return user_config(target, user, managed, _environment(target, home, machine, user, managed))
