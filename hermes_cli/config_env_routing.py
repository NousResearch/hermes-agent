"""Which ``hermes config`` keys live in ``.env`` instead of ``config.yaml``, and their lifecycle.

Platform setting keys such as ``FEISHU_HOME_CHANNEL`` had two writers: the platform setup flows and
``/sethome`` persist them to ``.env`` through ``save_env_value``, while ``hermes config set`` only
routed credential-shaped names there and wrote every other bare name to the top level of
``config.yaml``. The gateway bridges top-level scalars into the environment only when ``.env`` lacks
the name and one-shot CLI readers never bridge, so the two copies diverged silently (#111848).

The routing rule is the key's SHAPE, not a registry: a bare ``UPPER_SNAKE`` name is an environment
setting and goes to ``.env`` — the file every runtime reader (``os.getenv``, the gateway's
``platform_gate_env``) resolves against — whether or not Hermes enumerates it anywhere. Roughly 290
of the ~700 documented variables (``TELEGRAM_GROUP_ALLOWED_USERS``, ``HERMES_TIMEZONE``, ...) are
read straight from the environment without being registered in ``OPTIONAL_ENV_VARS``, so a registry
check alone kept landing them in ``config.yaml``. Provider credentials keep their own rotation
lifecycle in ``hermes_cli.credential_lifecycle``.
"""

import re
import sys
from pathlib import Path
from typing import Optional

from hermes_constants import hermes_home_key

# Environment-variable shape: what every shell and ``os.getenv`` caller treats as a variable name.
# Case-sensitive on purpose: a lowercase bare name (``my_flag``) stays a config.yaml top-level key.
_ENV_SHAPE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

# Env names the platform plugins loaded in this process declare (``requires_env`` / ``optional_env``),
# per profile home: ``reload_env`` drops a removed ``.env`` line for the reloading profile's names, as
# for core's own, including a plugin installed after ``hermes_cli.config`` read the manifests on disk
# at import (an in-process install). Another profile's plugin names are not this profile's to drop.
_LOADED_PLUGIN_ENV: dict[str, set[str]] = {}


def note_loaded_plugin_env(manifest) -> None:
    """Record a loading platform plugin's declared env names for the profile loading it."""
    names = _LOADED_PLUGIN_ENV.setdefault(hermes_home_key(), set())
    for entry in (*manifest.requires_env, *manifest.optional_env):
        name = entry.get("name") if isinstance(entry, dict) else entry
        if isinstance(name, str) and name:
            names.add(name)


def loaded_plugin_env() -> frozenset[str]:
    """Env names the active profile's loaded platform plugins declare."""
    return frozenset(_LOADED_PLUGIN_ENV.get(hermes_home_key(), ()))


def is_registered_env_name(name: str) -> bool:
    """True when Hermes itself enumerates ``name``: ``OPTIONAL_ENV_VARS`` / ``_EXTRA_ENV_KEYS``, or a
    self-configuring platform suffix so plugin adapters nobody listed (``IRC_HOME_CHANNEL``) count."""
    from hermes_cli.config import _EXTRA_ENV_KEYS, OPTIONAL_ENV_VARS
    from hermes_cli.setup_hidden_env import is_setup_hidden_env

    return name in OPTIONAL_ENV_VARS or name in _EXTRA_ENV_KEYS or is_setup_hidden_env(name)


def is_env_owned_elsewhere(name: str, plugin_dir: Path | None) -> bool:
    """True when core, or a platform or provider plugin outside ``plugin_dir``, reads ``name``. A platform
    setting known only by its suffix (``TELEGRAM_REQUIRE_MENTION``) goes with its prefix's owner."""
    import providers
    from hermes_cli.auth import BUILTIN_PROVIDER_IDS, PROVIDER_REGISTRY
    from hermes_cli.config import (
        _EXTRA_ENV_KEYS, _platform_manifest_env_entries, _platform_manifest_paths, core_declared_env_names)
    from hermes_cli.setup_hidden_env import is_setup_hidden_env
    from pm.plugin_declarations import read_native_manifest

    name = name.strip().upper()
    own = plugin_dir.resolve() if plugin_dir else None
    names = set(core_declared_env_names() | _EXTRA_ENV_KEYS)
    for _dir, path, must_say_platform, _stat in _platform_manifest_paths():
        if path is None or path.parent.resolve() == own:
            continue
        try:
            manifest = read_native_manifest(path)
        except ValueError:  # its adapter cannot load, so it reads nothing
            continue
        if not must_say_platform or manifest.get("kind") == "platform":
            names.update(entry[0].upper() for entry in _platform_manifest_env_entries(manifest))
    providers.list_providers()  # finish discovery, so the registries below are complete
    layer = providers._home_layer()
    others = [p for key, p in layer.registry.items()
              if own is None or (pkg := layer.packages.get(layer.owner.get(key, ""))) is None
              or not pkg.resolve().is_relative_to(own)]
    names.update(var.upper() for p in (*providers._REGISTRY.values(), *others)
                 for var in (*p.env_vars, *p.secret_env_vars))
    names.update(var.upper() for key in BUILTIN_PROVIDER_IDS for var in dict.__getitem__(PROVIDER_REGISTRY, key).api_key_env_vars)
    prefix = name.split("_", 1)[0] + "_"
    return name in names or (is_setup_hidden_env(name) and any(other.startswith(prefix) for other in names))


def is_env_setting_key(key: str) -> bool:
    """True for a bare (undotted) key ``hermes config`` stores in ``.env``: any ``UPPER_SNAKE`` name,
    plus registered names typed in any case (``discord_home_channel``)."""
    if "." in key:
        return False
    return bool(_ENV_SHAPE_RE.match(key)) or is_registered_env_name(key.upper())


def _drop_config_yaml_copies(key: str) -> bool:
    """Remove same-named top-level ``config.yaml`` copies (as typed and upper-cased) so the ``.env``
    value is the only one the gateway bridge and CLI readers can disagree about."""
    from hermes_cli.config import _write_user_config, get_config_path, user_config_edit

    config_path = get_config_path()
    with user_config_edit(config_path) as user_config:
        stale = [name for name in {key, key.upper()} if name in user_config]
        for name in stale:
            del user_config[name]
        if stale:
            _write_user_config(config_path, user_config)
    return bool(stale)


def save_env_setting(key: str, value: str) -> None:
    from hermes_cli.config import require_env_writable, save_env_value

    require_env_writable(key.upper(), "set")
    save_env_value(key.upper(), value)
    _drop_config_yaml_copies(key)


def remove_env_setting(key: str) -> bool:
    """Remove the ``.env`` entry and any stale ``config.yaml`` copy; False when neither existed."""
    from hermes_cli.config import remove_env_value, require_env_writable

    require_env_writable(key.upper(), "remove")
    removed = remove_env_value(key.upper())
    return _drop_config_yaml_copies(key) or removed


def read_env_setting(key: str) -> Optional[str]:
    """Resolve like the gateway does: ``.env`` first, then a not-yet-converged top-level
    ``config.yaml`` copy under the name as typed, which is reported as stale on stderr."""
    from hermes_cli.config import get_env_value, read_raw_config_readonly

    value = get_env_value(key.upper())
    if value is None:
        value = read_raw_config_readonly().get(key)
        if value is not None:
            print(f"  (note: {key} is a stale top-level config.yaml copy; `hermes config set {key} <value>` "
                  f"moves it to .env, `hermes config unset {key}` removes it)", file=sys.stderr)
    return value
