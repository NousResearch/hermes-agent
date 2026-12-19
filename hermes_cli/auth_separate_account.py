"""A provider spelling that names a separate account: the saved key its route may take (``credential_route``)."""

from __future__ import annotations

from functools import partial
from typing import Any

from hermes_cli import auth as _auth
from hermes_cli import config as _config
from hermes_cli import secret_snapshot as _secret_snapshot


def separate_account_saved_key(provider_id: str, key_env: str, pconfig: Any) -> tuple[str, str]:
    """``(key, source)`` of the provider's saved key for a separate account: the ``model.key_env`` pointer
    its route carries (``key_env``), then the registry's env vars. Never the profile's own key resolver or
    pool, which hold the profile's account, and for a profile with ambient logins only an independent
    pointer. Key-only: no endpoint is resolved for it, so no profile endpoint hook is handed the key."""
    profile = _auth._credential_profile(provider_id)
    if profile is not None and profile.ambient_credentials:  # its logins hold its own account
        return _independent_pointer_key(provider_id, key_env, (*profile.env_vars, *pconfig.api_key_env_vars))
    # A provably malformed key (prefix mismatch) never shadows the next source (#93593). Each name is read once.
    for env_var in dict.fromkeys(filter(None, (key_env, *pconfig.api_key_env_vars))):
        if val := _auth._usable_declared_secret(provider_id, _config.get_env_value_prefer_dotenv(env_var), env_var):
            return val, env_var
    return "", ""


def _independent_pointer_key(provider_id: str, key_env: str, login_envs: tuple[str, ...]) -> tuple[str, str]:
    """``(key, key_env)`` from a ``model.key_env`` pointer that names none of the profile's logins
    (``login_envs``: the registry can list fewer names than the plugin's login flow) and whose value
    copies none of theirs; else ``("", "")``. Every name is read once (the profile's secrets, then the
    process env) into one mapping the comparison uses, the pointer last. A profile with ambient logins
    (Copilot reads ``GH_TOKEN``) holds its own account in them, so they never stand in for an alias that
    names another account."""
    if not key_env or key_env in login_envs:
        return "", ""
    _config.load_env()  # the redaction policy get_env_value_prefer_dotenv applies
    read = partial(_secret_snapshot.prefer_profile_value, values=_secret_snapshot.current_profile_secret_snapshot().values,
                   fallback=_config._scoped_environ_get)
    values = {name: (read(name) or "").strip() for name in dict.fromkeys((*login_envs, key_env))}  # each name once
    val = _auth._usable_declared_secret(provider_id, values.pop(key_env), key_env)
    return (val, key_env) if val and val not in values.values() else ("", "")
