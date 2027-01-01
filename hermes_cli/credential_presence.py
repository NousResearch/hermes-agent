"""Pool-aware "is this credential set?" answers for the diagnostic surfaces.

``hermes status`` and ``hermes debug`` decide a provider's key row from its env var. A key added
with ``hermes auth add`` or an OAuth login lives in the auth.json credential pool instead, and
runtime resolution reads it from there, so an env-only check reports a working provider as
"not set". These helpers map a row's env var to the pool that holds the same credential.
"""

from __future__ import annotations

import logging
from typing import Iterable

logger = logging.getLogger(__name__)

# Env vars whose provider is not declared in PROVIDER_REGISTRY by that var but whose credential
# the pool holds under this id (OpenRouter's flow synthesizes its pconfig; Nous logs in by OAuth).
_POOL_FOR_UNDECLARED_ENV = {"OPENROUTER_API_KEY": "openrouter", "NOUS_API_KEY": "nous"}


def pool_provider_for_env(env_var: str) -> str:
    """Pool id that stores the credential ``env_var`` names, or ``""`` for a non-provider key."""
    if env_var in _POOL_FOR_UNDECLARED_ENV:
        return _POOL_FOR_UNDECLARED_ENV[env_var]
    from hermes_cli.auth import PROVIDER_REGISTRY

    # Registry order lists the canonical id before its aliases (gemini before google).
    return next((pid for pid, cfg in PROVIDER_REGISTRY.items() if env_var in cfg.api_key_env_vars), "")


def _entry_has_secret(entry) -> bool:
    # A persisted ``env:VAR`` reference outlives the variable with no secret in it; a row in an
    # exhaustion cooldown still holds its key, so it counts.
    return any(isinstance(token, str) and token.strip() for token in (entry.access_token, entry.agent_key))


def pool_holds_credential_for(env_vars: str | Iterable[str]) -> bool:
    """True when the credential pool has an entry for the provider behind any of ``env_vars``."""
    from agent.credential_pool import load_pool

    names = (env_vars,) if isinstance(env_vars, str) else tuple(env_vars)
    pool_ids = dict.fromkeys(pid for pid in map(pool_provider_for_env, names) if pid)
    try:
        return any(_entry_has_secret(entry) for pid in pool_ids for entry in load_pool(pid).candidates())
    except Exception:  # an unreadable auth.json must not crash a diagnostic report
        logger.warning("credential pool unreadable; reporting env-only key status", exc_info=True)
        return False
