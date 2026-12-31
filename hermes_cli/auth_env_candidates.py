"""Auto-detect-eligible env-key candidates for the provider resolver.

``hermes_cli.auth._env_key_auto_detected`` takes the FIRST candidate; the retry-time ambiguity
hint (#30797) enumerates ALL of them. Both read this one iteration, so an alias or an
ineligible credential can never appear in the one and be missing from the other."""

from __future__ import annotations

from typing import Callable, Iterator


def _env_key_candidates(scoped_key_env: Callable[[str], str]) -> Iterator[tuple[str, str]]:
    """``(provider_id, env_var)`` for every auto-detect-eligible api_key provider with a usable
    key, in the resolver's own order (canonical registry rows, ambient-credential providers
    excluded). Generator: the resolver stops at the first, diagnostics enumerate all."""
    from providers import list_providers
    from hermes_cli.auth import _NO_AUTO_DETECT_PROVIDERS, _canonical_registry_rows, has_usable_secret

    ambient = {p.name for p in list_providers() if p.ambient_credentials}  # never per-pid lookups: a miss walks the ladder
    for pid, pconfig in _canonical_registry_rows():
        if pconfig.auth_type != "api_key" or pid in _NO_AUTO_DETECT_PROVIDERS or pid in ambient:
            continue
        for env_var in pconfig.api_key_env_vars:
            if has_usable_secret(scoped_key_env(env_var)):
                yield pid, env_var


def env_key_provider_candidates() -> list:
    """``(provider_id, env_var, value)`` for every auto-detect-eligible api_key provider that
    currently holds a usable key (same iteration as ``_env_key_auto_detected``). A diagnostic that
    names the configured alternatives uses this instead of re-scanning the registry; the resolved
    ROUTE itself still comes from the agent's own provenance, never from this list (#30797)."""
    from hermes_cli.auth import _scoped_key_env_reader

    read = _scoped_key_env_reader()
    return [(pid, env_var, read(env_var)) for pid, env_var in _env_key_candidates(read)]
