"""``hermes auth remove`` across the default profile and named profiles.

A named profile with no credential of its own for a provider reads the default profile's. A removal
must hold on both sides of that read, or "Removed" is printed for a credential the next load uses again.
"""
from __future__ import annotations

from typing import Any

# Logins another tool keeps for the whole computer (Claude Code, GitHub CLI, Qwen CLI): every profile
# reads the same file, so removing one in the default profile holds in named profiles too. Keys are
# deliberately not here: a profile with its own key keeps it whatever the default profile removed.
MACHINE_LOGIN_SOURCES = frozenset({"claude_code", "gh_cli", "qwen-cli"})
# The pool source each ``providers.<id>`` login is seeded as; a provider not listed is always borrowed.
_STATE_SOURCE = {"nous": "device_code", "openai-codex": "device_code", "xai-oauth": "device_code",
                 "minimax-oauth": "oauth"}


def _listed(store: dict[str, Any], provider_id: str) -> frozenset[str]:
    section = store.get("suppressed_sources")
    listed = section.get(provider_id) if isinstance(section, dict) else None
    return frozenset(map(str, listed)) if isinstance(listed, (list, dict)) else frozenset()


def in_force(profile_store: dict[str, Any], root_store: dict[str, Any], provider_id: str) -> frozenset[str]:
    """The sources removed for *provider_id* here: this profile's own, plus machine-wide logins the
    default profile removed (``root_store`` is ``{}`` when this is the default profile)."""
    return _listed(profile_store, provider_id) | (_listed(root_store, provider_id) & MACHINE_LOGIN_SOURCES)


def borrowable_rows(profile_store: dict[str, Any], provider_id: str, root_rows: list[Any]) -> list[Any]:
    """The default profile's pool rows minus the sources this profile removed."""
    removed = _listed(profile_store, provider_id)
    return [row for row in root_rows
            if not (isinstance(row, dict) and isinstance(row.get("source"), str) and row["source"] in removed)]


def may_borrow_state(profile_store: dict[str, Any], provider_id: str) -> bool:
    """False once this profile removed the login that ``providers.<provider_id>`` holds."""
    return _STATE_SOURCE.get(provider_id) not in _listed(profile_store, provider_id)


def borrowable_store(profile_store: dict[str, Any], root_store: dict[str, Any], provider_id: str) -> dict[str, Any]:
    """*root_store* cut down to what this profile may still read of *provider_id*, for a reader that
    takes a whole store. It carries the profile's markers, so a nested read-through honours them too."""
    pool = root_store.get("credential_pool")
    rows = pool.get(provider_id) if isinstance(pool, dict) else None
    return {
        "providers": root_store.get("providers") if may_borrow_state(profile_store, provider_id) else {},
        "credential_pool": {provider_id: borrowable_rows(profile_store, provider_id, rows if isinstance(rows, list) else [])},
        "suppressed_sources": profile_store.get("suppressed_sources"),
    }
