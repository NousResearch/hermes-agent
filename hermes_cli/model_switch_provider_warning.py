"""The notice for a ``/model`` switch without ``--provider`` that moved the session to another provider."""

from __future__ import annotations

from typing import Optional

from hermes_cli.providers import custom_provider_slug, normalize_provider, resolve_provider_full


def _resolved_provider(name: str, user_providers: Optional[dict], custom_providers: Optional[list]):
    return resolve_provider_full(name, user_providers, custom_providers) if name else None


def _canonical_provider(name: str, user_providers: Optional[dict], custom_providers: Optional[list]) -> str:
    pdef = _resolved_provider(name, user_providers, custom_providers)
    return pdef.id if pdef is not None else normalize_provider(name or "")


def _provider_identity(name: str, user_providers: Optional[dict], custom_providers: Optional[list]) -> str:
    pdef = _resolved_provider(name, user_providers, custom_providers)
    if pdef is None:
        return normalize_provider(name or "")
    # ``providers.<key>`` resolves from its bare key while the selected route is persisted as
    # ``custom:<key>``. Both spellings name the same configured endpoint and compare as one identity;
    # warning copy still uses the established canonical display id.
    return custom_provider_slug(pdef.name, pdef.id) if pdef.source == "user-config" else pdef.id


def implicit_provider_change_warning(
    previous: str, target: str, user_providers: Optional[dict] = None, custom_providers: Optional[list] = None,
) -> str:
    """Warning for an implicit switch whose canonical provider changed, else ``""``.

    Aliases compare and display by their canonical id (``claude`` is ``anthropic``); the caller keeps
    its own routing values."""
    previous_id = _canonical_provider(previous, user_providers, custom_providers)
    target_id = _canonical_provider(target, user_providers, custom_providers)
    if _provider_identity(previous, user_providers, custom_providers) == _provider_identity(
        target, user_providers, custom_providers
    ):
        return ""
    return (
        f"PROVIDER AUTOMATICALLY CHANGED: {previous_id} -> {target_id}. No --provider argument was supplied. "
        "This change may incur additional costs. Specify --provider explicitly to choose your provider.")
