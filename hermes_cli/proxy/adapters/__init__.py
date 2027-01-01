"""Upstream adapter registry for the local proxy server (see :class:`UpstreamAdapter`)."""

from typing import Dict, Type

from hermes_cli.proxy.adapters.base import UpstreamAdapter
from hermes_cli.proxy.adapters.nous_portal import NousPortalAdapter
from hermes_cli.proxy.adapters.opencode_go import OpenCodeGoAdapter
from hermes_cli.proxy.adapters.xai import XAIGrokAdapter

# Keyed by the ``hermes proxy start --provider <name>`` value.
ADAPTERS: dict[str, type[UpstreamAdapter]] = {
    "nous": NousPortalAdapter,
    "opencode-go": OpenCodeGoAdapter,
    "xai": XAIGrokAdapter,
}


def get_adapter(name: str) -> UpstreamAdapter:
    """Instantiate an adapter by provider name (or provider alias, e.g. ``go``, ``grok``)."""
    key = (name or "").strip().lower()
    if key not in ADAPTERS:
        from hermes_cli.providers import normalize_provider

        key = normalize_provider(key) or key
    if key not in ADAPTERS:
        available = ", ".join(sorted(ADAPTERS)) or "(none)"
        raise ValueError(f"Unknown proxy upstream provider: {name!r}. Available: {available}")
    return ADAPTERS[key]()


__all__ = ["ADAPTERS", "UpstreamAdapter", "get_adapter"]
