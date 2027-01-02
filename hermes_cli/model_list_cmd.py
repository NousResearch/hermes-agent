"""``hermes model --list``: print a provider's model catalog without the interactive picker.

The picker needs a TTY, so scripts, CI and remote shells had no way to ask which model ids a
provider serves. This reads the same catalogs the picker shows.
"""

from __future__ import annotations

from dataclasses import replace
import json
import sys
from typing import Any

from hermes_cli.config import load_config
from hermes_cli.inventory import build_models_payload, load_picker_context
from hermes_cli.models import clear_provider_models_cache, normalize_provider, provider_label, provider_model_ids
from hermes_cli.models_catalog_static import listed_canonical_providers
from hermes_cli.runtime_provider import resolve_requested_provider
from hermes_cli.runtime_provider_custom import (
    _get_named_custom_provider, is_routable_provider, named_custom_provider_config_path,
)


def _resolve_provider(requested: str | None) -> str:
    """``--provider``, else the configured one, with ``auto`` resolved ("auto" when nothing is configured)."""
    from hermes_cli.auth import AuthError, resolve_provider

    provider = resolve_requested_provider(requested)
    if provider != "auto":
        return provider
    try:
        return resolve_provider("auto")
    except AuthError:
        return "auto"


def _endpoint_row(provider: str, refresh: bool) -> dict[str, Any] | None:
    """The picker's row for a saved endpoint. Only that endpoint is contacted, on a refresh too."""
    if refresh and (entry := _get_named_custom_provider(provider, resolve_credentials=False)):
        clear_provider_models_cache(f"custom:{entry['base_url'].rstrip('/').lower()}")
    ctx = replace(load_picker_context(), current_provider=provider, current_model="", current_base_url="")
    rows = build_models_payload(ctx, probe_custom_providers=False, probe_current_custom_provider=True,
                                non_blocking_catalogs=True)["providers"]
    return next((row for row in rows if row.get("is_user_defined") and row.get("is_current")), None)


def run_model_list(args) -> int:
    """Print the catalog; JSON on stdout with ``--json``. Errors go to stderr with exit 1."""
    provider = _resolve_provider(getattr(args, "provider", None))
    if provider == "auto":
        print("No provider is configured. Run `hermes model` or pass --provider <id>.", file=sys.stderr)
        return 1

    config = load_config()

    def identity(name: str) -> Any:
        return named_custom_provider_config_path(name, config) or normalize_provider(name)

    refresh = bool(getattr(args, "refresh", False))
    wanted = identity(provider)
    if isinstance(wanted, tuple):  # a saved endpoint (``providers:`` / ``custom_providers:``)
        row = _endpoint_row(provider, refresh) or {}
        label, models = str(row.get("name") or provider), list(row.get("models") or [])
    else:
        # The name as typed: ``ollama`` has its own lookup, which its canonical id ``custom`` skips.
        label = "Ollama" if provider == "ollama" else provider_label(provider)
        models = provider_model_ids(provider, force_refresh=refresh)
        if not models and wanted != "custom" and not is_routable_provider(provider):
            known = ", ".join(sorted(p.slug for p in listed_canonical_providers()))
            print(f"Unknown provider '{provider}'. Known: {known}", file=sys.stderr)
            return 1

    # The saved default is this provider's only when the configured provider is the one listed. An unset provider
    # is not detected for this: that can contact a server the user did not ask about.
    model_cfg = config.get("model")
    saved = (model_cfg.get("default") or model_cfg.get("name")) if isinstance(model_cfg, dict) else model_cfg
    listed_own = not getattr(args, "provider", None) or identity(resolve_requested_provider(None)) == wanted
    current = str(saved or "").strip() if listed_own else ""

    if getattr(args, "json", False):
        print(json.dumps({"schema_version": 1, "provider": provider, "current": current or None, "models": models}))
        return 0
    if not models:
        print(f"No models found for {label} ({provider}).", file=sys.stderr)
        return 1
    print(f"{label} ({provider}): {len(models)} models")
    for model_id in models:
        print(f"  {'*' if model_id == current else ' '} {model_id}")
    return 0
