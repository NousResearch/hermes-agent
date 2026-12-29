"""The user ``config.yaml`` with the managed overlay, for readers that need a key or two.

Imports neither ``hermes_cli.config`` nor ``gateway.config``: the default-plugins check on every Desktop
launch reads one policy key through here, and those two cost it more than the rest of its work.
"""
from __future__ import annotations

from pathlib import Path

from hermes_cli import config_backend, managed_scope
from hermes_cli.config_env_refs import expand_config_refs


def read_yaml_layers(home: Path, *, strict_managed: bool = False, local_file: bool = False) -> dict:
    """User ``config.yaml`` with the managed overlay applied — the YAML the gateway loader sees.

    Raises on a malformed user file (the loader then falls back to env + gateway.json WITHOUT the
    managed layer). An ABSENT user file is an empty layer, not a reason to skip the administrator's
    values: a fleet host with no ``config.yaml`` must still honor them. Any pre-activation predicate
    (``gateway.relay.relay_explicitly_disabled``) reads through here so it cannot disagree with
    ``load_gateway_config()`` on which files count. *strict_managed* raises instead of silently
    dropping an unreadable or malformed managed layer. *local_file* reads the file on disk instead of
    the selected config backend, whose client may lock or refresh credentials in *home*.
    """
    config_path = Path(home) / "config.yaml"
    yaml_cfg: dict = {}
    if local_file:
        backend, base = config_backend.local_file_layer(config_path)
        if backend.exists(base):
            yaml_cfg = backend.read_user_doc(base) or {}
    elif config_backend.config_exists(config_path):
        # The parse is shared and re-read only when the file changes; the expansion below builds the
        # caller's own copy of it.
        yaml_cfg = config_backend.read_config_doc_readonly(config_path) or {}

    # ${VAR} / ${env:VAR} expansion — the same primitive the CLI loader applies, so platform
    # adapter settings (webhook secret, api_server key, teams credentials) arrive resolved
    # instead of as literal refs. User layer first: the managed overlay is expanded by
    # apply_managed_overlay itself and must not be re-resolved (config_effective._effective order).
    yaml_cfg = expand_config_refs(yaml_cfg)

    # Managed scope: overlay administrator-pinned values (this loader bypasses
    # hermes_cli.config.load_config, so managed quick_commands / stt would otherwise be ignored).
    return managed_scope.apply_managed_overlay(yaml_cfg, strict=strict_managed)
