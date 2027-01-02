"""Regression tests for the unified terminal config -> env bridge.

All entrypoints (CLI, TUI, gateway, dashboard, ``terminal_tool``, ``hermes config set``,
and ``terminal_scope``) must share the single canonical ``TERMINAL_CONFIG_ENV_MAP`` and
``resolve_terminal_env`` / ``apply_terminal_env`` in ``hermes_cli/terminal_env.py`` — no
surface may drift on keys or precedence.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch


def _probe_surface(bridge_fn, keys: set[str]) -> dict[str, str]:
    """Drive *bridge_fn(mapping)* with one probe key at a time and record written ``TERMINAL_*`` vars."""
    probe = "/hermes-bridge-probe"  # absolute so cwd placeholder skip never fires
    bridged: dict[str, str] = {}
    with patch.dict(os.environ):
        for key in sorted(keys):
            for var in [v for v in os.environ if v.startswith("TERMINAL_")]:
                del os.environ[var]
            # The Kubernetes blob belongs only to its selected backend.
            if key == "kubernetes":
                os.environ["TERMINAL_ENV"] = "kubernetes"
            bridge_fn({key: probe})
            written = [
                v for v, val in os.environ.items()
                if v.startswith("TERMINAL_") and v != "TERMINAL_DOCKER_IMAGE_PINNED" and val == probe
            ]
            if written:
                (bridged[key],) = written
    return bridged


def test_cli_gateway_scope_and_config_set_share_canonical_terminal_map():
    """CLI, gateway, terminal_scope, and config-set must bridge the exact same canonical keys."""
    from gateway.run import _bridge_config_to_env
    from hermes_cli import terminal_env
    from hermes_cli.cli_config_load import _mirror_config_to_env
    from terminal_backends.terminal_scope import _apply_terminal_mapping

    canonical = dict(terminal_env.TERMINAL_CONFIG_ENV_MAP)
    assert "sudo_password" not in canonical, "SUDO_PASSWORD is a secret and must not live in TERMINAL_CONFIG_ENV_MAP"
    assert "env_type" not in canonical, "env_type is a legacy alias normalized in code, not a duplicate map entry"

    keys = set(canonical)

    # 1. Gateway bridge (_bridge_config_to_env)
    gw_map = _probe_surface(lambda mapping: _bridge_config_to_env({"terminal": mapping}), keys)
    assert gw_map == canonical

    # 2. Classic CLI bridge (_mirror_config_to_env) — hide gateway.run from sys.modules so the real
    # CLI non-gateway branch runs, using non-local backend so cwd isn't overwritten by os.getcwd().
    def _cli_probe(mapping: dict[str, str]) -> None:
        backend = "kubernetes" if "kubernetes" in mapping else "docker"
        cfg = {"terminal": {"backend": backend, **mapping}}
        user = {"terminal": {"backend": backend, **mapping}} if "backend" not in mapping else {"terminal": dict(mapping)}
        _mirror_config_to_env(cfg, user, True)

    saved_gw = sys.modules.pop("gateway.run", None)
    try:
        cli_map = _probe_surface(_cli_probe, keys)
    finally:
        if saved_gw is not None:
            sys.modules["gateway.run"] = saved_gw
    assert cli_map == canonical

    # 3. Multiplex terminal_scope (_apply_terminal_mapping)
    scope_map: dict[str, str] = {}
    for key in sorted(keys):
        scope: dict[str, str] = {}
        _apply_terminal_mapping(scope, {key: "/hermes-bridge-probe"})
        written = [v for v, val in scope.items() if val == "/hermes-bridge-probe"]
        assert len(written) == 1, f"terminal_scope missed {key!r}"
        scope_map[key] = written[0]
    assert scope_map == canonical

    # 4. `hermes config set terminal.<key>` lookup
    for key, expected_var in canonical.items():
        assert terminal_env.terminal_config_env_var_for_key(f"terminal.{key}") == expected_var
    assert terminal_env.terminal_config_env_var_for_key("terminal.env_type") is None
    assert terminal_env.terminal_config_env_var_for_key("terminal.sudo_password") is None
