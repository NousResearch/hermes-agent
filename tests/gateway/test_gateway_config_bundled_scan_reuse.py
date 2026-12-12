"""Reloading the gateway config does not re-parse the bundled platform manifests.

The dashboard's ``/api/status`` reloads the gateway config on every poll, once per served
profile; a fresh scan of ``plugins/platforms/*/plugin.yaml`` per reload was most of that
route's CPU (#160281).
"""

from __future__ import annotations

import gateway.config as gc
from gateway.config import load_gateway_config


def test_repeated_config_loads_parse_no_bundled_manifest(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    load_gateway_config()  # the first load may scan once for the process
    parsed: list = []
    original = gc._bundled_platform_manifest_name

    def counting(plugin_dir):
        parsed.append(plugin_dir)
        return original(plugin_dir)

    monkeypatch.setattr(gc, "_bundled_platform_manifest_name", counting)
    for _ in range(3):
        load_gateway_config()

    assert parsed == []
