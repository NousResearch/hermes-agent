"""``pm.plugin_declarations`` reads site-packages against a v0.23.6-cached ``pm.environments``."""

from __future__ import annotations

import importlib
import sys
import types

import pm


def test_read_site_packages_distributions_survives_v0236_pm_environments(tmp_path, monkeypatch):
    real_env = importlib.import_module("pm.environments")
    legacy = types.ModuleType("pm.environments")
    for name, value in vars(real_env).items():
        if name != "site_import_paths":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "pm.environments", legacy)
    monkeypatch.setattr(pm, "environments", legacy)

    dist_info = tmp_path / "demo_pkg-1.2.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: demo-pkg\nVersion: 1.2.3\n", encoding="utf-8")

    from pm import plugin_declarations

    found = plugin_declarations._read_site_packages_distributions(tmp_path)
    assert found == {"demo-pkg": frozenset({"1.2.3"})}
