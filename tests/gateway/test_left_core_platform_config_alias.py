"""A platform that left core keeps the config key its bundled plugin's manifest name gave it.

While a platform shipped as a bundled plugin (``plugins/platforms/<dir>/plugin.yaml`` with ``name: <dir>-platform``),
``platforms.<dir>-platform:`` in config.yaml configured it (``Platform._missing_`` resolved the manifest name to the
directory). The catalog plugin that replaces it registers ``<dir>``, so the old key must keep resolving there: for
the gateway's config parse and for the left-core migrator's "is this home using it" read.
"""

from __future__ import annotations

import pytest

import hermes_cli.left_core_migration as lcm
from gateway.config import GatewayConfig, platform_value
from gateway.platform_registry import PlatformEntry, platform_registry

_MOVED = sorted({(f.plugin_key.split("/", 1)[1], name) for f in lcm.LEFT_CORE
                 if f.platform and f.plugin_key.startswith("platforms/") for name in f.plugin_names})


@pytest.fixture
def registered(request):
    """The catalog plugin registered its platform, as it does once installed and loaded."""
    name = request.param
    platform_registry.register(PlatformEntry(name=name, label=name, adapter_factory=lambda config: None,
                                             check_fn=lambda: True, source="plugin"))
    yield name
    platform_registry.unregister(name)


@pytest.mark.parametrize(("registered", "old_key"), _MOVED, indirect=["registered"])
def test_a_block_under_the_old_manifest_name_still_configures_the_moved_platform(registered, old_key):
    assert platform_value(old_key) == registered
    config = GatewayConfig.from_dict({"platforms": {old_key: {"enabled": True, "token": "t"}}})
    assert [p.value for p in config.platforms] == [registered]


@pytest.mark.parametrize(("platform", "old_key"), _MOVED)
def test_the_migrator_reads_a_block_under_the_old_manifest_name_as_the_platform_on(tmp_path, platform, old_key):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(f"platforms:\n  {old_key}:\n    enabled: true\n    token: t\n",
                                      encoding="utf-8")
    assert lcm.platform_configured_on(home, platform)
