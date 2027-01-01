"""``bound_registry_key()`` re-stats config.yaml at the plugin-dir stamp cadence, not on every call."""

from __future__ import annotations

import sys
import textwrap
import time
import types

import pytest

_PLUGIN = textwrap.dedent(
    """
    from providers import register_provider
    from providers.base import ProviderProfile

    register_provider(ProviderProfile(name="{name}", auth_type="api_key", env_vars=("X_KEY",),
                                      base_url="https://{name}.invalid/v1"))
    """
)


@pytest.fixture
def layer_env(tmp_path, monkeypatch):
    import providers

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(providers, "_HOME_LAYERS", {})
    clock = types.SimpleNamespace(now=1000.0, ns=time.time_ns())
    monkeypatch.setattr(providers, "time", types.SimpleNamespace(monotonic=lambda: clock.now, time_ns=lambda: clock.ns))
    stamps = []
    real = providers._config_stamp
    monkeypatch.setattr(providers, "_config_stamp", lambda h: stamps.append(1) or real(h))
    yield home, clock, stamps
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]


def _install(home, name):
    plugin = home / "plugins" / "model-providers" / name
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(_PLUGIN.format(name=name), encoding="utf-8")


def test_repeated_lookups_do_not_restat_config_within_the_ttl(layer_env):
    import providers

    home, clock, stamps = layer_env
    _install(home, "steady")
    assert providers.get_provider_profile("steady") is not None
    stamps.clear()
    clock.now += 0.1
    for _ in range(20):
        providers.bound_registry_key()
    assert stamps == []


def test_provider_lookup_sees_a_config_only_disable_within_the_ttl(layer_env):
    import providers

    home, clock, _stamps = layer_env
    _install(home, "steady")
    assert providers.get_provider_profile("steady") is not None
    (home / "config.yaml").write_text("plugins:\n  disabled:\n    - steady\n", encoding="utf-8")
    clock.now += 0.1
    assert providers.get_provider_profile("steady") is None


def test_config_change_is_seen_after_the_ttl(layer_env):
    import providers

    home, clock, _stamps = layer_env
    _install(home, "steady")
    assert providers.get_provider_profile("steady") is not None
    (home / "config.yaml").write_text("plugins:\n  disabled:\n    - steady\n", encoding="utf-8")
    clock.now += providers._PLUGIN_DIR_STAMP_TTL_SECONDS
    assert providers.get_provider_profile("steady") is None
