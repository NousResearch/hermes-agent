"""``_resolve_active_provider`` must not force plugin rediscovery on an ambiguous-but-populated registry.

A forced rediscovery reloads every plugin and bumps ``tools.registry._generation``, which the gateway folds
into its agent-cache signature; doing it on every tool-definition build evicts the cached agent each turn.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent import video_gen_registry
from agent.video_gen_provider import VideoGenProvider


@pytest.fixture(autouse=True)
def _reset_registry():
    video_gen_registry._reset_for_tests()
    yield
    video_gen_registry._reset_for_tests()


class _Provider(VideoGenProvider):
    def __init__(self, name: str, available: bool = True):
        self._name = name
        self._available = available

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return self._available

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": "m"}]

    def default_model(self) -> str:
        return "m"

    def generate(self, prompt, **kwargs):  # pragma: no cover - never called
        raise AssertionError("not used")


@pytest.fixture
def discovery_calls(monkeypatch):
    """Stub plugin discovery and record every call (``force`` flag)."""
    import hermes_cli.plugins as plugins_module

    calls: list[bool] = []
    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered",
                        lambda force=False: calls.append(force))
    monkeypatch.setattr("tools.video_generation_tool._read_configured_video_provider", lambda: None)
    monkeypatch.setattr("agent.video_gen_registry.configured_provider_name", lambda *_a, **_k: None)
    return calls


def test_ambiguous_populated_registry_does_not_force_discovery(discovery_calls):
    from tools.video_generation_tool import _resolve_active_provider

    for name in ("alpha", "beta", "gamma"):
        video_gen_registry.register_provider(_Provider(name))

    assert _resolve_active_provider() is None
    assert _resolve_active_provider() is None
    assert True not in discovery_calls


def test_populated_registry_with_nothing_available_does_not_force_discovery(discovery_calls):
    from tools.video_generation_tool import _resolve_active_provider

    video_gen_registry.register_provider(_Provider("alpha", available=False))

    assert _resolve_active_provider() is None
    assert True not in discovery_calls


def test_empty_registry_still_forces_discovery(discovery_calls):
    """Sessions older than a plugin install: an empty registry is refreshed once per resolution."""
    from tools.video_generation_tool import _resolve_active_provider

    assert _resolve_active_provider() is None
    assert True in discovery_calls


def test_empty_registry_picks_up_plugin_registered_by_forced_discovery(monkeypatch):
    import hermes_cli.plugins as plugins_module
    from tools.video_generation_tool import _resolve_active_provider

    monkeypatch.setattr("agent.video_gen_registry.configured_provider_name", lambda *_a, **_k: None)

    def _discover(force=False):
        if force:
            video_gen_registry.register_provider(_Provider("late"))

    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", _discover)

    provider = _resolve_active_provider()
    assert provider is not None and provider.name == "late"


def test_building_definitions_twice_keeps_registry_generation(monkeypatch):
    """End to end: with >1 available provider and none configured, schema builds leave ``_generation`` alone."""
    import hermes_cli.plugins as plugins_module
    from tools.registry import registry

    for name in ("alpha", "beta"):
        video_gen_registry.register_provider(_Provider(name))
    monkeypatch.setattr("agent.video_gen_registry.configured_provider_name", lambda *_a, **_k: None)
    monkeypatch.setattr("tools.video_generation_tool._read_configured_video_provider", lambda: None)

    def _forced_rediscovery_bumps_generation(force=False):
        if force:
            registry._generation += 1

    monkeypatch.setattr(plugins_module, "_ensure_plugins_discovered", _forced_rediscovery_bumps_generation)

    import tools.video_generation_tool

    before = registry._generation
    registry.get_definitions({"video_generate"}, quiet=True)
    registry.get_definitions({"video_generate"}, quiet=True)
    assert registry._generation == before
