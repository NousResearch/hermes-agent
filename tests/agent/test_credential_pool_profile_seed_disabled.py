"""Credential-pool discovery must not run a disabled provider's profile seeding."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import providers
from providers.base import ProviderProfile


_real_get_provider_profile = providers.get_provider_profile


class _Seeding(ProviderProfile):
    calls: list = []

    def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
        type(self).calls.append(1)
        return [{"source": "env:ACME_TOKEN", "access_token": "minted", "base_url": None, "label": "ACME"}]


def _setup(tmp_path, monkeypatch, config_yaml):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(config_yaml, encoding="utf-8")
    (home / "auth.json").write_text('{"version": 1, "credential_pool": {}}', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _Seeding.calls = []
    profile = _Seeding(name="acme", base_url="https://api.acme.example/v1")
    monkeypatch.setattr(providers, "get_provider_profile", lambda name: profile if name == "acme" else None)


def test_disabled_provider_skips_profile_seeding(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "providers:\n  acme:\n    enabled: false\n")
    from agent.credential_pool import load_pool

    assert load_pool("acme").entries() == []
    assert _Seeding.calls == []


def test_enabled_provider_still_runs_profile_seeding(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "providers:\n  acme:\n    enabled: true\n")
    from agent.credential_pool import load_pool

    assert [e.access_token for e in load_pool("acme").entries()] == ["minted"]
    assert _Seeding.calls == [1]


@pytest.mark.parametrize("disabled_name", ["acme", "acme-alias"])
def test_alias_load_skips_seeding_when_provider_is_disabled(tmp_path, monkeypatch, disabled_name):
    _setup(tmp_path, monkeypatch, f"providers:\n  {disabled_name}:\n    enabled: false\n")
    # Real alias resolution, not the stubbed lookup.
    monkeypatch.setattr(providers, "get_provider_profile", _real_get_provider_profile)
    monkeypatch.setitem(providers._REGISTRY, "acme", _Seeding(name="acme", base_url="https://api.acme.example/v1"))
    monkeypatch.setitem(providers._ALIASES, "acme-alias", "acme")
    from agent.credential_pool import load_pool

    assert load_pool("acme-alias").entries() == []
    assert _Seeding.calls == []


def test_alias_load_still_seeds_when_neither_name_has_a_block(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, "providers:\n  other:\n    enabled: false\n")
    monkeypatch.setattr(providers, "get_provider_profile", _real_get_provider_profile)
    monkeypatch.setitem(providers._REGISTRY, "acme", _Seeding(name="acme", base_url="https://api.acme.example/v1"))
    monkeypatch.setitem(providers._ALIASES, "acme-alias", "acme")
    from agent.credential_pool import load_pool

    assert [e.access_token for e in load_pool("acme-alias").entries()] == ["minted"]
    assert _Seeding.calls == [1]


_PLUGIN = """
from providers import register_provider
from providers.base import ProviderProfile


class _Listed(ProviderProfile):
    def seed_pool_credentials(self, *, suppressed_sources, explicitly_configured):
        return [{"source": "env:LISTED_TOKEN", "access_token": "minted", "base_url": None, "label": "LISTED-ROW"}]


register_provider(_Listed(name="listed-acme", aliases=("listed-alias",), env_vars=("LISTED_ACME_KEY",),
                          base_url="https://api.listed.example/v1"))
"""


@pytest.mark.parametrize("enabled", [True, False])
def test_auth_list_skips_a_disabled_registered_plugin(tmp_path, monkeypatch, capsys, enabled):
    """``hermes auth list`` against a really discovered plugin in an isolated home."""
    home = tmp_path / ".hermes"
    plugin = home / "plugins" / "model-providers" / "listed-acme"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    (plugin / "plugin.yaml").write_text("name: listed-acme\nkind: model-provider\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        f"providers:\n  listed-acme:\n    enabled: {str(enabled).lower()}\n", encoding="utf-8")
    # A pool stored under the alias is listed, and loaded, under the alias.
    (home / "auth.json").write_text(
        '{"version": 1, "credential_pool": {"listed-alias": [{"id": "m1", "label": "BY-HAND",'
        ' "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": "typed"}]}}',
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.auth_commands import auth_list_command

    auth_list_command(SimpleNamespace(provider=None))

    out = capsys.readouterr().out
    assert providers.get_provider_profile("listed-alias") is not None  # the plugin was discovered
    assert "BY-HAND" in out  # the listing ran and reached the alias pool
    assert ("LISTED-ROW" in out) is enabled
