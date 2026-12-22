"""A plugin provider's cached /model catalog follows its plugin's saved settings.

A provider plugin may build its model list from its own settings, so a settings change must refetch
that provider's cached list at once instead of after the one-hour TTL, and no other provider's.
"""

from __future__ import annotations

import json

import pytest

import providers
from hermes_cli import models
from tests._fixtures.provider_registry_isolation import isolated_provider_registry

_PACKAGE = """
from providers import register_provider
from providers.base import ProviderProfile

register_provider(ProviderProfile(name="{name}", aliases=("{name}-alias",), base_url="https://{name}.invalid"))
"""
# registered provider -> its package under ``plugins/`` and the manifest name there. ``companion-p``'s own
# manifest name is the standalone plugin's: only its scoped key and its parent's may count.
_PACKAGES = {
    "alone-p": ("alone", "alone-kit"),
    "nested-p": ("model-providers/nested", "nested-kit"),
    "companion-p": ("router-dir/route", "alone-kit"),
}
_BUILTIN = "openrouter"
_ALL = (*_PACKAGES, _BUILTIN)


@pytest.fixture
def configure(tmp_path, monkeypatch):
    """Install the packages; returns a writer for ``plugins.*`` in this home's config.yaml."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name, (path, manifest_name) in _PACKAGES.items():
        folder = tmp_path / "plugins" / path
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(f"name: {manifest_name}\nkind: model-provider\n", encoding="utf-8")
        (folder / "__init__.py").write_text(_PACKAGE.format(name=name), encoding="utf-8")
    parent = tmp_path / "plugins" / "router-dir"
    (parent / "plugin.yaml").write_text(
        "name: router-kit\nversion: 1.0.0\nprovides_model_providers: [route]\n", encoding="utf-8")
    (parent / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n", encoding="utf-8")

    def write(entries=None, **plugins):
        body = {"enabled": ["router-kit"], **plugins} | ({} if entries is None else {"entries": entries})
        (tmp_path / "config.yaml").write_text(json.dumps({"plugins": body}), encoding="utf-8")

    with isolated_provider_registry():
        write()
        assert [name for name in _PACKAGES if providers.get_provider_profile(name) is None] == []
        yield write


def _fingerprints():
    return {name: models._credential_fingerprint(name) for name in _ALL}


def _changed(before):
    return {name for name, fp in _fingerprints().items() if fp != before[name]}


@pytest.mark.parametrize("key, provider", [
    ("alone-kit", "alone-p"),
    ("nested-kit", "nested-p"),
    ("model-providers/nested", "nested-p"),
    ("router-dir/route", "companion-p"),
    ("router-kit", "companion-p"),
])
def test_a_settings_change_refetches_only_that_plugins_provider(configure, monkeypatch, key, provider):
    fetched = []

    def fetch(name, **_kwargs):
        fetched.append(name)
        return [f"{name}/{len(fetched)}"]

    def read_all():
        fetched.clear()
        for name in _ALL:
            assert models.cached_provider_model_ids(name)
        return list(fetched)

    monkeypatch.setattr(models, "provider_model_ids", fetch)
    configure({key: {"settings": {"presets": ["one"]}}})
    assert read_all() == list(_ALL)
    assert read_all() == []

    configure({key: {"settings": {"presets": ["one", "two"]}}})

    assert read_all() == [provider]
    assert read_all() == []


def test_every_place_a_plugin_reads_settings_from_counts(configure):
    before = _fingerprints()
    configure({"alone-kit": {"config": {"preset": "one"}}})
    assert _changed(before) == {"alone-p"}
    configure(**{"alone-kit": {"preset": "one"}})
    assert _changed(before) == {"alone-p"}


def test_an_alias_shares_its_providers_settings_identity(configure):
    from hermes_cli.models_process_fingerprint import plugin_settings_identity

    configure({"alone-kit": {"settings": {"preset": "one"}}})
    assert plugin_settings_identity("alone-p-alias") == plugin_settings_identity("alone-p") != []


def test_entry_fields_that_are_not_settings_and_key_order_do_not_count(configure):
    configure({"alone-kit": {"settings": {"a": 1, "b": {"c": 2, "d": 3}}}})
    before = _fingerprints()
    configure({"alone-kit": {"allow_tool_override": True, "settings": {"b": {"d": 3, "c": 2}, "a": 1}}})
    assert _changed(before) == set()


@pytest.mark.parametrize("entries", [
    None, [], "text", {"alone-kit": None}, {"alone-kit": ["x"]}, {"alone-kit": {"settings": None}},
    {"alone-kit": {"settings": {}}},
])
def test_no_saved_settings_leaves_the_fingerprint_alone(configure, entries):
    before = _fingerprints()
    configure(entries)
    assert _changed(before) == set()


def test_yaml_only_values_are_hashed(configure, tmp_path):
    def fingerprint(day):
        (tmp_path / "config.yaml").write_text(
            "plugins:\n  enabled: [router-kit]\n  entries:\n    alone-kit:\n      settings:\n"
            f"        since: {day}\n        at: 2026-01-02T03:04:05Z\n        1: int-key\n        name: str-key\n",
            encoding="utf-8")
        return models._credential_fingerprint("alone-p")

    first = fingerprint("2026-01-01")
    assert fingerprint("2026-01-01") == first != fingerprint("2026-01-02")


def test_unreadable_config_never_raises_or_logs_its_text(configure, monkeypatch, caplog):
    before = _fingerprints()

    def unreadable():
        raise ValueError("token: sk-in-the-parse-error")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", unreadable)
    caplog.set_level("DEBUG", logger="hermes_cli")
    assert _changed(before) == set(_PACKAGES)
    assert "sk-in-the-parse-error" not in caplog.text


def test_malformed_config_file_does_not_raise(configure, tmp_path):
    (tmp_path / "config.yaml").write_text("plugins: [unclosed\n", encoding="utf-8")
    assert all(_fingerprints().values())


def test_setting_values_never_leave_the_digest(configure):
    from hermes_cli.models_process_fingerprint import plugin_settings_identity

    configure({"alone-kit": {"settings": {"token": "sk-very-secret"}}})
    parts = plugin_settings_identity("alone-p")
    assert len(parts) == 1
    assert "sk-very-secret" not in parts[0] + models._credential_fingerprint("alone-p")


def test_builtin_provider_has_no_settings_identity(configure):
    from hermes_cli.models_process_fingerprint import plugin_settings_identity

    configure({_BUILTIN: {"settings": {"preset": "one"}}})
    assert plugin_settings_identity(_BUILTIN) == []
