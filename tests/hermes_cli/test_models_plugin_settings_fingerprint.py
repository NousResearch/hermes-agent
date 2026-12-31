"""A plugin provider's cached /model catalog follows its plugin's saved settings.

A provider plugin may build its model list from its own settings, so a settings change must refetch
that provider's cached list at once instead of after the one-hour TTL, and no other provider's.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

import providers
from hermes_cli import models
from tests._fixtures.provider_registry_isolation import isolated_provider_registry

_PACKAGE = """
from providers import register_provider
from providers.base import ProviderProfile


class Memoizing(ProviderProfile):
    # Builds its list from its settings once; only ``invalidate_catalog_cache`` clears that memo.

    memo = None
    cleared = 0

    def fetch_models(self, **_kwargs):
        from hermes_cli.config import load_config_readonly
        if self.memo is None:
            settings = load_config_readonly()["plugins"]["entries"]["{kit}"]["settings"]
            self.memo = [f"{name}/{{preset}}" for preset in settings["presets"]]
        return list(self.memo)

    def invalidate_catalog_cache(self):
        self.memo = None
        self.cleared += 1

register_provider(Memoizing(
    name="{name}", aliases=("{name}-alias",), base_url="https://{name}.invalid", env_vars=("MEMO_TEST_API_KEY",)))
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
    monkeypatch.setenv("MEMO_TEST_API_KEY", "test-key")
    for name, (path, manifest_name) in _PACKAGES.items():
        folder = tmp_path / "plugins" / path
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(f"name: {manifest_name}\nkind: model-provider\n", encoding="utf-8")
        (folder / "__init__.py").write_text(_PACKAGE.format(name=name, kit=manifest_name), encoding="utf-8")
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


def _presets(alone, nested="n"):
    return {"alone-kit": {"settings": {"presets": [alone]}}, "nested-kit": {"settings": {"presets": [nested]}}}


def _wait_for_background_refresh():
    for thread in threading.enumerate():
        if thread.name.startswith("model-cache-swr-"):
            thread.join(timeout=30)
            assert not thread.is_alive()


def _blocking(name):
    models.cached_provider_model_ids(name)


def _background(name):
    models.cached_provider_model_ids(name, non_blocking=True)
    _wait_for_background_refresh()


def _prefetch(name):
    from hermes_cli.model_switch_providers import _prefetch_provider_models_parallel

    _prefetch_provider_models_parallel([name])


def _forced(name):
    models.cached_provider_model_ids(name, force_refresh=True)


def _saved(name):
    return models._load_provider_models_cache()[name]


@pytest.mark.parametrize("refresh", [_blocking, _background, _prefetch])
def test_a_settings_change_clears_only_that_providers_memo(configure, refresh):
    configure(_presets("one"))
    assert models.cached_provider_model_ids("alone-p") == ["alone-p/one"]
    assert models.cached_provider_model_ids("nested-p") == ["nested-p/n"]

    configure(_presets("two"))
    refresh("alone-p")
    refresh("nested-p")

    assert _saved("alone-p")["models"] == ["alone-p/two"]
    assert _saved("alone-p")["fp"] == models._credential_fingerprint("alone-p")
    assert models.cached_provider_model_ids("alone-p") == ["alone-p/two"]
    assert providers.get_provider_profile("alone-p").cleared == 1
    other = providers.get_provider_profile("nested-p")
    assert (other.memo, other.cleared) == (["nested-p/n"], 0)


@pytest.mark.parametrize("refresh, age", [
    (_blocking, models._PROVIDER_MODELS_STALE_SERVE_MAX + 60),
    (_background, models._PROVIDER_MODELS_CACHE_TTL + 60),
    (_prefetch, models._PROVIDER_MODELS_STALE_SERVE_MAX + 60),
    (_forced, 0),
])
def test_a_refetch_with_unchanged_settings_keeps_the_memo(configure, refresh, age):
    configure(_presets("one"))
    models.cached_provider_model_ids("alone-p")
    aged = {**_saved("alone-p"), "at": time.time() - age - 1}
    models._store_cache_entry("alone-p", aged)

    refresh("alone-p")

    assert _saved("alone-p")["at"] > aged["at"]
    assert providers.get_provider_profile("alone-p").cleared == 0


def test_settings_changed_during_a_background_fetch_are_not_saved_as_current(configure, monkeypatch):
    configure(_presets("one"))
    models.cached_provider_model_ids("alone-p")
    profile = providers.get_provider_profile("alone-p")
    fetch = type(profile).fetch_models

    def change_settings_after_reading(self, **kwargs):
        rows = fetch(self, **kwargs)
        configure(_presets("two"))
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(type(profile), "fetch_models", change_settings_after_reading)
        models._spawn_swr_refresh("alone-p")
        _wait_for_background_refresh()

    assert _saved("alone-p")["models"] == ["alone-p/one"]
    assert _saved("alone-p")["fp"] != models._credential_fingerprint("alone-p")
    assert models.cached_provider_model_ids("alone-p") == ["alone-p/two"]


class _RaisingHook:
    def invalidate_catalog_cache(self):
        raise RuntimeError("token: sk-hook-secret")


@pytest.mark.parametrize("profile", [None, object(), _RaisingHook()])
def test_a_missing_or_failing_memo_hook_does_not_stop_the_refetch(configure, monkeypatch, caplog, profile):
    models._store_cache_entry("alone-p", models._cache_entry("old", ["old"]))
    monkeypatch.setattr(models, "_credential_fingerprint", lambda _provider: "new")
    monkeypatch.setattr(models, "provider_model_ids", lambda _provider, **_kwargs: ["new"])
    monkeypatch.setattr(providers, "get_provider_profile", lambda _name: profile)
    caplog.set_level("DEBUG", logger="hermes_cli")

    assert models.cached_provider_model_ids("alone-p") == ["new"]
    assert "sk-hook-secret" not in caplog.text


@pytest.fixture
def identity_of(configure, tmp_path):
    """The settings identity of ``alone-p`` with its settings given as one line of YAML."""
    from hermes_cli.models_process_fingerprint import plugin_settings_identity

    def identity(settings):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  entries:\n    alone-kit:\n      settings: {settings}\n", encoding="utf-8")
        parts = plugin_settings_identity("alone-p")
        assert len(parts) == 1 and parts != ["plugin_settings=unreadable"]
        return parts

    return identity


@pytest.mark.parametrize("first, second", [("1", "'1'"), ("true", "'True'"), ("2026-01-01", "'2026-01-01'")])
def test_keys_that_differ_only_by_type_both_count(identity_of, first, second):
    both = identity_of(f"{{{first}: route-a, {second}: route-b}}")
    assert identity_of(f"{{{second}: route-b, {first}: route-a}}") == both
    assert identity_of(f"{{{first}: changed, {second}: route-b}}") != both
    assert identity_of(f"{{{first}: route-a, {second}: changed}}") != both


def test_a_boolean_key_is_not_its_number(identity_of):
    assert identity_of("{true: route-a}") != identity_of("{1: route-a}")


def test_set_order_does_not_count(identity_of):
    # 0 and 8 share a slot in a small set, so insertion order decides which one iterates first.
    assert identity_of("{ids: !!set {0, 8}}") == identity_of("{ids: !!set {8, 0}}") != identity_of("{ids: !!set {0, 9}}")
