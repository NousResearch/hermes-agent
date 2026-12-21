"""Exclusive discovery and policy checks before importing a secret store."""

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli import plugins_cmd_catalog
from hermes_cli.plugin_catalog import RemovedEntry
from hermes_cli.plugin_identity import BUNDLED_OWN_DISCOVERY
from hermes_cli.plugins_manifest import _detect_kind_from_source, parse_manifest_file
from hermes_secret_port import resolve_secret_store
from plugins import secret_store


_SOURCE = """
from pathlib import Path
from hermes_secret_port import SecretStoreProvider
from .label import LABEL

Path(__file__).with_name('imported').touch()

class StoreProvider(SecretStoreProvider):
    def __init__(self, label):
        self.label = label

    @property
    def name(self):
        return self.label

    def open(self, home=None):
        raise NotImplementedError

    def assert_isolating(self):
        pass

def register(ctx):
    ctx.register_secret_store(StoreProvider(LABEL))
"""


def _install(home, label, config="isolation: in_process"):
    directory = home / "plugins" / "probe"
    directory.mkdir(parents=True)
    (directory / "__init__.py").write_text(_SOURCE)
    (directory / "label.py").write_text(f"LABEL = {label!r}")
    (home / "config.yaml").write_text(f"plugins:\n  {config}\n")
    return directory


def test_secret_store_provider_passes_plugin_validation(tmp_path):
    from hermes_cli.plugin_validate import validate_plugin_dir

    plugin = _install(tmp_path, "user")
    (plugin / "plugin.yaml").write_text("name: probe\nversion: 1.0.0\ndescription: Test store\nkind: exclusive\n")
    report = validate_plugin_dir(plugin)
    assert report.ok, report.failures
    assert ("capability probe", True, "register() ran in isolation") in report.checks
    assert not any("private core imports" in warning for warning in report.warnings), report.warnings


def test_bundled_wins_on_collision(tmp_path, monkeypatch):
    bundled = _install(tmp_path / "bundled", "built-in")
    monkeypatch.setattr(secret_store, "_PLUGINS_DIR", bundled.parent)
    user = _install(tmp_path, "user")
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        assert secret_store.find_provider_dir("probe") == bundled
        assert resolve_secret_store("probe").name == "built-in"
    assert not (user / "imported").exists()


def test_same_name_and_relative_imports_are_scoped_by_directory(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _install(a, "first")
    _install(b, "second")
    for home, label in [(a, "first"), (b, "second"), (a, "first")]:
        with bind_profile_scope(home, hydrate_secrets=False):
            assert resolve_secret_store("probe").name == label


def test_paths_are_not_provider_names(tmp_path):
    outside = _install(tmp_path / "other", "outside")
    _install(tmp_path, "inside")
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        for name in ("../other/plugins/probe", str(outside)):
            assert secret_store.find_provider_dir(name) is None
            with pytest.raises(LookupError):
                resolve_secret_store(name)
    assert not (outside / "imported").exists()


@pytest.mark.parametrize("setting, reason", [
    ("disabled: [probe]", "plugins.disabled"),
    ("isolation: host", "plugins.isolation"),
])
def test_refusal_precedes_import(tmp_path, setting, reason):
    plugin = _install(tmp_path, "user", setting)
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        with pytest.raises(secret_store.SecretStoreRefused, match=reason):
            secret_store.load_secret_store("probe")
    assert not (plugin / "imported").exists()


@pytest.mark.parametrize("filename", ["plugin.yaml", "plugin.yml"])
def test_catalog_recall_uses_manifest_name(tmp_path, monkeypatch, filename):
    plugin = _install(tmp_path, "user")
    (plugin / filename).write_text("name: recalled-store\n")
    removed = RemovedEntry(name="recalled-store", reason="withdrawn")
    monkeypatch.setattr(plugins_cmd_catalog, "cached_removed_entries", lambda: [removed])
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        with pytest.raises(LookupError, match="withdrawn"):
            resolve_secret_store("probe")
    assert not (plugin / "imported").exists()


def test_general_discovery_leaves_secret_stores_to_their_loader(tmp_path):
    assert "secret_store" in BUNDLED_OWN_DISCOVERY
    for marker in ("register_secret_store", "SecretStoreProvider"):
        assert _detect_kind_from_source(marker) == "exclusive"
    plugin = _install(tmp_path, "user")
    manifest = plugin / "plugin.yaml"
    manifest.write_text("name: probe\n")
    parsed = parse_manifest_file(manifest, plugin, "user", "")
    assert parsed is not None and parsed.kind == "exclusive"
    assert not (plugin / "imported").exists()
