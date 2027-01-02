"""Plugin discovery runs once per profile over the same bundled plugins: an unchanged file is parsed and compiled once
per process, an edited one is seen by the next discovery, and nothing a profile's plugins set reaches another profile."""

from __future__ import annotations

import pytest

import hermes_yaml
from hermes_cli import plugins, plugins_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

_MANIFEST = "name: {name}\nversion: {version}\nkind: backend\n"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two bundled backends, and counters of the manifests parsed and plugin files compiled."""
    bundled = tmp_path / "bundled"
    for name in ("alpha", "beta"):
        (bundled / name).mkdir(parents=True)
        (bundled / name / "plugin.yaml").write_text(_MANIFEST.format(name=name, version="1.2.3"), encoding="utf-8")
        (bundled / name / "__init__.py").write_text("seen = []\ndef register(ctx):\n    seen.append(1)\n", encoding="utf-8")
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: bundled)
    monkeypatch.setattr("hermes_cli.plugins_discovery.discover_entrypoint_manifests", list)
    parsed: list[str] = []
    compiled: list[str] = []
    for name in ("safe_load", "text_load"):
        def counted(text, real=getattr(hermes_yaml, name)):
            if "kind: backend" in str(text):
                parsed.append(text)
            return real(text)

        monkeypatch.setattr(hermes_yaml, name, counted)
    compile_source = plugins_loader._PackageSource.source_to_code
    monkeypatch.setattr(plugins_loader._PackageSource, "source_to_code",
                        lambda self, data, path, **kw: compiled.append(str(path)) or compile_source(self, data, path, **kw))
    return bundled, parsed, compiled


def _discover(home):
    home.mkdir(exist_ok=True)
    token = set_hermes_home_override(home)
    try:
        manager = plugins.PluginManager()
        manager.discover_and_load()
        return manager._plugins
    finally:
        reset_hermes_home_override(token)


def test_a_second_profile_parses_and_compiles_no_unchanged_plugin(world, tmp_path):
    bundled, parsed, compiled = world
    first = _discover(tmp_path / "one")
    assert {"alpha", "beta"} <= first.keys() and first["alpha"].enabled
    assert len(compiled) == 2
    parsed.clear()
    compiled.clear()

    second = _discover(tmp_path / "two")

    assert (parsed, compiled) == ([], [])
    assert second["alpha"].manifest.version == "1.2.3" and second["alpha"].enabled
    # Only the code is shared: each profile runs its own module.
    assert first["alpha"].module is not second["alpha"].module
    assert first["alpha"].module.seen == second["alpha"].module.seen == [1]
    second["alpha"].manifest.provides_tools.append("leak")
    assert "leak" not in _discover(tmp_path / "three")["alpha"].manifest.provides_tools

    # A same-size edit inside one timestamp tick is still seen, and an unchanged neighbour is not read again.
    (bundled / "alpha" / "plugin.yaml").write_text(_MANIFEST.format(name="alpha", version="1.2.4"), encoding="utf-8")
    (bundled / "alpha" / "__init__.py").write_text("seen = []\ndef register(ctx):\n    seen.append(2)\n", encoding="utf-8")
    parsed.clear()
    compiled.clear()
    edited = _discover(tmp_path / "four")
    assert edited["alpha"].manifest.version == "1.2.4" and edited["alpha"].module.seen == [2]
    assert compiled == [str(bundled / "alpha" / "__init__.py")]


@pytest.mark.parametrize("written, shown", [("1.10", "1.10"), ("'1.10'", "1.10"), ("2026-01-02", "2026-01-02"), ("", "")])
def test_a_version_keeps_the_spelling_it_was_written_with(tmp_path, written, shown):
    from hermes_cli.plugins_manifest import parse_manifest_file

    manifest = tmp_path / "plugin.yaml"
    manifest.write_text(f"name: demo\nversion: {written}\n", encoding="utf-8")
    assert parse_manifest_file(manifest, tmp_path, "user", "").version == shown
