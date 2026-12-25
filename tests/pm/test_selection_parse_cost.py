"""A selection read over every home parses each unchanged plugin manifest once, whatever the home count.

Every PM request (two per default-plugin install, one install per home) reads the selection of every home; a
per-home re-parse of the bundled manifests made a default-plugins pass quadratic in the profile count.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import pm.plugin_declarations as declarations
import pm.plugins_state as pstate
from hermes_cli.plugin_identity import bundled_plugins_dir


def _home(home: Path) -> None:
    """A live home that enables one flat plugin tree, the shape a default plugin install leaves."""
    plugin = home / "plugins" / "probe-plug"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: probe-plug\n", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [probe-plug]\n", encoding="utf-8")


@pytest.fixture
def parses(tmp_path, monkeypatch):
    """``make(n)`` builds a default home plus *n* profiles; the returned list collects every manifest parsed. The
    timestamp clock is pinned racy, so a cache key keeps its content digest however slow the runner is."""
    import hermes_constants
    import utils.files

    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _ns: True)

    default_home = tmp_path / "default-home"
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: default_home)
    monkeypatch.setattr(pstate, "_profiles_root", lambda: tmp_path / "profiles")
    seen: list[Path] = []
    real = declarations.read_native_manifest

    def counting(path):
        seen.append(Path(path))
        return real(path)

    monkeypatch.setattr(declarations, "read_native_manifest", counting)

    def make(n: int) -> list[Path]:
        _home(default_home)
        for i in range(n):
            _home(tmp_path / "profiles" / f"p{i}")
        return seen
    return make


def test_bundled_manifests_are_parsed_at_most_once_per_selection_read_whatever_the_home_count(parses):
    seen = parses(12)
    bundled = bundled_plugins_dir().resolve()
    bundled_count = sum(1 for _ in bundled.rglob("plugin.yaml"))

    selection = pstate.enabled_selection()

    assert len(selection) == 13
    bundled_parses = [p for p in seen if p.resolve().is_relative_to(bundled)]
    assert len(bundled_parses) <= bundled_count, (
        f"{len(bundled_parses)} bundled manifest parses for 13 homes ({bundled_count} bundled manifests)")
    seen.clear()
    pstate.enabled_selection()
    assert not [p for p in seen if p.resolve().is_relative_to(bundled)]


def test_an_edited_manifest_is_read_again(parses, tmp_path):
    parses(0)
    manifest = tmp_path / "default-home" / "plugins" / "probe-plug" / "plugin.yaml"
    plugins = tmp_path / "default-home" / "plugins"
    from hermes_cli.plugin_identity import installed_trees

    assert "probe-plug" in next(iter(installed_trees(plugins).values()))
    manifest.write_text("name: renamed-plug\n# longer, so the size moves too\n", encoding="utf-8")

    identity = next(iter(installed_trees(plugins).values()))
    assert "renamed-plug" in identity and "probe-plug" not in identity


def test_a_same_size_edit_inside_one_timestamp_tick_is_read_again(parses, tmp_path, monkeypatch):
    """A kernel stamping from the coarse clock leaves (inode, size, mtime, ctime) unchanged by a same-size
    in-place rewrite in one tick; only the bytes tell the versions apart."""
    parses(0)
    plugins = tmp_path / "default-home" / "plugins"
    manifest = plugins / "probe-plug" / "plugin.yaml"
    from hermes_cli.plugin_identity import installed_trees

    frozen = manifest.stat()
    real_stat = Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, **kw: frozen if self == manifest else real_stat(self, **kw))
    assert "probe-plug" in next(iter(installed_trees(plugins).values()))
    manifest.write_text("name: probe-plu2\n", encoding="utf-8")

    assert "probe-plu2" in next(iter(installed_trees(plugins).values()))


def test_resolving_many_bundled_plugins_scans_each_folder_once(parses, tmp_path, monkeypatch):
    """Every ``hermes`` start resolves the whole selection; a scan per bundled key cost seconds there."""
    import hermes_cli.plugin_identity as identity
    from pm.workspace import enabled_plugin_entries

    parses(1)
    keys = [f"{p.parent.parent.name}/{p.parent.name}"
            for p in sorted(bundled_plugins_dir().glob("*/*/plugin.yaml"))][:4]
    assert len(keys) == 4
    homes = [tmp_path / "default-home", tmp_path / "profiles" / "p0"]
    for home in homes:
        (home / "config.yaml").write_text(f"plugins:\n  enabled: [probe-plug, {', '.join(keys)}]\n", encoding="utf-8")
    walked: list[Path] = []
    real = identity._walk

    def counting(path, prefix="", depth=0, **kwargs):
        if depth == 0:
            walked.append(Path(path))
        return real(path, prefix, depth, **kwargs)

    monkeypatch.setattr(identity, "_walk", counting)

    entries = enabled_plugin_entries()

    assert [(d, n) for d, n, _tree in entries] == [(h / "plugins", n) for h in homes for n in ("probe-plug", *keys)]
    for folder in (homes[0] / "plugins", homes[1] / "plugins"):
        assert walked.count(folder) <= 2  # the selection's read, then one for all its bundled keys
    assert walked.count(bundled_plugins_dir()) <= 1
