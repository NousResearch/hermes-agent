"""``plugins.extra_paths`` must not be dropped because of an unrelated cwd root.

``_get_extra_plugin_paths`` treats ``Path.cwd() / ".hermes" / "plugins"`` as one of the
profile's own roots, so an extra path that happens to live there is dropped with a
warning. But the cwd root is only ever *scanned* when ``HERMES_ENABLE_PROJECT_PLUGINS``
is enabled (``collect_directory_manifests``). With project plugins off — the default —
the cwd root is not one of this profile's plugin roots, so it must not be able to
veto an extra path.

Without this, a gateway whose cwd is the user's home directory silently loses every
external plugin: no manifest, no skills, only a WARNING line in the log.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import plugins_discovery


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated Hermes home plus an empty bundled tree."""
    home = tmp_path / "home"
    bundled = tmp_path / "bundled"
    (home / "plugins").mkdir(parents=True)
    bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    monkeypatch.delenv("HERMES_ENABLE_PROJECT_PLUGINS", raising=False)
    return home


def _write_config(home, extra_paths):
    lines = ["plugins:", "  extra_paths:"]
    lines += [f"    - {p}" for p in extra_paths]
    lines.append("  enabled:")
    lines.append("    - alpha")
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plugin(root, dirname):
    target = root / dirname
    target.mkdir(parents=True)
    (target / "plugin.yaml").write_text(
        f"name: {dirname}\nversion: 1.0.0\n", encoding="utf-8"
    )
    return target


def test_extra_path_survives_when_cwd_is_the_parent_of_the_shared_root(
    hermes_home, tmp_path, monkeypatch
):
    """cwd == shared_root.parent: the shared root must still be an external path.

    This is the real-world shape: the Hermes home lives at ``~/``.hermes/plugins and the
    process cwd is ``~``, so ``cwd/.hermes/plugins`` resolves to the shared tree itself.
    """
    shared = tmp_path / ".hermes" / "plugins"
    shared.mkdir(parents=True)
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)])

    monkeypatch.chdir(tmp_path)

    assert plugins_discovery._get_extra_plugin_paths() == [shared.resolve()]


def test_extra_path_survives_when_project_plugins_are_disabled(
    hermes_home, tmp_path, monkeypatch
):
    """With project plugins off the cwd root is not a plugin root at all."""
    shared = tmp_path / "shared-plugins"
    shared.mkdir()
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)])

    monkeypatch.chdir(tmp_path)

    assert plugins_discovery._get_extra_plugin_paths() == [shared.resolve()]


def test_extra_path_is_dropped_when_project_plugins_are_enabled(
    hermes_home, tmp_path, monkeypatch
):
    """With project plugins ON the cwd root IS scanned, so the veto must stay."""
    shared = tmp_path / ".hermes" / "plugins"
    shared.mkdir(parents=True)
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)])

    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
    monkeypatch.chdir(tmp_path)

    assert plugins_discovery._get_extra_plugin_paths() == []


def test_own_home_plugin_root_still_vetoes_an_extra_path(
    hermes_home, tmp_path, monkeypatch
):
    """The profile's own ``<home>/plugins`` root keeps vetoing an extra path."""
    own = hermes_home / "plugins"
    _write_config(hermes_home, [str(own)])

    monkeypatch.chdir(tmp_path)

    assert plugins_discovery._get_extra_plugin_paths() == []
