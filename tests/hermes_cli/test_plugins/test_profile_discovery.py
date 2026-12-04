"""Profile-aware plugin discovery regression tests.

Regression for #164144.
"""

from pathlib import Path

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins_discovery import (
    collect_directory_manifests,
    gate_manifest,
    resolve_manifest_winners,
)


def _write_plugin(home: Path, name: str, version: str) -> None:
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        f"name: {name}\nversion: {version}\n",
        encoding="utf-8",
    )


def test_profile_discovery_includes_root_plugins_with_profile_precedence(
    monkeypatch, tmp_path
):
    """A secondary profile sees root plugins while its own copy wins."""
    root = tmp_path / ".hermes"
    profile = root / "profiles" / "beta"
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

    _write_plugin(root, "root-only", "1.0.0")
    _write_plugin(root, "same", "1.0.0")
    _write_plugin(profile, "same", "2.0.0")

    manifests = collect_directory_manifests(profile)
    winners = resolve_manifest_winners(manifests)

    assert {manifest.name for manifest in manifests if manifest.source == "user"} == {
        "root-only",
        "same",
    }
    assert Path(winners["same"].path) == profile / "plugins" / "same"
    assert gate_manifest(winners["root-only"], set(), {"root-only"}).action == "load"
