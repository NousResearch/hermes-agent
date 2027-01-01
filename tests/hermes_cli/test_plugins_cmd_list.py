import importlib.metadata
import argparse
import json
import logging
import os
from types import SimpleNamespace

import pytest

from hermes_cli import plugins_cmd


def _args(**kwargs):
    defaults = {
        "enabled": False,
        "user": False,
        "no_bundled": False,
        "plain": False,
        "json": False,
    }
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def test_cmd_list_plain_compact_output(monkeypatch, capsys):
    entries = [
        ("disk-cleanup", "2.0.0", "Bundled", "bundled", None, "disk-cleanup"),
        ("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus"),
    ]
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: plugins_cmd._PluginInventory(entries))
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"web-search-plus"})
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())

    plugins_cmd.cmd_list(_args(plain=True, no_bundled=True))

    out = capsys.readouterr().out
    assert "web-search-plus" in out
    assert "enabled" in out
    assert "disk-cleanup" not in out
    assert "Search" not in out  # plain mode stays compact, no descriptions


def test_cmd_list_survives_corrupt_install_metadata(monkeypatch, capsys):
    entries = [("web-search-plus", "2.2.0", "Search", "git", None, "web-search-plus")]
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: plugins_cmd._PluginInventory(entries))

    def _corrupt():
        raise plugins_cmd.PluginOperationError("Could not read plugin install metadata: bad JSON")

    monkeypatch.setattr(plugins_cmd, "_read_install_metadata", _corrupt)

    plugins_cmd.cmd_list(_args(json=True))

    captured = capsys.readouterr()
    assert [row["name"] for row in json.loads(captured.out)] == ["web-search-plus"]  # stdout stays JSON
    assert "Could not read plugin install metadata" in captured.err


def test_discover_all_plugins_includes_entrypoint_plugins(monkeypatch, tmp_path):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    bundled_dir.mkdir()
    user_dir.mkdir()

    dist = SimpleNamespace(
        version="0.1.0",
        metadata={"Summary": "Karpathy-style LLM Wikis for Hermes"},
    )
    entry_point = SimpleNamespace(
        name="wiki",
        value="adapters.hermes.cli_plugin",
        group="hermes_agent.plugins",
        dist=dist,
    )

    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr(
        "hermes_cli.plugins.get_bundled_plugins_dir",
        lambda: bundled_dir,
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: [entry_point],
    )
    monkeypatch.setattr("hermes_cli.plugins_discovery._get_extra_plugin_paths", list)

    entries = plugins_cmd._discover_all_plugins()

    assert entries == [
        (
            "wiki",
            "0.1.0",
            "Karpathy-style LLM Wikis for Hermes",
            "entrypoint",
            "adapters.hermes.cli_plugin",
            "wiki",
        )
    ]


def test_discover_all_plugins_includes_external_collection_and_checkout(
    monkeypatch, tmp_path
):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    collection = tmp_path / "external-collection"
    direct = tmp_path / "external-direct"
    bundled_dir.mkdir()
    user_dir.mkdir()
    plugin_dir = collection / "analytics"
    plugin_dir.mkdir(parents=True)
    direct.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: analytics\nversion: 1.2.3\ndescription: External analytics\n"
    )
    (direct / "plugin.yaml").write_text(
        "name: direct-plugin\nversion: 2.0.0\ndescription: Direct checkout\n"
    )

    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir)
    monkeypatch.setattr(
        "hermes_cli.plugins_discovery._get_extra_plugin_paths",
        lambda: [collection, direct],
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", list)

    entries = plugins_cmd._discover_all_plugins()

    assert entries == [
        (
            "analytics",
            "1.2.3",
            "External analytics",
            "external",
            plugin_dir,
            "analytics",
        ),
        (
            "direct-plugin",
            "2.0.0",
            "Direct checkout",
            "external",
            direct,
            "direct-plugin",
        ),
    ]


def test_discover_all_plugins_unenabled_external_does_not_shadow_bundled(
    monkeypatch, tmp_path
):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    external_dir = tmp_path / "external"
    bundled_plugin = bundled_dir / "shared-plugin"
    external_plugin = external_dir / "shared-plugin"
    user_dir.mkdir()
    bundled_plugin.mkdir(parents=True)
    external_plugin.mkdir(parents=True)
    (bundled_plugin / "plugin.yaml").write_text(
        "name: shared-plugin\nversion: 1.0.0\ndescription: Bundled\n"
    )
    (external_plugin / "plugin.yaml").write_text(
        "name: shared-plugin\nversion: 2.0.0\ndescription: External\n"
    )

    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir)
    monkeypatch.setattr("hermes_cli.plugins_discovery._get_extra_plugin_paths", lambda: [external_dir])
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: set())
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(importlib.metadata, "entry_points", list)

    entries = plugins_cmd._discover_all_plugins()

    assert entries == [
        (
            "shared-plugin",
            "1.0.0",
            "Bundled",
            "bundled",
            bundled_plugin,
            "shared-plugin",
        )
    ]


def test_project_inventory_includes_project_plugins(monkeypatch, tmp_path):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    project_plugin = tmp_path / ".hermes" / "plugins" / "project-tool"
    bundled_dir.mkdir()
    user_dir.mkdir()
    project_plugin.mkdir(parents=True)
    (project_plugin / "plugin.yaml").write_text(
        "name: project-tool\nversion: 1.0.0\ndescription: Project tool\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "true")
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir)
    monkeypatch.setattr("hermes_cli.plugins_discovery._get_extra_plugin_paths", list)
    monkeypatch.setattr(importlib.metadata, "entry_points", list)

    entries = plugins_cmd._project_plugins()

    assert entries == [
        (
            "project-tool",
            "1.0.0",
            "Project tool",
            "project",
            project_plugin,
            "project-tool",
        )
    ]


def test_discover_all_plugins_warns_for_missing_external_root(
    monkeypatch, tmp_path, caplog
):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    missing = tmp_path / "missing-external"
    bundled_dir.mkdir()
    user_dir.mkdir()
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir)
    monkeypatch.setattr("hermes_cli.plugins_discovery._get_extra_plugin_paths", lambda: [missing])
    monkeypatch.setattr(importlib.metadata, "entry_points", list)

    with caplog.at_level("WARNING", logger="hermes_cli.plugins"):
        entries = plugins_cmd._discover_all_plugins()

    assert entries == []
    assert "does not exist or is not a directory" in caplog.text


def test_declared_capabilities_for_entrypoint_uses_distribution_metadata(
    monkeypatch, tmp_path
):
    bundled_dir = tmp_path / "bundled"
    user_dir = tmp_path / "user"
    bundled_dir.mkdir()
    user_dir.mkdir()
    plugin_ep = SimpleNamespace(
        name="thread-namer",
        value="thread_namer.plugin:register",
        group="hermes_agent.plugins",
        dist=SimpleNamespace(version="1.0", metadata={"Summary": ""}),
    )
    capability_ep = SimpleNamespace(
        name="thread-namer.gateway.platform_actions",
        value="thread_namer.plugin:register",
        group="hermes_agent.plugin_capabilities",
    )
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr(
        "hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda: [plugin_ep, capability_ep],
    )
    monkeypatch.setattr("hermes_cli.plugins_discovery._get_extra_plugin_paths", list)

    assert plugins_cmd._declared_capabilities_for_key("thread-namer") == [
        "gateway.platform_actions"
    ]


def test_entrypoint_spec_does_not_abort_plugin_status(monkeypatch):
    """An entry-point row stores ``module:attr`` in the path slot. Windows rejects that name
    (WinError 123); status must not open it as a plugin directory and abort the whole list."""
    from pathlib import Path

    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if str(self).startswith("mnemosyne_hermes:register"):
            err = OSError(22, "The filename, directory name, or volume label syntax is incorrect")
            err.winerror = 123
            raise err
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)

    assert plugins_cmd._plugin_status(
        "mnemosyne_hermes", set(), set(), key="mnemosyne_hermes",
        source="entrypoint", dir_path="mnemosyne_hermes:register",
    ) == "not enabled"


@pytest.mark.platforms("posix")  # chmod is a no-op on Windows
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores file permissions")
def test_unreadable_plugin_dir_is_skipped_by_every_manifest_scan(monkeypatch, tmp_path, caplog):
    """One plugin directory the process cannot stat() into (Windows WinError 5, POSIX mode 000)
    must be warned about and skipped — not abort discovery for every other plugin (#111804).
    Covers the loader scan (``scan_directory``) and the list/hub scan (``_scan_level``)."""
    from hermes_cli.plugins_discovery import scan_directory

    user_dir = tmp_path / "plugins"
    bundled_dir = tmp_path / "bundled"
    bundled_dir.mkdir()
    for name in ("denied", "good"):
        (user_dir / name).mkdir(parents=True)
        (user_dir / name / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
    (user_dir / "denied").chmod(0)
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: user_dir)
    monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: bundled_dir)
    monkeypatch.setattr(importlib.metadata, "entry_points", list)

    try:
        with caplog.at_level(logging.WARNING):
            loader_names = [m.name for m in scan_directory(user_dir, "user")]
            listed_names = [entry[0] for entry in plugins_cmd._discover_all_plugins()]
    finally:
        (user_dir / "denied").chmod(0o700)

    assert loader_names == ["good"]
    assert listed_names == ["good"]
    assert caplog.text.count("Skipping unreadable plugin directory") == 2
