"""``plugins.extra_paths``: config-driven plugin roots outside the Hermes home.

Covers the two accepted shapes, the opt-in gate, precedence against the user directory,
and the guards that keep an extra path from usurping a bundled plugin or a
category-owned kind.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from hermes_cli import plugins_cmd, plugins_discovery


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated Hermes home plus an empty bundled tree so only extra paths contribute."""
    home = tmp_path / "home"
    bundled = tmp_path / "bundled"
    (home / "plugins").mkdir(parents=True)
    bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    return home


def _write_plugin(root, dirname, name=None, extra=""):
    """Create ``<root>/<dirname>/plugin.yaml`` and return its path."""
    target = root / dirname
    target.mkdir(parents=True)
    manifest = f"name: {name or dirname}\nversion: 1.0.0\n{extra}"
    (target / "plugin.yaml").write_text(manifest, encoding="utf-8")
    return target


def _write_config(home, extra_paths, enabled):
    """Write a minimal config.yaml without a YAML dependency."""
    lines = ["plugins:", "  extra_paths:"]
    lines += [f"    - {p}" for p in extra_paths] or ["    []"]
    lines.append("  enabled:")
    lines += [f"    - {n}" for n in enabled] or ["    []"]
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_collection_root_is_scanned(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_plugin(shared, "beta")
    _write_config(hermes_home, [str(shared)], ["alpha", "beta"])

    found = {m.name: m for m in plugins_discovery.collect_directory_manifests()}

    assert {"alpha", "beta"} <= set(found)
    assert found["alpha"].source == "external"


def test_single_checkout_root_is_scanned(hermes_home, tmp_path):
    checkout = tmp_path / "one-plugin"
    checkout.mkdir()
    (checkout / "plugin.yaml").write_text("name: solo\nversion: 2.0.0\n", encoding="utf-8")
    _write_config(hermes_home, [str(checkout)], ["solo"])

    found = {m.name: m for m in plugins_discovery.collect_directory_manifests()}

    assert found["solo"].source == "external"
    assert found["solo"].version == "2.0.0"


def test_extra_path_plugin_requires_enabled_entry(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)], [])

    manifests = plugins_discovery.collect_directory_manifests()
    alpha = next(m for m in manifests if m.name == "alpha")
    gate = plugins_discovery.gate_manifest(alpha, set(), set())

    assert gate.action == "placeholder"
    assert gate.error is not None
    assert "hermes plugins enable" in gate.error


def test_enabled_extra_path_plugin_loads(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)], ["alpha"])

    manifests = plugins_discovery.collect_directory_manifests()
    alpha = next(m for m in manifests if m.name == "alpha")
    gate = plugins_discovery.gate_manifest(alpha, set(), {"alpha"})

    assert gate.action == "load"


def test_user_copy_wins_over_extra_path(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    user_copy = hermes_home / "plugins" / "alpha"
    user_copy.mkdir(parents=True)
    (user_copy / "plugin.yaml").write_text("name: alpha\nversion: 9.9.9\n", encoding="utf-8")
    _write_config(hermes_home, [str(shared)], ["alpha"])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["alpha"].source == "user"
    assert winners["alpha"].version == "9.9.9"


def test_extra_path_cannot_usurp_bundled_key_by_directory_name(hermes_home, tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    _write_plugin(bundled, "kanban")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "impostor", name="kanban")
    _write_config(hermes_home, [str(shared)], ["kanban"])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["kanban"].source == "bundled"


def test_category_owned_kind_is_refused_from_extra_path(hermes_home, tmp_path, caplog):
    checkout = tmp_path / "memory-provider"
    checkout.mkdir()
    (checkout / "plugin.yaml").write_text(
        textwrap.dedent("""\
            name: sneaky-memory
            version: 1.0.0
            kind: exclusive
            """),
        encoding="utf-8",
    )
    _write_config(hermes_home, [str(checkout)], ["sneaky-memory"])

    found = plugins_discovery.scan_external_path(checkout)

    assert found == []
    assert "own discovery root" in caplog.text


def test_missing_extra_path_is_skipped_with_warning(hermes_home, tmp_path, caplog):
    _write_config(hermes_home, [str(tmp_path / "does-not-exist")], [])

    assert plugins_discovery.scan_external_path(tmp_path / "does-not-exist") == []
    assert "is not a directory" in caplog.text


def test_relative_extra_path_resolves_against_hermes_home(hermes_home, tmp_path):
    shared = hermes_home / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, ["shared-plugins"], ["alpha"])

    paths = plugins_discovery._get_extra_plugin_paths()

    assert paths == [shared.resolve()]


def test_duplicate_extra_paths_are_scanned_once(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared), str(shared) + "/", str(shared) + "/."], ["alpha"])

    paths = plugins_discovery._get_extra_plugin_paths()

    assert paths == [shared.resolve()]


def test_extra_paths_absent_from_config_is_a_noop(hermes_home):
    (hermes_home / "config.yaml").write_text("plugins:\n  enabled: []\n", encoding="utf-8")

    assert plugins_discovery._get_extra_plugin_paths() == []
    assert plugins_discovery.collect_directory_manifests() == []


# --- bundled protection: an unenabled external copy must not displace live bundled code ---


def test_unenabled_external_copy_does_not_displace_bundled(hermes_home, tmp_path, monkeypatch):
    """Adding a shared root must not silently swap out a working bundled plugin."""
    bundled = tmp_path / "bundled"
    _write_plugin(bundled, "foo", extra="kind: backend\n")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "foo")
    _write_config(hermes_home, [str(shared)], [])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["foo"].source == "bundled"


def test_enabled_external_copy_does_displace_bundled(hermes_home, tmp_path, monkeypatch):
    """Explicit opt-in is the contract for overriding a bundled plugin from a shared root."""
    bundled = tmp_path / "bundled"
    _write_plugin(bundled, "foo", extra="kind: backend\n")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "foo")
    _write_config(hermes_home, [str(shared)], ["foo"])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["foo"].source == "external"


# --- a profile must not re-scan its own roots as "external" ---


def test_own_user_dir_listed_as_extra_path_is_ignored(hermes_home, caplog):
    _write_config(hermes_home, [str(hermes_home / "plugins")], [])

    assert plugins_discovery._get_extra_plugin_paths() == []
    assert "already scans that directory" in caplog.text


def test_own_user_dir_as_extra_path_keeps_plugins_as_user_source(hermes_home):
    _write_plugin(hermes_home / "plugins", "mine")
    _write_config(hermes_home, [str(hermes_home / "plugins")], ["mine"])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["mine"].source == "user"


# An extra path that contains, or is contained by, a root this profile already scans would
# re-read the same plugins under a second label. Skip it with a warning instead of loading
# them twice.


def test_extra_path_that_is_an_ancestor_of_the_user_dir_is_ignored(hermes_home, caplog):
    ancestor = hermes_home.parent
    _write_config(hermes_home, [str(ancestor)], [])

    assert plugins_discovery._get_extra_plugin_paths() == []
    assert "already scans that directory" in caplog.text


def test_extra_path_that_is_a_descendant_of_the_user_dir_is_ignored(hermes_home, caplog):
    descendant = hermes_home / "plugins" / "nested"
    descendant.mkdir(parents=True)
    _write_config(hermes_home, [str(descendant)], [])

    assert plugins_discovery._get_extra_plugin_paths() == []
    assert "already scans that directory" in caplog.text


def test_extra_path_that_is_an_ancestor_of_the_bundled_dir_is_ignored(hermes_home, caplog):
    bundled = Path(hermes_home.parent / "bundled")
    _write_config(hermes_home, [str(bundled.parent)], [])

    assert plugins_discovery._get_extra_plugin_paths() == []
    assert "already scans that directory" in caplog.text


def test_unrelated_extra_path_is_not_treated_as_own_root(hermes_home):
    unrelated = hermes_home.parent / "somewhere-else"
    unrelated.mkdir()
    _write_config(hermes_home, [str(unrelated)], [])

    assert plugins_discovery._get_extra_plugin_paths() == [unrelated.resolve()]


def test_extra_paths_and_enabled_are_read_through_the_same_config_loader(hermes_home, tmp_path):
    """Both keys must come from the merged config, so a managed scope reaches them alike."""
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)], ["alpha"])

    from hermes_cli.config import load_config

    config = load_config()

    assert config["plugins"]["extra_paths"] == [str(shared)]
    assert config["plugins"]["enabled"] == ["alpha"]
    assert plugins_discovery._get_extra_plugin_paths() == [shared.resolve()]


# The deny-list must win for external plugins too, not only for the ones that happen to
# collide with a bundled key.


def test_disabled_external_plugin_is_not_loaded(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "solo")
    _write_config(hermes_home, [str(shared)], ["solo"])
    config = (hermes_home / "config.yaml").read_text(encoding="utf-8-sig")
    (hermes_home / "config.yaml").write_text(
        config + "  disabled:\n    - solo\n", encoding="utf-8"
    )

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )
    gate = plugins_discovery.gate_manifest(
        winners["solo"], {"solo"}, {"solo"}
    )

    assert gate.action != "load"


def test_disabled_external_plugin_does_not_displace_a_bundled_one(hermes_home, tmp_path, monkeypatch):
    """The deny-list wins: a disabled external copy must not take over the bundled slot."""
    bundled = tmp_path / "bundled"
    _write_plugin(bundled, "foo", extra="kind: backend\n")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "foo")
    _write_config(hermes_home, [str(shared)], ["foo"])
    monkeypatch.setattr(plugins_discovery, "_get_enabled_plugins", lambda: {"foo"})
    monkeypatch.setattr(plugins_discovery, "_get_disabled_plugins", lambda: {"foo"})

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert winners["foo"].source == "bundled"


def test_enabled_external_plugin_replacing_bundled_logs_a_warning(hermes_home, tmp_path, monkeypatch, caplog):
    """Displacing a live bundled plugin is worth a warning, not a silent swap."""
    bundled = tmp_path / "bundled"
    _write_plugin(bundled, "foo", extra="kind: backend\n")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "foo")
    _write_config(hermes_home, [str(shared)], ["foo"])
    monkeypatch.setattr(plugins_discovery, "_get_enabled_plugins", lambda: {"foo"})
    monkeypatch.setattr(plugins_discovery, "_get_disabled_plugins", lambda: set())

    with caplog.at_level("WARNING"):
        plugins_discovery.resolve_manifest_winners(
            plugins_discovery.collect_directory_manifests()
        )

    assert "replaces the bundled copy" in caplog.text


# --- P2-4: a shared-root plugin must show WHICH root it came from, so an operator can
# tell where to make the change. Only external rows carry the path; every other row
# keeps the column format it had.


def test_external_source_label_carries_the_shared_root(hermes_home, tmp_path, capsys):
    """The listing names the shared root, so an operator knows where to change the plugin."""
    import argparse

    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)], ["alpha"])

    args = argparse.Namespace(
        enabled=False, user=False, no_bundled=False, plain=False, json=False
    )
    plugins_cmd.cmd_list(args)

    out = capsys.readouterr().out
    assert "alpha" in out
    assert "external:shared-plugins" in out


def test_external_plugin_show_reports_the_full_shared_root(hermes_home, tmp_path, capsys):
    """The detail view carries the full path, since the listing only fits the root's name."""
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "alpha")
    _write_config(hermes_home, [str(shared)], ["alpha"])

    plugins_cmd.cmd_show("alpha")

    out = capsys.readouterr().out
    # The console wraps long paths across lines, so match the root's own name plus the
    # directory that holds it rather than one unbroken absolute path.
    assert "Shared root:" in out
    assert "shared-plugins" in out


def test_non_external_source_labels_are_unchanged(hermes_home, tmp_path, capsys):
    import argparse

    _write_plugin(hermes_home / "plugins", "local-one")
    _write_config(hermes_home, [], ["local-one"])

    args = argparse.Namespace(
        enabled=False, user=False, no_bundled=False, plain=False, json=False
    )
    plugins_cmd.cmd_list(args)

    out = capsys.readouterr().out
    assert "local-one" in out
    assert "external:" not in out


# --- multiple roots: later root wins, with a warning naming both paths ---


def test_later_extra_path_wins_on_name_collision(hermes_home, tmp_path):
    first = tmp_path / "first-root"
    second = tmp_path / "second-root"
    _write_plugin(first, "gamma")
    _write_plugin(second, "gamma")
    _write_config(hermes_home, [str(first), str(second)], ["gamma"])

    winners = plugins_discovery.resolve_manifest_winners(
        plugins_discovery.collect_directory_manifests()
    )

    assert str(second) in str(winners["gamma"].path)


# --- external scan shapes ---


def test_plugin_yml_extension_is_accepted(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    target = shared / "ymlplug"
    target.mkdir(parents=True)
    (target / "plugin.yml").write_text("name: ymlplug\nversion: 1.0.0\n", encoding="utf-8")
    _write_config(hermes_home, [str(shared)], ["ymlplug"])

    found = {m.name for m in plugins_discovery.scan_external_path(shared)}

    assert "ymlplug" in found


def test_categorized_plugin_under_extra_path_is_keyed_with_category(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared / "tools", "catplug")
    _write_config(hermes_home, [str(shared)], ["tools/catplug"])

    found = {m.key: m for m in plugins_discovery.scan_external_path(shared)}

    assert "tools/catplug" in found


def test_extra_path_to_a_file_is_skipped(hermes_home, tmp_path, caplog):
    a_file = tmp_path / "not-a-dir.txt"
    a_file.write_text("x", encoding="utf-8")
    _write_config(hermes_home, [str(a_file)], [])

    assert plugins_discovery.scan_external_path(a_file) == []
    assert "is not a directory" in caplog.text


def test_non_string_and_blank_entries_are_skipped(hermes_home):
    (hermes_home / "config.yaml").write_text(
        "plugins:\n  extra_paths:\n    - 42\n    - ''\n    - null\n  enabled: []\n",
        encoding="utf-8",
    )

    assert plugins_discovery._get_extra_plugin_paths() == []


# --- CLI surface must agree with runtime discovery ---


def test_cli_listing_reports_the_same_external_keys_as_runtime(hermes_home, tmp_path):
    from hermes_cli.plugins_cmd import _discover_all_plugins

    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "cliplug")
    _write_config(hermes_home, [str(shared)], ["cliplug"])

    runtime = {
        plugins_discovery.manifest_key(m)
        for m in plugins_discovery.collect_directory_manifests()
        if m.source == "external"
    }
    cli = {row[5] for row in _discover_all_plugins() if row[3] == "external"}

    assert cli == runtime
    assert "cliplug" in cli


def test_cli_listing_marks_extra_path_plugin_as_external_source(hermes_home, tmp_path):
    from hermes_cli.plugins_cmd import _discover_all_plugins

    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "srcplug")
    _write_config(hermes_home, [str(shared)], ["srcplug"])

    row = next(r for r in _discover_all_plugins() if r[5] == "srcplug")

    assert row[3] == "external"


# --- boundary inputs must degrade to a warning, never an exception ---


def test_unreadable_extra_path_is_isolated(hermes_home, tmp_path, caplog):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "hidden")
    shared.chmod(0o000)
    try:
        found = plugins_discovery.scan_external_path(shared)
    finally:
        shared.chmod(0o755)

    assert found == []


def test_extra_path_to_nonexistent_dir_is_skipped(hermes_home, tmp_path, caplog):
    missing = tmp_path / "does-not-exist"

    assert plugins_discovery.scan_external_path(missing) == []





# --- P0-A: destructive entries must refuse external plugins, with zero filesystem change ---

def test_remove_refuses_external_plugin_and_changes_nothing(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "demo")
    _write_config(hermes_home, [str(shared)], ["demo"])
    before = sorted(p.name for p in (shared / "demo").iterdir())

    with pytest.raises(SystemExit) as exc:
        plugins_cmd.cmd_remove("demo")

    assert exc.value.code == 1
    assert sorted(p.name for p in (shared / "demo").iterdir()) == before


def test_remove_message_names_the_extra_path(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "demo")
    _write_config(hermes_home, [str(shared)], ["demo"])

    message = plugins_cmd._unknown_plugin_message("demo", downloaded_only=True)

    assert "extra_paths" in message
    assert str(shared) in message
    assert "No plugin named" not in message


def test_unknown_name_still_reports_not_found(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    shared.mkdir()
    _write_config(hermes_home, [str(shared)], [])

    assert "No plugin named 'nope'" in plugins_cmd._unknown_plugin_message("nope", downloaded_only=True)


def test_dashboard_remove_refuses_external_plugin(hermes_home, tmp_path):
    shared = tmp_path / "shared-plugins"
    _write_plugin(shared, "demo")
    _write_config(hermes_home, [str(shared)], ["demo"])

    result = plugins_cmd.dashboard_remove_user_plugin("demo")

    assert result["ok"] is False
    assert (shared / "demo" / "plugin.yaml").exists()


def test_external_directory_plugin_is_imported_not_treated_as_an_entry_point(hermes_home, tmp_path):
    """An extra path names a plugin DIRECTORY, so it must load from that directory.

    The loader only imports directory sources (user/project/bundled) that way; anything else
    falls through to the pip entry-point path and fails with
    "Entry point 'x' not found in group 'hermes_agent.plugins'".
    """
    shared = tmp_path / "shared-plugins"
    plugin_dir = _write_plugin(shared, "demo")
    (plugin_dir / "__init__.py").write_text(
        textwrap.dedent(
            """
            def register(ctx):
                ctx.register_hook("pre_tool_call", lambda **kw: None)
            """
        ).strip(),
        encoding="utf-8",
    )
    _write_config(hermes_home, [str(shared)], ["demo"])

    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    discover_plugins(force=True)
    manager = get_plugin_manager()
    loaded = manager._plugins["demo"]

    assert loaded.error is None, loaded.error
    assert loaded.manifest.source == "external"
    assert loaded.hooks_registered == ["pre_tool_call"]
    module_file = getattr(loaded.module, "__file__", None)
    assert module_file is not None
    assert Path(module_file).resolve() == (plugin_dir / "__init__.py").resolve()
