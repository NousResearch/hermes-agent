"""``plugins.extra_paths``: config-driven plugin roots outside the Hermes home.

Covers the two accepted shapes, the opt-in gate, precedence against the user directory,
and the guards that keep an extra path from usurping a bundled plugin or a
category-owned kind.
"""

from __future__ import annotations

import textwrap

import pytest

from hermes_cli import plugins_discovery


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


