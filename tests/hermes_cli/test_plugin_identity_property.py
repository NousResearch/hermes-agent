"""Property: every reader of ``plugins.enabled`` / ``plugins.disabled`` gives the loader's verdict.

One rule (``hermes_cli.plugin_identity``) decides whether a list names a plugin. The corpus draws both lists
from a plugin's every spelling (catalog name, and for a plugin that left core its bundled key and old manifest
name), case variants, blank entries, a nested ``team/<x>`` key and unrelated names, over installed-tree shapes
(the catalog copy, a fork at the core-era path, a flat fork, nested copies, a folder that cannot be read, a
flat folder claiming a bundled plugin's key from another directory name), for every plugin that left core on
this tree, a plugin core never shipped and a bundled one. It asserts that the loader's gate (``gate_manifest``
over discovery's own scan and winner rule), PM's dependency selection, the default-plugin installer's
``_settled``, the left-core migrator's ``_installed_for_good`` and ``hermes plugins`` status agree per tree,
and that an update evicting one selected tree leaves every other tree's verdict as it was.
A counterexample a reviewer finds joins ``_SHAPES`` / ``_spellings`` / ``known``.

A second corpus draws whole homes whose plugins declare old names (``aliases.names``) from one small pool of names,
so that an alias meets every other kind of name: PM and the loader give each tree the same two sets of entries.
"""

from __future__ import annotations

import json
import os
import random
import stat
import tempfile
from pathlib import Path

import pytest
from hypothesis import example, given, settings, strategies as st

import pm.plugins_state as pstate

_CASES = 120
_BUNDLED = "disk-cleanup"  # a flat bundled plugin: the key an impostor folder claims


def _plugins() -> list[str]:
    """Every plugin that left core on this tree, one core never shipped, and a bundled one."""
    from hermes_cli.left_core_migration import LEFT_CORE
    return [*dict.fromkeys(f.plugin for f in LEFT_CORE), "acme-tool", _BUNDLED]


def _old_names(plugin: str) -> list[str]:
    from hermes_cli.left_core_migration import LEFT_CORE
    return [n for f in LEFT_CORE if f.plugin == plugin for n in (f.plugin_key, *f.plugin_names) if n]


def _spellings(p: str) -> list[str]:
    return [p, *_old_names(p), p.upper(), p.title(), *(n.upper() for n in _old_names(p)), "", "  ",
            f"team/{p}", f"my-{p}", f"{p}-team", "unrelated", f" {p}"]


# (relative dir, manifest name) per tree; ``{p}`` is the plugin's catalog name, ``{old}`` its first core-era key
# (``old-{p}`` for a plugin core never shipped). A ``None`` name is a tree without a manifest; a trailing ``!``
# marks a folder nobody can read.
_SHAPES = {
    "catalog": [("{p}", "{p}")],
    "fork-at-core-path": [("platforms/{p}", "my-{p}")],
    "flat-fork": [("{p}", "my-{p}")],
    "nested-renamed": [("team/{p}", "{p}-team")],
    "nested-same-name": [("team/{p}", "{p}")],
    "catalog+fork": [("{p}", "{p}"), ("platforms/{p}", "my-{p}")],
    "catalog+nested": [("{p}", "{p}"), ("team/{p}", "{p}-team")],
    "catalog+nested-same-name": [("{p}", "{p}"), ("team/{p}", "{p}")],
    "manifestless": [("{p}", None)],
    "catalog+unreadable": [("{p}", "{p}"), ("zz-broken!", "zz-broken")],
    "impostor": [("other-{p}", "{p}")],
    # The home's own manifest-less dir at the core-era key beside the catalog copy: PM selects the own dir by its
    # path, never in place of the catalog tree the loader loads under that key.
    "catalog+own-dir-at-old-key": [("{p}", "{p}"), ("{old}", None)],
}


def _install(home: Path, shape: str, plugin: str) -> list[Path]:
    trees = []
    old = (_old_names(plugin) or [f"old-{plugin}"])[0]
    for rel, name in _SHAPES[shape]:
        tree = home / "plugins" / rel.format(p=plugin, old=old).rstrip("!")
        tree.mkdir(parents=True, exist_ok=True)
        if name is not None:
            (tree / "plugin.yaml").write_text(f"name: {name.format(p=plugin)}\n", encoding="utf-8")
        (tree / "__init__.py").write_text("", encoding="utf-8")
        if rel.endswith("!"):
            tree.chmod(0)
        trees.append(tree)
    return trees


def _loader_verdicts(home: Path, enabled: list, disabled: list) -> dict[Path, str]:
    """``load`` / ``disabled`` / ``off`` per user tree, by the plugin loader's gate over discovery's scan."""
    from hermes_cli.plugins_discovery import (
        IN_BOTH_LISTS, collect_directory_manifests, gate_manifest, resolve_manifest_winners,
    )
    verdicts = {}
    winners = resolve_manifest_winners(collect_directory_manifests(home))
    for manifest in winners.values():
        if manifest.source != "user":
            continue
        gate = gate_manifest(manifest, set(disabled), set(enabled), frozenset(winners))
        verdicts[Path(str(manifest.path))] = ("load" if gate.action == "load" else
                                         "disabled" if gate.error in ("disabled via config", IN_BOTH_LISTS) else "off")
    return verdicts


def _case(rng: random.Random, plugin: str) -> tuple[str, list, list]:
    names = _spellings(plugin)
    return (rng.choice(sorted(_SHAPES)), rng.sample(names, rng.randint(0, 4)), rng.sample(names, rng.randint(0, 3)))


def _evicted(entries: list, tree: Path) -> tuple[list, list]:
    """``plugins.enabled`` / ``plugins.disabled`` after an update evicts *tree* alone (``PluginEviction``)."""
    import hermes_yaml as yaml
    from pm.plugin_eviction import PluginEviction
    edit = PluginEviction(entries, {tree.resolve(): "fixture: does not build"}, configs=())
    _path, _previous, proposed = edit.edits[0]
    plugins = (yaml.safe_load(proposed.decode("utf-8")) or {}).get("plugins") or {}
    return list(plugins.get("enabled") or []), list(plugins.get("disabled") or [])


def _check(home: Path, row, entry, plugin: str, enabled: list, disabled: list, trees: list) -> list:
    from hermes_cli import default_plugins, plugins_cmd
    from hermes_cli.left_core_migration import homes as lcm_homes
    from hermes_cli.memory_provider_migration import _failure_stamp
    from hermes_cli.plugin_identity import installed_trees, registry_key
    from hermes_cli.plugins_discovery import scan_directory
    from hermes_cli.plugins_manifest import manifest_key
    from pm.workspace import enabled_plugin_entries
    failures = []
    loader = _loader_verdicts(home, enabled, disabled)
    # A tree discovery does not read (no manifest) has no loader verdict; PM resolves it by path.
    by_path = {tree for tree in trees if os.access(tree, os.R_OK) and not (tree / "plugin.yaml").exists()}
    entries = enabled_plugin_entries()
    # Each selected dir as the tree it is (a case-insensitive filesystem reaches one tree by several spellings).
    pm_selected = {next((t for t in trees if os.path.samefile(t, plugin_dir)), plugin_dir)
                   for _d, _n, plugin_dir in entries if plugin_dir.is_relative_to(home / "plugins")} - by_path
    expected_pm = {tree for tree, verdict in loader.items() if verdict == "load"}
    if pm_selected != expected_pm:
        failures.append(("pm", sorted(map(str, pm_selected)), sorted(map(str, expected_pm))))
    for manifest in scan_directory(home / "plugins", "user"):
        if Path(str(manifest.path)) not in loader:
            continue  # an impostor discovery's winner rule drops: no status of its own
        status = plugins_cmd._plugin_status(manifest.name, set(enabled), set(disabled), key=manifest_key(manifest),
                                            source="user", dir_path=manifest.path)
        want = {"load": "enabled", "disabled": "disabled", "off": "not enabled"}[loader[Path(str(manifest.path))]]
        if status != want:
            failures.append(("hermes plugins", manifest.path, status, want))
    identities = installed_trees(home / "plugins")
    for tree in sorted(pm_selected):
        after = _loader_verdicts(home, *_evicted(entries, tree))
        # Its registry key is the one entry an update can disable it by; a tree that key names too goes with it.
        key = registry_key(home / "plugins", tree)
        others = {t: v for t, v in loader.items() if t != tree and not (t in identities and key in identities[t].deny)}
        if after.get(tree) == "load" or {t: after.get(t) for t in others} != others:
            failures.append(("eviction", str(tree), loader, after))
    catalog_tree = home / "plugins" / plugin
    if catalog_tree in loader:
        # Left unfinished by an automatic installer: only the user's own choice settles it.
        chose = loader[catalog_tree] != "off"
        stamp = _failure_stamp(home, default_plugins._attempt(entry.name))
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text("")
        if default_plugins._settled(home, entry) != chose:
            failures.append(("_settled", not chose))
        if row is not None:
            lcm_homes._placed(home, plugin).parent.mkdir(parents=True, exist_ok=True)
            lcm_homes._placed(home, plugin).write_text("")
            if lcm_homes._installed_for_good(home, plugin) != chose:
                failures.append(("_installed_for_good", not chose))
    return failures


@pytest.fixture(scope="module")
def _bundled_manifest_cache():
    return {}


@pytest.mark.platforms("posix")  # a mode-000 folder is unreadable only on POSIX
@pytest.mark.parametrize("plugin", _plugins())
def test_every_plugin_list_reader_gives_the_loaders_verdict(
    tmp_path, monkeypatch, plugin, _bundled_manifest_cache,
):
    import hermes_constants
    import hermes_yaml as yaml
    from hermes_cli import plugins as plugins_mod
    from hermes_cli import plugins_discovery
    from hermes_cli.left_core_migration import LEFT_CORE
    from hermes_cli.plugin_catalog import entry_from_mapping
    from hermes_cli.plugin_identity import one_bundled_walk

    bundled_root = plugins_mod.get_bundled_plugins_dir()
    real_scan = plugins_discovery.scan_directory

    def _cached_bundled_scan(directory, source, prefix="", depth=0, skip_names=None):
        if source == "bundled" and depth == 0 and prefix == "" and directory == bundled_root:
            key = (directory, frozenset(skip_names or ()))
            cached = _bundled_manifest_cache.get(key)
            if cached is None:
                cached = real_scan(directory, source, prefix=prefix, depth=depth, skip_names=skip_names)
                _bundled_manifest_cache[key] = cached
            return list(cached)
        return real_scan(directory, source, prefix=prefix, depth=depth, skip_names=skip_names)

    monkeypatch.setattr(plugins_discovery, "scan_directory", _cached_bundled_scan)

    row = next((f for f in LEFT_CORE if f.plugin == plugin), None)
    entry = entry_from_mapping({"name": plugin, "repo": "https://github.com/NousResearch/hermes-official-plugins",
                                "sha": "a" * 40, "description": "d", "maintainer": "NousResearch",
                                "tier": "official", "default": True}, plugin)
    rng = random.Random(f"plugin-identity-{plugin}")
    monkeypatch.setattr(pstate, "_profiles_root", lambda: tmp_path / "no-profiles")
    p, old = plugin, (_old_names(plugin) or [plugin])
    known = [  # review counterexamples
        ("catalog", [p], [""]), ("catalog", [p], ["  "]),  # a blank disable names nothing
        ("nested-renamed", [f"team/{p}"], [old[-1]]),  # a nested copy is judged by its own names
        ("fork-at-core-path", [old[0]], [old[-1]]), ("catalog+fork", [old[0]], [p]),  # a fork at the core-era path
        ("flat-fork", [p], []), ("catalog", [old[0].upper()], []),  # no case folding
        ("catalog+unreadable", [p], []), ("catalog+unreadable", [], []),  # an unreadable unrelated folder
        ("impostor", [p], []),  # a flat folder claiming a bundled key from another directory name
        ("catalog+nested-same-name", [p], []),  # evicting one of two same-named trees keeps the other on
        # the home's own dir at the core-era key never displaces the catalog plugin that key loads
        ("catalog+own-dir-at-old-key", [old[0]], []), ("catalog+own-dir-at-old-key", [old[0]], [p]),
    ]
    failures = []
    with one_bundled_walk():
        for i in range(_CASES):
            shape, enabled, disabled = known[i] if i < len(known) else _case(rng, plugin)
            home = tmp_path / f"case{i}"
            trees = _install(home, shape, plugin)
            (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": enabled, "disabled": disabled}}))
            monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda home=home: home)
            monkeypatch.setenv("HERMES_HOME", str(home))
            try:
                failures += [(shape, enabled, disabled, *f) for f in _check(home, row, entry, plugin, enabled, disabled, trees)]
            except Exception as exc:  # health: allow BLE001 -- a reader that raises is a counterexample, reported with its case
                failures.append((shape, enabled, disabled, "raised", repr(exc)))
            finally:
                for tree in trees:
                    tree.chmod(stat.S_IRWXU)
    assert not failures, (sorted({(f[0], f[3]) for f in failures}), failures[:3])


# The bundled plugins of a generated home: (dir, manifest name, old names). A small set, so that hundreds of homes
# are cheap; the corpus above runs over the real one.
_SMALL_BUNDLED = (
    (_BUNDLED, _BUNDLED, []), ("cron_providers/chronos", "chronos-cron", ["chronos"]),
    ("image_gen/fal", "fal-image", ["fal"]), ("video_gen/fal", "fal", []))
# Names every part of a generated plugin is drawn from: those bundled ones, a plugin that left core and its
# core-era name, and three free ones.
_POOL = (_BUNDLED, "chronos", "fal", "google-meet", "google_meet", "x", "y", "z")
_names = st.sampled_from(_POOL)
_trees = st.lists(
    st.tuples(st.sampled_from(["", "", "team/"]), _names, _names, st.lists(_names, max_size=3, unique=True),
              st.none() | _names),  # (category, folder, manifest name, old names, dashboard name)
    min_size=1, max_size=4, unique_by=lambda tree: tree[0] + tree[1],
    # A flat tree with a bundled plugin's name in a folder of another name is no override: PM and the loader treat it
    # differently, with or without old names.
).map(lambda trees: [tree for tree in trees if tree[0] or tree[1] == _BUNDLED or tree[2] != _BUNDLED]).filter(bool)
_entries = st.lists(st.sampled_from([*_POOL, *(f"team/{name}" for name in _POOL)]), max_size=4, unique=True)


def _write_manifest(tree: Path, name: str, aliases: list) -> None:
    tree.mkdir(parents=True)
    manifest = {"name": name, **({"aliases": {"names": aliases}} if aliases else {})}
    (tree / "plugin.yaml").write_text(json.dumps(manifest), encoding="utf-8")


def _loader_names(home: Path) -> dict[Path, tuple[frozenset, frozenset]]:
    """(allow, deny) of every user tree, from the loader's manifests."""
    from hermes_cli.plugin_identity import keyed_identity, list_names
    from hermes_cli.plugins_discovery import alias_scope, collect_directory_manifests, resolve_manifest_winners
    winners = resolve_manifest_winners(collect_directory_manifests(home))
    scope = alias_scope(winners.values(), ["any"])
    names = {Path(str(m.path)): list_names(keyed_identity(key, m.name, frozenset(winners)), scope.of(key))
             for key, m in winners.items() if m.source == "user"}
    return {tree: (n.allow, n.deny) for tree, n in names.items()}


@settings(max_examples=120)
@given(trees=_trees, enabled=_entries, disabled=_entries)
@example(trees=[("", "x", "y", [], None), ("", "z", "z", ["x"], None)], enabled=["x"], disabled=[])  # a folder name
@example(trees=[("", "y", "y", ["x"], None), ("", "z", "z", [], "x")], enabled=["x"], disabled=[])  # a dashboard name
@example(trees=[("team/", "y", "x", [], None), ("", "z", "z", ["x"], None)], enabled=["x"], disabled=["x"])
@example(trees=[("", "y", "y", ["chronos"], None)], enabled=["chronos"], disabled=[])  # a bundled cron provider's folder
def test_old_names_mean_the_same_to_pm_and_to_the_loader(trees, enabled, disabled):
    from hermes_cli import plugins_cmd
    from hermes_cli.plugin_identity import home_alias_uses, installed_trees, registry_key, tree_alias_use
    from pm.workspace import enabled_plugin_entries
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        home = Path(tmp) / "home"
        for rel, name, aliases in _SMALL_BUNDLED:
            _write_manifest(Path(tmp) / "bundled" / rel, name, aliases)
        patch.setenv("HERMES_BUNDLED_PLUGINS", str(Path(tmp) / "bundled"))
        for category, folder, name, aliases, dashboard in trees:
            tree = home / "plugins" / category / folder
            _write_manifest(tree, name, aliases)
            if dashboard is not None:
                (tree / "dashboard").mkdir()
                (tree / "dashboard" / "manifest.json").write_text(json.dumps({"name": dashboard}), encoding="utf-8")
        (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": enabled, "disabled": disabled}}))
        patch.setattr("hermes_constants.get_default_hermes_root", lambda: home)
        patch.setattr(pstate, "_profiles_root", lambda: Path(tmp) / "no-profiles")
        patch.setenv("HERMES_HOME", str(home))
        plugins_dir = home / "plugins"
        pm = installed_trees(plugins_dir)
        loader = _loader_names(home)
        assert {tree: (names.allow, names.deny) for tree, names in pm.items()} == loader
        uses = home_alias_uses(plugins_dir)
        for tree, names in pm.items():
            assert names.own <= names.allow <= names.deny
            assert tree_alias_use(plugins_dir, tree) == uses.get(tree, tree_alias_use(plugins_dir, plugins_dir / "none"))
        # An entry turns on at most the plugins that have it as a name of their own, or the one it is an old name of.
        for entry in enabled:
            by_old_name = [tree for tree, names in pm.items() if entry in names.allow - names.own]
            assert len(by_old_name) + any(entry in names.own for names in pm.values()) <= 1
        on = {tree for tree, (allow, deny) in loader.items() if allow & set(enabled) and not deny & set(disabled)}
        entries = [entry for entry in enabled_plugin_entries() if entry[2].is_relative_to(plugins_dir)]
        assert {tree for _home, _name, tree in entries} == on
        for tree in pm:
            key = registry_key(plugins_dir, tree)
            row = next(row for row in plugins_cmd._discover_all_plugins() if row[4] == tree)
            status = plugins_cmd._plugin_status(row[0], set(enabled), set(disabled), key=key, source="user", dir_path=tree)
            assert (status == "enabled") == (tree in on)
        for tree in on:  # an update that evicts one tree changes no other one, except by that tree's own key
            after_enabled, after_disabled = (set(names) for names in _evicted(entries, tree))
            left = {t for t, (allow, deny) in loader.items() if allow & after_enabled and not deny & after_disabled}
            key = registry_key(plugins_dir, tree)
            assert left == {t for t in on if t != tree and key not in pm[t].deny}


@settings(max_examples=60)
@given(trees=_trees)
def test_a_home_without_old_names_has_one_set_of_entries_per_plugin(trees):
    """Nothing but a declared alias can make the two lists differ, whatever folders and dashboards are called."""
    from hermes_cli.plugin_identity import home_alias_uses, installed_trees
    with tempfile.TemporaryDirectory() as tmp:
        for category, folder, name, _aliases, _dashboard in trees:
            _write_manifest(Path(tmp) / category / folder, name, [])
        assert all(names.own == names.allow == names.deny for names in installed_trees(Path(tmp)).values())
        assert home_alias_uses(Path(tmp)) == {}
