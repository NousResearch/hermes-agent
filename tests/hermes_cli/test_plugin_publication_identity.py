"""The first activation has the same isolation guarantees as every later generation."""

import base64
import gc
import hashlib
import json
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

from hermes_cli import plugins, plugins_loader
from hermes_cli.plugins_revision import activate_published, published_sources, reconcile_publications
from pm.store import tree_digest
from tools.registry import registry


def test_failed_module_creation_releases_frozen_import_path(tmp_path, monkeypatch):
    (tmp_path / "__init__.py").touch()

    def refuse_creation(self, spec):
        raise ImportError("module creation refused")

    monkeypatch.setattr(plugins_loader._FrozenSource, "create_module", refuse_creation)
    with pytest.raises(ImportError, match="module creation refused"):
        plugins_loader.load_package(tmp_path, "frozen_refused", category=True)
    assert not any(key.startswith(str(tmp_path)) for key in sys.path_importer_cache)


def test_frozen_import_path_only_resolves_its_own_package(tmp_path):
    (tmp_path / "__init__.py").touch()
    (tmp_path / "helper.py").touch()
    package = plugins_loader.load_package(tmp_path, "frozen_owner", category=True)
    try:
        name = package.__name__
        assert PathFinder.find_spec(name + ".helper", package.__path__) is not None
        other = name.replace("owner", "other")
        assert PathFinder.find_spec(other + ".helper", package.__path__) is None
        assert PathFinder.find_spec(name + "helper", package.__path__) is None
    finally:
        plugins_loader._evict_modules(package.__name__)


def _publish(root: Path, name: str, version: int, extra: str = "", *, requires: str = "") -> None:
    directory = root / name
    directory.mkdir(exist_ok=True)
    (directory / "plugin.yaml").write_text(f"name: {name}\nversion: '1.{version}'\n", encoding="utf-8")
    (directory / "helper.py").write_text(f"VERSION = {version}\n")
    (directory / "__init__.py").write_text(
        "handles = []\n"
        "def handler(args):\n    from .helper import VERSION\n    return VERSION\n"
        "def register(ctx):\n"
        f"    for name in ('{name}_one', '{name}_two'):\n"
        f"        handles.append(ctx.register_tool(name, '{name}', {{'name': name}}, handler{requires}))\n"
        + extra, encoding="utf-8",
    )
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes()) if index.exists() else {}
    records[name] = {"generation": version, "published_digest": tree_digest(directory)}
    index.write_text(json.dumps(records), encoding="utf-8")


@pytest.fixture
def active(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [reload_alpha, reload_beta]\n  isolation: in_process\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])
    for name in ("reload_alpha", "reload_beta"):
        _publish(root, name, 1)
    manager = plugins.PluginManager()
    try:
        manager.discover_and_load()
        assert registry.get_entry("reload_alpha_one")
        yield manager, root
    finally:
        manager.unload()


@pytest.mark.parametrize("broken", [False, True])
def test_first_generation_lazy_import(active, broken):
    manager, root = active
    previous = registry.get_entry("reload_alpha_one")
    extra = "    raise RuntimeError('broken candidate')\n" if broken else ""
    _publish(root, "reload_alpha", 2, extra)
    assert bool(manager.reload_changed_plugins({"reload_alpha"})) != broken
    assert previous.handler({}) == 1
    assert registry.get_entry("reload_alpha_one").handler({}) == (1 if broken else 2)


def test_nested_force_supersedes_the_outer_sweeps_remaining_packages(active, tmp_path, monkeypatch):
    manager, root = active
    calls = tmp_path / "beta-registrations"

    def publish_beta(version):
        _publish(root, "reload_beta", version,
                 f"    with open({str(calls)!r}, 'a') as log:\n        log.write('{version}\\n')\n")

    publish_beta(2)
    load = manager._load_plugin

    def load_and_rescan(manifest):
        load(manifest)
        if manifest.name == "reload_alpha":
            # The first activation completed, but the outer sweep still has beta V2 queued.
            # Let the nested sweep perform real registration, without recursively entering this hook.
            monkeypatch.setattr(manager, "_load_plugin", load)
            publish_beta(3)
            manager.discover_and_load(force=True)

    monkeypatch.setattr(manager, "_load_plugin", load_and_rescan)
    manager.discover_and_load(force=True)
    assert calls.read_text().splitlines() == ["3"]
    assert manager._plugins["reload_beta"].manifest.version == "1.3"
    beta = registry.get_entry("reload_beta_one")
    assert beta is not None and beta.handler({}) == 3


def test_force_reload_pins_managed_sources_before_unload_callbacks(active):
    manager, root = active
    _publish(root, "reload_alpha", 2)
    # Teardown can take long enough for another publisher to finish. Make this
    # deterministic by advancing the real receipt from an actual unload callback.
    ctx = plugins.PluginContext(manager._plugins["reload_beta"].manifest, manager)
    ctx.on_unload(lambda: _publish(root, "reload_alpha", 3))
    manager.discover_and_load(force=True)
    assert json.loads((root / ".install-metadata.json").read_bytes())["reload_alpha"]["generation"] == 3
    pinned = registry.get_entry("reload_alpha_one")
    assert pinned is not None and pinned.handler({}) == 2
    assert manager._plugins["reload_alpha"].manifest.version == "1.2"
    beta = registry.get_entry("reload_beta_one")
    assert beta is not None and beta.handler({}) == 1
    reconcile_publications(manager, audit=False)
    current = registry.get_entry("reload_alpha_one")
    assert current is not None and current.handler({}) == 3
    assert pinned.handler({}) == 2


@pytest.mark.parametrize("fault", ["drift", "native", "repaired_during_unload"])
def test_force_reload_isolates_unreadable_package_from_healthy_update(active, tmp_path, fault):
    manager, root = active
    marker = tmp_path / "executed"
    alpha = root / "reload_alpha"
    if fault == "native":
        (alpha / "extension.pyd").write_bytes(b"unsupported native extension")
    _publish(root, "reload_alpha", 2, f"    from pathlib import Path\n    Path({str(marker)!r}).touch()\n")
    if fault != "native":
        helper = alpha / "helper.py"
        original = helper.read_bytes()
        helper.write_text("VERSION = 999\n")
        if fault == "repaired_during_unload":
            # Only the next scan may reconsider a package rejected during staging.
            def repair():
                helper.write_bytes(original)

            ctx = plugins.PluginContext(manager._plugins["reload_beta"].manifest, manager)
            ctx.on_unload(repair)
    _publish(root, "reload_beta", 2)
    manager.discover_and_load(force=True)
    beta = registry.get_entry("reload_beta_one")
    assert beta is not None and beta.handler({}) == 2
    assert registry.get_entry("reload_alpha_one") is None
    assert not marker.exists()
    assert [p.manifest.name for p in manager.failed_loads()] == ["reload_alpha"]
    if fault == "repaired_during_unload":
        manager.discover_and_load(force=True)
        repaired = registry.get_entry("reload_alpha_one")
        assert repaired is not None and repaired.handler({}) == 2
        assert marker.exists()


def test_publication_during_failed_staging_preserves_both_live_plugins(active, monkeypatch):
    manager, root = active
    alpha = registry.get_entry("reload_alpha_one")
    beta = registry.get_entry("reload_beta_one")
    assert alpha is not None and beta is not None
    (root / "reload_alpha" / "helper.py").write_text("VERSION = 999\n")

    def publish_during_staging(directory, record, version):
        # A real receipt change during a local read failure invalidates the entire scan.
        if directory == root / "reload_alpha":
            _publish(root, "reload_beta", 2)
        return published_sources(directory, record, version)

    monkeypatch.setattr(plugins_loader, "published_sources", publish_during_staging)
    with pytest.raises(BlockingIOError):
        manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one") is alpha
    assert registry.get_entry("reload_beta_one") is beta
    assert alpha.handler({}) == beta.handler({}) == 1


def test_manifest_only_update(active):
    manager, root = active
    directory = root / "reload_alpha"
    (directory / "plugin.yaml").write_text("name: reload_alpha\nversion: '1.2'\n")
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes())
    records["reload_alpha"] = {"generation": 2, "published_digest": tree_digest(directory)}
    index.write_text(json.dumps(records))
    reconcile_publications(manager, audit=True)
    assert activate_published(manager, "reload_alpha")
    assert manager._plugins["reload_alpha"].manifest.version == "1.2"


def test_reject_changed_env(active):
    manager, root = active
    _publish(root, "reload_alpha", 2, requires=", requires_env=['SPECIAL_KEY']")
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one").handler({}) == 1


def test_archive_and_discarded_cache_use_the_same_generation(tmp_path):
    _publish(tmp_path, "example", 1)
    root = tmp_path / "example"
    contents = {p.name: p.read_bytes() for p in root.glob("*.py")}
    version = (1, tree_digest(root))
    archive = root / "__pycache__" / "hermes-sources.json"
    archive.parent.mkdir()
    archive.write_text(json.dumps({k: base64.b64encode(v).decode() for k, v in contents.items()}))
    record = {"source_archive": hashlib.sha256(archive.read_bytes()).hexdigest()}
    assert published_sources(root, record, version) == contents
    archive.write_text("{}")
    assert published_sources(root, record, version) == contents
    archive.unlink()
    assert published_sources(root, record, version) == contents
    (root / "helper.py").write_text("VERSION = 2")
    with pytest.raises(ImportError):
        published_sources(root, record, version)


def test_first_install_waits_for_commit_even_without_an_index(tmp_path, monkeypatch):
    from pm import paths
    from pm.environments import install_state_dir

    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])
    _publish(root, "reload_alpha", 1)
    (root / ".install-metadata.json").unlink()
    state = install_state_dir(paths.repo_root())
    assert state.is_relative_to(home)
    state.mkdir(parents=True, exist_ok=True)
    (state / "publication.json").write_text("{}")
    manager = plugins.PluginManager()
    with pytest.raises(BlockingIOError):
        manager.discover_and_load()
    assert registry.get_entry("reload_alpha_one") is None


def test_explicit_activation_retries_a_failed_load_of_the_same_generation(active, tmp_path, monkeypatch):
    from hermes_cli.plugins_activation import go_live_outcome

    manager, root = active
    ready = tmp_path / "ready"
    _publish(root, "reload_alpha", 2, f"""    from pathlib import Path
    if not Path({str(ready)!r}).exists():
        raise RuntimeError('not ready')
""")
    manager.discover_and_load(force=True)
    assert [p.manifest.name for p in manager.failed_loads()] == ["reload_alpha"]
    assert registry.get_entry("reload_alpha_one") is None

    ready.touch()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    _, failed = go_live_outcome("reload_alpha")
    assert not failed
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_retained_first_generation_handler_across_forced_discovery(active):
    manager, root = active
    old_entry = registry.get_entry("reload_alpha_one")
    assert old_entry is not None
    old_mod = manager._plugins["reload_alpha"].module.__name__
    assert old_mod in sys.modules
    assert any(old_mod in key for key in sys.path_importer_cache)

    _publish(root, "reload_alpha", 2)
    manager.discover_and_load(force=True)
    new_mod = manager._plugins["reload_alpha"].module.__name__
    assert old_mod != new_mod
    assert old_entry.handler({}) == 1
    assert registry.get_entry("reload_alpha_one").handler({}) == 2

    del old_entry
    gc.collect()
    assert old_mod not in sys.modules
    assert not any(old_mod in key for key in sys.path_importer_cache)


def test_forced_discovery_same_generation_isolates_retained_handler(active):
    manager, _root = active
    old_entry = registry.get_entry("reload_alpha_one")
    assert old_entry is not None
    old_mod = manager._plugins["reload_alpha"].module.__name__
    sys.modules[old_mod].DIRTY = True

    manager.discover_and_load(force=True)
    new_mod = manager._plugins["reload_alpha"].module.__name__
    assert old_mod != new_mod
    assert not hasattr(sys.modules[new_mod], "DIRTY")
    assert old_entry.handler({}) == 1
    assert registry.get_entry("reload_alpha_one").handler({}) == 1

    del old_entry
    gc.collect()
    assert old_mod not in sys.modules
    assert not any(old_mod in key for key in sys.path_importer_cache)


def test_forced_discovery_preserves_override_policy_and_hot_reload(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "plugins:\n"
        "  enabled: [reload_alpha, reload_override]\n"
        "  isolation: in_process\n"
        "  entries:\n"
        "    reload_override:\n"
        "      allow_tool_override: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])

    builtin_name = "test_builtin_override_target"
    registry.register(
        name=builtin_name,
        toolset="core",
        schema={"name": builtin_name},
        handler=lambda args: 0,
    )
    _publish(root, "reload_alpha", 1)
    _publish(
        root,
        "reload_override",
        1,
        extra=f"    handles.append(ctx.register_tool({builtin_name!r}, 'reload_override', {{'name': {builtin_name!r}}}, handler, override=True))\n",
    )
    manager = plugins.PluginManager()
    try:
        manager.discover_and_load()
        assert registry.get_entry(builtin_name).handler({}) == 1

        _publish(root, "reload_alpha", 2)
        _publish(
            root,
            "reload_override",
            2,
            extra=f"    handles.append(ctx.register_tool({builtin_name!r}, 'reload_override', {{'name': {builtin_name!r}}}, handler, override=True))\n",
        )
        manager.discover_and_load(force=True)
        assert registry.get_entry(builtin_name).handler({}) == 2
        assert registry.get_entry("reload_alpha_one").handler({}) == 2

        _publish(root, "reload_alpha", 3)
        assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
        assert registry.get_entry("reload_alpha_one").handler({}) == 3
        gen3_mod = manager._plugins["reload_alpha"].module.__name__
        assert gen3_mod.count("__attempt_") == 1
        assert gen3_mod.count("__rev_") == 1
    finally:
        manager.unload()
        registry.deregister(builtin_name)


def test_evict_home_modules_clears_versioned_bare_packages(active):
    manager, _root = active
    mod_name = manager._plugins["reload_alpha"].module.__name__
    assert "__attempt_" in mod_name and "__rev_" in mod_name
    assert mod_name in sys.modules
    assert any(mod_name in key for key in sys.path_importer_cache)

    plugins_loader.evict_home_modules(manager.scope_key)
    assert mod_name not in sys.modules
    assert not any(mod_name in key for key in sys.path_importer_cache)


def test_failed_forced_discovery_evicts_failed_attempt_module(active):
    manager, root = active
    old_entry = registry.get_entry("reload_alpha_one")
    assert old_entry is not None
    old_mod = manager._plugins["reload_alpha"].module.__name__

    _publish(root, "reload_alpha", 2, extra="    raise RuntimeError('gen2 failed')\n")
    manager.discover_and_load(force=True)
    assert [p.manifest.name for p in manager.failed_loads()] == ["reload_alpha"]
    failed_mod = manager._plugins["reload_alpha"].module.__name__
    assert failed_mod != old_mod
    assert failed_mod not in sys.modules
    assert not any(failed_mod in key for key in sys.path_importer_cache)
    assert old_entry.handler({}) == 1

    del old_entry
    gc.collect()
    assert old_mod not in sys.modules
    assert not any(old_mod in key for key in sys.path_importer_cache)
