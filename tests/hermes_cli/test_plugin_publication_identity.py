"""The first activation has the same isolation guarantees as every later generation."""

import gc
import importlib
import json
import os
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import plugins, plugins_loader
from hermes_cli.plugins_revision import activate_published, installed_sources, reconcile_publications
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
        frozen, installed = package.__path__
        assert PathFinder.find_spec(other + ".helper", [frozen]) is None
        assert PathFinder.find_spec(name + "helper", [frozen]) is None
        assert installed == str(tmp_path)  # only for data files: the frozen entry answers for every module first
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


@pytest.mark.parametrize("damaged", [b"{broken", b'{"reload_alpha": "\xff"}', b"[]"], ids=["json", "utf8", "shape"])
def test_a_damaged_install_index_does_not_stop_plugins_from_loading(active, damaged):
    """The index only attests versions. Losing it must cost hot replacement, never the plugins themselves."""
    manager, root = active
    (root / ".install-metadata.json").write_bytes(damaged)
    (root / "reload_alpha" / "helper.py").write_text("VERSION = 22\n", encoding="utf-8")

    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 22

    fresh = plugins.PluginManager()
    try:
        fresh.discover_and_load()
        assert {k for k, p in fresh._plugins.items() if p.enabled and not p.error} == {"reload_alpha", "reload_beta"}
    finally:
        fresh.unload()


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
def test_force_reload_runs_unattested_code_as_staged_beside_a_healthy_update(active, fault):
    manager, root = active
    alpha = root / "reload_alpha"
    if fault == "native":
        (alpha / "extension.pyd").write_bytes(b"unsupported native extension")
    _publish(root, "reload_alpha", 2)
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
    # Code that is not the published code runs as it was when the sweep staged it, without hot replacement.
    assert registry.get_entry("reload_alpha_one").handler({}) == (2 if fault == "native" else 999)
    assert manager._plugins["reload_alpha"].publication is None
    assert manager.failed_loads() == []
    if fault == "repaired_during_unload":
        manager.discover_and_load(force=True)
        assert registry.get_entry("reload_alpha_one").handler({}) == 2
        assert manager._plugins["reload_alpha"].publication is not None


def test_publication_during_failed_staging_preserves_both_live_plugins(active, monkeypatch):
    manager, root = active
    alpha = registry.get_entry("reload_alpha_one")
    beta = registry.get_entry("reload_beta_one")
    assert alpha is not None and beta is not None
    (root / "reload_alpha" / "helper.py").write_text("VERSION = 999\n")

    def publish_during_staging(directory, version):
        # A real receipt change during a local read failure invalidates the entire scan.
        if directory == root / "reload_alpha":
            _publish(root, "reload_beta", 2)
        return installed_sources(directory, version)

    monkeypatch.setattr(plugins_loader, "installed_sources", publish_during_staging)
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
    assert activate_published(manager, "reload_alpha")
    assert manager._plugins["reload_alpha"].manifest.version == "1.2"


def test_reject_changed_env(active):
    manager, root = active
    _publish(root, "reload_alpha", 2, requires=", requires_env=['SPECIAL_KEY']")
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one").handler({}) == 1


def _tools_after_start(root: Path) -> tuple[plugins.PluginManager, dict]:
    """A new process: load everything under *root* and call each tool once."""
    manager = plugins.PluginManager()
    try:
        manager.discover_and_load()
        names = sorted(manager._plugin_tool_names)
        return manager, {n: registry.get_entry(n, scope=manager.scope_key).handler({}) for n in names}
    finally:
        manager.unload()


@pytest.mark.parametrize("change, value", [("data", 1), ("edit", 101), ("linked_readme", 1), ("native", 1)])
def test_a_changed_plugin_directory_still_loads_its_current_code(active, change, value):
    """Plugins store state in their directory and users patch installed code; a restart runs what is there."""
    _manager, root = active
    directory = root / "reload_alpha"
    if change == "data":
        (directory / "state.json").write_text("{}", encoding="utf-8")
    elif change == "edit":
        (directory / "helper.py").write_text("VERSION = 101\n", encoding="utf-8")
    elif change == "linked_readme":
        (directory / "README.zh.md").symlink_to("plugin.yaml")
    else:
        (directory / "extension.so").write_bytes(b"never imported")
    restarted, tools = _tools_after_start(root)
    assert tools["reload_alpha_one"] == value
    assert tools["reload_beta_one"] == 1
    assert restarted.failed_loads() == []


def test_a_managed_plugin_can_list_its_modules_and_read_packaged_data(active):
    _manager, root = active
    directory = root / "reload_alpha"
    (directory / "parts" / "nested").mkdir(parents=True)
    (directory / "parts" / "__init__.py").write_text("", encoding="utf-8")
    (directory / "parts" / "one.py").write_text("", encoding="utf-8")
    (directory / "parts" / "nested" / "__init__.py").write_text("", encoding="utf-8")
    (directory / "data").mkdir()
    (directory / "data" / "words.txt").write_text("hello", encoding="utf-8")
    _publish(root, "reload_alpha", 2)
    source = (directory / "__init__.py").read_text(encoding="utf-8").replace(
        "    from .helper import VERSION\n    return VERSION\n",
        "    import pkgutil\n    from importlib.resources import files\n    from . import parts\n"
        "    return ([m.name for m in pkgutil.iter_modules(parts.__path__)],\n"
        "            [m.name for m in pkgutil.walk_packages(parts.__path__, parts.__name__ + '.')] != [],\n"
        "            files(__package__ + '.data').joinpath('words.txt').read_text())\n")
    (directory / "__init__.py").write_text(source, encoding="utf-8")
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes())
    records["reload_alpha"]["published_digest"] = tree_digest(directory)
    index.write_text(json.dumps(records), encoding="utf-8")
    _restarted, tools = _tools_after_start(root)
    assert tools["reload_alpha_one"] == (["nested", "one"], True, "hello")


def test_a_hot_replacement_is_scanned_like_an_install(active, monkeypatch):
    from hermes_cli import plugins_cmd

    manager, root = active

    def block(*_args, **_kwargs):
        raise plugins_cmd.PluginOperationError("blocked by the scan")

    monkeypatch.setattr(plugins_cmd, "_scan_plugin_tree", block)
    _publish(root, "reload_alpha", 2)
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one").handler({}) == 1


def test_an_update_the_install_scan_flagged_still_goes_live_on_request(active, monkeypatch):
    """The owner accepted the findings at install time, so only an unasked reload may refuse them."""
    from hermes_cli import plugins_cmd

    manager, root = active

    def flagged(*_args, **_kwargs):
        raise plugins_cmd.PluginScanBlocked("caution")

    monkeypatch.setattr(plugins_cmd, "_scan_plugin_tree", flagged)
    _publish(root, "reload_alpha", 2)
    reconcile_publications(manager, audit=False)
    assert registry.get_entry("reload_alpha_one").handler({}) == 1
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_enabling_a_plugin_again_applies_a_revoked_override(active, monkeypatch):
    """Same published version, but the grant changed while it was off: register() has to run again."""
    from hermes_cli.plugins_activation import go_live_outcome

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    config = root.parent / "config.yaml"
    granted = config.read_text(encoding="utf-8") + (
        "  entries:\n    reload_alpha:\n      allow_tool_override: true\n")
    registry.register(name="stock_tool", toolset="stock", schema={"name": "stock_tool"}, handler=lambda args: "stock")
    try:
        config.write_text(granted, encoding="utf-8")
        _publish(root, "reload_alpha", 2,
                 "    ctx.register_tool('stock_tool', 'reload_alpha', {'name': 'stock_tool'}, handler, override=True)\n")
        manager.discover_and_load(force=True)
        assert registry.get_entry("stock_tool", scope=manager.scope_key).handler({}) == 2
        config.write_text(granted.replace("override: true", "override: false"), encoding="utf-8")
        go_live_outcome("reload_alpha")
        assert registry.get_entry("stock_tool", scope=manager.scope_key).handler({}) == "stock"
    finally:
        manager.unload()
        registry.deregister("stock_tool")


_COUNTER = (
    "import pickle\nfrom pathlib import Path\nfrom .parts.counter import Counter\n"
    "def handler(args):\n"
    "    state = Path(__file__).with_name('state.pkl')\n"
    "    counter = pickle.loads(state.read_bytes()) if state.exists() else Counter()\n"
    "    assert type(counter) is Counter\n"
    "    counter.n += 1\n    state.write_bytes(pickle.dumps(counter))\n    return counter.n\n"
    "def register(ctx):\n"
    "    ctx.register_tool('reload_alpha_one', 'reload_alpha', {'name': 'reload_alpha_one'}, handler)\n")


def _publish_counter(root: Path, generation: int) -> None:
    directory = root / "reload_alpha"
    (directory / "parts").mkdir(exist_ok=True)
    (directory / "parts" / "__init__.py").touch()
    (directory / "parts" / "counter.py").write_text("class Counter:\n    n = 0\n", encoding="utf-8")
    (directory / "__init__.py").write_text(_COUNTER + f"# {generation}\n", encoding="utf-8")
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes())
    records["reload_alpha"] = {"generation": generation, "published_digest": tree_digest(directory)}
    index.write_text(json.dumps(records), encoding="utf-8")


def test_a_plugin_reads_what_it_pickled_before_an_update_and_a_restart(active):
    """A pickle names its class's module, and every activation has another module name."""
    manager, root = active
    _publish_counter(root, 2)
    manager.discover_and_load(force=True)

    def call() -> int:
        return registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({})

    assert (call(), call()) == (1, 2)
    state = root / "reload_alpha" / "state.pkl"
    written = state.read_bytes()
    state.unlink()
    _publish_counter(root, 3)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    state.write_bytes(written)
    assert call() == 3
    manager.unload()
    _restarted, tools = _tools_after_start(root)
    assert tools["reload_alpha_one"] == 4


@pytest.mark.platforms("posix")
def test_an_update_that_adds_a_link_still_reads_earlier_pickles(active):
    """Linked packages use the ordinary importer, which has to answer for the earlier names as well."""
    manager, root = active
    _publish_counter(root, 2)
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 1
    written = (root / "reload_alpha" / "state.pkl").read_bytes()
    (root / "reload_alpha" / "state.pkl").unlink()
    (root / "reload_alpha" / "NOTES.md").symlink_to("plugin.yaml")
    _publish_counter(root, 3)
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    (root / "reload_alpha" / "state.pkl").write_bytes(written)
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 2


def test_reading_an_earlier_pickle_after_each_update_keeps_no_old_version(active):
    manager, root = active
    _publish_counter(root, 2)
    manager.discover_and_load(force=True)
    state = root / "reload_alpha" / "state.pkl"
    written, versions = b"", []
    for generation in range(3, 7):
        state.unlink(missing_ok=True)
        _publish_counter(root, generation)
        assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
        gc.collect()
        if written:
            state.write_bytes(written)
        registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({})
        written = state.read_bytes()
        versions.append(weakref.ref(manager._plugins["reload_alpha"].module))
    gc.collect()
    assert [version() is not None for version in versions] == [False, False, False, True]


@pytest.mark.parametrize("ending", ["", "    raise RuntimeError('broken candidate')\n"], ids=["loads", "fails"])
def test_a_live_update_calling_the_registry_directly_stays_in_its_profile_and_off_built_ins(active, ending):
    """The plugin's permission and profile are bound before its new code runs, not when it is published."""
    manager, root = active
    registry.register(name="stock_tool", toolset="stock", schema={"name": "stock_tool"}, handler=lambda args: "stock")
    try:
        _publish(root, "reload_alpha", 2,
                 "    from tools.registry import registry\n"
                 "    registry.register('stock_tool', 'stock', {'name': 'stock_tool'}, handler)\n"
                 "    registry.register('direct_tool', 'reload_alpha', {'name': 'direct_tool'}, handler)\n" + ending)
        assert bool(manager.reload_changed_plugins({"reload_alpha"})) != bool(ending)
        for scope in (manager.scope_key, "another-profile"):
            assert registry.get_entry("stock_tool", scope=scope).handler({}) == "stock"
        assert registry.get_entry("direct_tool", scope="another-profile") is None
        manager.unload()
        assert registry.get_entry("stock_tool").handler({}) == "stock"
        assert not [name for _scope, name in registry._plugin_override_policy if "reload_alpha" in name]
    finally:
        registry.deregister("stock_tool")
        registry.deregister("direct_tool", scope=manager.scope_key)


@pytest.mark.parametrize("has_python", [False, True], ids=["desktop-only", "broken-python"])
def test_only_a_plugin_with_python_code_can_fail_to_load_in_the_backend(active, monkeypatch, has_python):
    """A Desktop-only plugin has no backend half, so installing one must not ask for a restart."""
    from hermes_cli import plugins_activation

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_activation, "reload_running_gateway",
                        lambda **_kwargs: {"reloaded": True, "activations": []})
    _publish(root, "reload_alpha", 2, "    raise RuntimeError('broken')\n")
    if not has_python:
        (root / "reload_alpha" / "__init__.py").unlink()
        (root / "reload_alpha" / "helper.py").unlink()
        index = root / ".install-metadata.json"
        records = json.loads(index.read_bytes())
        records["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
        index.write_text(json.dumps(records), encoding="utf-8")
    manager.discover_and_load(force=True)
    result = plugins_activation.activate_plugin_now("reload_alpha")
    assert ("backend_error" in result, result["restart_required"]) == (has_python, has_python)


def test_a_plugin_named_like_another_ones_activation_is_not_taken_for_it(active):
    assert plugins_loader._stable_name("hermes_plugins.victim__rev_other") == "hermes_plugins.victim__rev_other"
    manager, root = active
    for name in ("reload_alpha", "reload_beta"):
        module = manager._plugins[name].module.__name__
        assert plugins_loader._stable_name(module).startswith(f"hermes_plugins.{name}")
        assert "__attempt_" not in plugins_loader._stable_name(module)
    _publish(root, "reload_alpha", 2)
    manager.reload_changed_plugins({"reload_alpha"})
    assert "__rev_" not in plugins_loader._stable_name(manager._plugins["reload_alpha"].module.__name__)


def test_an_earlier_name_never_reaches_another_plugin(active):
    manager, _root = active
    name = plugins_loader._stable_name(manager._plugins["reload_alpha"].module.__name__)
    other = plugins_loader._stable_name(manager._plugins["reload_beta"].module.__name__)
    assert importlib.import_module(f"{name}__attempt_{'0' * 32}").handles is manager._plugins["reload_alpha"].module.handles
    assert importlib.import_module(name) is manager._plugins["reload_alpha"].module
    assert importlib.import_module(f"{other}.helper").VERSION == 1
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"{name}_more")


def test_a_managed_plugin_imports_a_module_it_wrote_itself(active):
    manager, root = active
    directory = root / "reload_alpha"
    (directory / "templates").mkdir()
    (directory / "templates" / "skeleton.py").write_text("x = 1\n", encoding="utf-8")
    (directory / "templates" / "page.txt").write_text("page", encoding="utf-8")
    _publish(root, "reload_alpha", 2)
    manager.discover_and_load(force=True)
    package = manager._plugins["reload_alpha"].module.__name__
    (directory / "generated.py").write_text("VALUE = 7\n", encoding="utf-8")
    assert importlib.import_module(f"{package}.generated").VALUE == 7
    assert resources.files(f"{package}.templates").joinpath("page.txt").read_text(encoding="utf-8") == "page"


def test_a_large_data_file_only_costs_hot_replacement(active, monkeypatch):
    from hermes_cli import plugins_revision

    _manager, root = active
    monkeypatch.setattr(plugins_revision, "_MAX_ATTESTED_BYTES", 4096)
    (root / "reload_alpha" / "data.bin").write_bytes(b"0" * 8192)
    _publish(root, "reload_alpha", 2)
    sources, attested = plugins_revision.installed_sources(
        root / "reload_alpha", plugins_revision.publication_versions(root.parent)["reload_alpha"])
    assert "__init__.py" in sources and not attested
    _restarted, tools = _tools_after_start(root)
    assert tools["reload_alpha_one"] == 2


def test_a_receipt_only_vouches_for_the_plugin_in_its_own_home(active, tmp_path):
    manager, root = active
    manifest = manager._plugins["reload_alpha"].manifest
    record = json.loads((root / ".install-metadata.json").read_bytes())["reload_alpha"]
    assert manager._managed_package(manifest, record) is not None
    elsewhere = plugins.PluginManifest(name="reload_alpha", key="reload_alpha", source="user",
                                       path=str(tmp_path / "other" / "plugins" / "reload_alpha"))
    assert manager._managed_package(elsewhere, record) is None


def test_a_start_during_an_install_still_loads_plugins_and_a_reload_waits(tmp_path, monkeypatch):
    """Starting with no plugins would start without the ones that guard tool calls. Only a sweep that already
    has live plugins can wait for the install to commit."""
    from pm import paths
    from pm.environments import install_state_dir

    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])
    (home / "config.yaml").write_text("plugins:\n  enabled: [reload_alpha]\n  isolation: in_process\n", encoding="utf-8")
    guard = "    ctx.register_hook('pre_tool_call', lambda **kwargs: {'action': 'block', 'message': 'guarded'})\n"
    _publish(root, "reload_alpha", 1, guard)
    state = install_state_dir(paths.repo_root())
    assert state.is_relative_to(home)
    state.mkdir(parents=True, exist_ok=True)
    (state / "publication.json").write_text("{}")
    manager = plugins.PluginManager()
    try:
        manager.discover_and_load()
        assert "guarded" in str(manager.invoke_hook("pre_tool_call", tool_name="terminal", args={}))
        with pytest.raises(BlockingIOError):
            manager.discover_and_load(force=True)
        assert "guarded" in str(manager.invoke_hook("pre_tool_call", tool_name="terminal", args={}))
    finally:
        manager.unload()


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
    old = weakref.ref(manager._plugins["reload_alpha"].module)
    name = old().__name__
    old().DIRTY = True

    manager.discover_and_load(force=True)
    assert manager._plugins["reload_alpha"].module is sys.modules[name] is not old()  # same name, new import
    assert not hasattr(sys.modules[name], "DIRTY")
    assert old_entry.handler({}) == 1
    assert registry.get_entry("reload_alpha_one").handler({}) == 1

    del old_entry
    gc.collect()
    assert old() is None
    assert name in sys.modules and registry.get_entry("reload_alpha_one").handler({}) == 1


@pytest.mark.parametrize("how", ["activated", "background check"])
@pytest.mark.parametrize("release", ["plain", "broken"])
def test_an_update_after_a_revoked_override_does_not_keep_the_built_in_tool(active, monkeypatch, release, how):
    manager, root = active
    config = root.parent / "config.yaml"
    granted = ("plugins:\n  enabled: [reload_alpha]\n  entries:\n    reload_alpha:\n      allow_tool_override: true\n")
    config.write_text(granted, encoding="utf-8")
    registry.register(name="stock_tool", toolset="stock", schema={"name": "stock_tool"}, handler=lambda args: "stock")
    register = "    ctx.register_tool('stock_tool', 'stock', {'name': 'stock_tool'}, handler%s)\n"

    def served():
        return registry.get_entry("stock_tool", scope=manager.scope_key).handler({})

    try:
        _publish(root, "reload_alpha", 2, register % ", override=True")
        manager.discover_and_load(force=True)
        assert served() == 2
        config.write_text(granted.replace("override: true", "override: false"), encoding="utf-8")
        _publish(root, "reload_alpha", 3, register % "" if release == "plain" else "    raise RuntimeError('broken')\n")
        if how == "background check":
            reconcile_publications(manager, audit=False)
            assert served() == 2  # unchanged code until someone activates the update or restarts
        assert activate_published(manager, "reload_alpha") is None
        manager.discover_and_load(force=True)
        assert served() == "stock"
    finally:
        registry.deregister("stock_tool")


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
    assert "__rev_" in mod_name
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


_PLAIN_SDK_PLUGIN = """
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.tool
def remember():
    return "ok"
"""

_SDK_SETUP_PLUGIN = """
from pathlib import Path
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.setup
def start(ctx):
    if (Path(__file__).parents[2] / "signed-out").exists():
        raise RuntimeError("sign in again")
@plugin.tool
def remember():
    from .helper import VERSION
    return str(VERSION)
"""


def test_a_reactivation_that_fails_leaves_a_held_sdk_handler_its_lazy_imports(active):
    """An unchanged SDK plugin shares its module between activations, so a failed one must not evict it."""
    from tools.calls import handle_function_call

    manager, root = active
    _publish(root, "reload_alpha", 2)
    (root / "reload_alpha" / "__init__.py").write_text(_SDK_SETUP_PLUGIN, encoding="utf-8")
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes())
    records["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
    index.write_text(json.dumps(records), encoding="utf-8")
    manager.discover_and_load(force=True)
    assert not manager.failed_loads()
    held = registry.get_entry("remember", scope=manager.scope_key)
    before = str(held.handler({}))
    assert "2" in before
    (root.parent / "signed-out").touch()
    manager.discover_and_load(force=True)  # e.g. another plugin was enabled
    assert [p.manifest.name for p in manager.failed_loads()] == ["reload_alpha"]
    assert str(held.handler({})) == before

def test_a_new_release_of_an_sdk_plugin_lets_the_replaced_one_go(active):
    """Nothing holds the old release's handlers, so its modules (and what they keep) should not stay loaded."""
    manager, root = active

    def publish(version: int) -> None:
        _publish(root, "reload_alpha", version)
        (root / "reload_alpha" / "__init__.py").write_text(_PLAIN_SDK_PLUGIN, encoding="utf-8")
        index = root / ".install-metadata.json"
        records = json.loads(index.read_bytes())
        records["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
        index.write_text(json.dumps(records), encoding="utf-8")

    publish(2)
    manager.discover_and_load(force=True)
    replaced = manager._plugins["reload_alpha"].module.__name__
    publish(3)
    manager.discover_and_load(force=True)
    gc.collect()
    assert not manager.failed_loads()
    assert replaced not in sys.modules



_SDK_PLUGIN = """
from hermes_sdk import Plugin
from pathlib import Path
from uuid import uuid4
plugin = Plugin()
identity = uuid4().hex
notes = []
@plugin.setup
def connect(ctx):
    if Path(OFFLINE).exists():
        raise RuntimeError("service offline")
@plugin.tool
def remember():
    from .helper import VERSION
    notes.append(1)
    return f"{VERSION}:{identity}:{len(notes)}"
"""


@pytest.fixture
def sdk_plugin(active, tmp_path):
    """``publish(version)`` installs the SDK plugin, ``remember()`` returns its version, module identity and call
    count, and while ``offline`` exists its setup fails."""
    from types import SimpleNamespace

    from tools.calls import handle_function_call

    manager, root = active
    offline = tmp_path / "offline"

    def publish(version: int) -> None:
        _publish(root, "reload_alpha", version)
        (root / "reload_alpha" / "__init__.py").write_text(
            f"OFFLINE = {str(offline)!r}\n{_SDK_PLUGIN}", encoding="utf-8")
        index = root / ".install-metadata.json"
        records = json.loads(index.read_bytes())
        records["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
        index.write_text(json.dumps(records), encoding="utf-8")

    def remember() -> list[str]:
        assert not manager.failed_loads()
        return handle_function_call("remember", {}).split(":")

    publish(2)
    manager.discover_and_load(force=True)
    return SimpleNamespace(manager=manager, root=root, publish=publish, remember=remember, offline=offline)


def test_an_installed_sdk_plugin_keeps_its_module_until_its_own_code_changes(sdk_plugin):
    """Turning another plugin on or off must not empty what an unchanged plugin holds in memory."""
    _version, identity, _count = sdk_plugin.remember()
    for count in ("2", "3", "4"):
        sdk_plugin.manager.discover_and_load(force=True)
        assert sdk_plugin.remember() == ["2", identity, count]
    sdk_plugin.publish(3)
    sdk_plugin.manager.discover_and_load(force=True)
    version, replacement, count = sdk_plugin.remember()
    assert (version, count) == ("3", "1") and replacement != identity


def test_a_setup_that_fails_once_does_not_empty_an_installed_sdk_plugin(sdk_plugin):
    _version, identity, _count = sdk_plugin.remember()
    sdk_plugin.offline.touch()
    sdk_plugin.manager.discover_and_load(force=True)
    assert sdk_plugin.manager.failed_loads()
    sdk_plugin.offline.unlink()
    sdk_plugin.manager.discover_and_load(force=True)
    assert sdk_plugin.remember() == ["2", identity, "2"]


def test_reinstalling_the_same_version_starts_an_sdk_plugin_afresh(sdk_plugin):
    """Removing and installing a plugin again is how a user gets rid of a bad state."""
    _version, identity, _count = sdk_plugin.remember()
    directory = sdk_plugin.root / "reload_alpha"
    for path in directory.iterdir():
        if path.is_file():
            os.utime(path, ns=(10**18, 10**18))  # the same bytes, written again
    sdk_plugin.manager.discover_and_load(force=True)
    version, replacement, count = sdk_plugin.remember()
    assert (version, count) == ("2", "1") and replacement != identity


@pytest.mark.parametrize("gateway", [{"reloaded": True, "activations": []}, None], ids=["gateway", "no-gateway"])
def test_a_broken_release_says_why_and_does_not_advise_a_restart(active, monkeypatch, caplog, gateway):
    """A restart would load the broken code without the working version that still runs."""
    from hermes_cli import plugins_activation

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_activation, "reload_running_gateway",
                        lambda **_kwargs: gateway)
    monkeypatch.setattr(plugins_activation, "_gateway_present", lambda: True)
    _publish(root, "reload_alpha", 2, "    raise RuntimeError('run alpha login first')\n")
    result = plugins_activation.activate_plugin_now("reload_alpha")
    hint = plugins_activation.activation_hint(result)
    assert "run alpha login first" in caplog.text
    assert "previous version is still running" in result["backend_error"] and "previous version is still running" in hint
    assert result["restart_required"] is False and "Restart" not in hint
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 1
    _publish(root, "reload_alpha", 3)  # fixed, but not activated yet: the failure is not this version's
    assert plugins_activation.failed_activation("reload_alpha") == "Plugin did not load in the backend"


def test_data_a_plugin_stores_in_its_directory_is_reported_once(active, caplog):
    manager, root = active
    (root / "reload_alpha" / "cache.json").write_text("{}")
    for _ in range(3):
        reconcile_publications(manager, audit=True)
    assert caplog.text.count("reload_alpha differs from the published version") == 1


def test_a_version_keeps_its_module_name_through_reloads_and_restarts(active):
    """Plugins name files, caches and log levels after ``__name__``."""
    manager, root = active
    _publish(root, "reload_alpha", 2, "    ctx.register_hook('on_session_start', lambda **kw: None)\n")
    manager.discover_and_load(force=True)
    name = manager._plugins["reload_alpha"].module.__name__
    first = weakref.ref(manager._plugins["reload_alpha"].module)
    for _ in range(2):
        manager.discover_and_load(force=True)
        assert manager._plugins["reload_alpha"].module.__name__ == name
    gc.collect()
    assert first() is None  # an unchanged plugin leaves no copy behind per reload
    manager.unload()
    restarted = plugins.PluginManager()
    try:
        restarted.discover_and_load()
        assert restarted._plugins["reload_alpha"].module.__name__ == name
    finally:
        restarted.unload()


def test_a_name_whose_load_timed_out_is_not_used_again(active, monkeypatch):
    """The thread that hangs may still run code under it, and removes it when it ends."""
    import threading
    from types import SimpleNamespace

    manager, root = active
    release = threading.Event()
    gate = SimpleNamespace(wait=lambda: release.wait(30))
    monkeypatch.setitem(sys.modules, "reload_test_gate", gate)
    _publish(root, "reload_alpha", 2, "    import reload_test_gate\n    reload_test_gate.wait()\n")
    config = root.parent / "config.yaml"
    config.write_text("plugins:\n  enabled: [reload_alpha, reload_beta]\n  load_timeout_seconds: 2\n", encoding="utf-8")
    manager.discover_and_load(force=True)
    hung = [name for name in plugins_loader._HUNG_LOADS if "reload_alpha" in name]
    assert manager.failed_loads() and hung
    gate.wait = lambda: None
    manager.discover_and_load(force=True)
    module = manager._plugins["reload_alpha"].module
    assert not manager.failed_loads() and module.__name__ not in hung
    release.set()
    for worker in list(plugins_loader._ABANDONED_LOADERS):
        worker.join(10)
    assert sys.modules[module.__name__] is module
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_jinja_finds_an_installed_plugins_templates(active):
    jinja2 = pytest.importorskip("jinja2")
    manager, root = active
    (root / "reload_alpha" / "templates").mkdir()
    (root / "reload_alpha" / "templates" / "page.txt").write_text("page {{ n }}", encoding="utf-8")
    _publish(root, "reload_alpha", 2)
    manager.discover_and_load(force=True)
    package = manager._plugins["reload_alpha"].module.__name__
    assert jinja2.Environment(loader=jinja2.PackageLoader(package)).get_template("page.txt").render(n=1) == "page 1"


def test_a_library_plugin_without_register_stays_importable(active):
    manager, root = active
    _publish(root, "reload_alpha", 2)
    init = root / "reload_alpha" / "__init__.py"
    init.write_text("VALUE = 7\n", encoding="utf-8")
    manager.discover_and_load(force=True)
    stable = plugins_loader._stable_name(manager._plugins["reload_alpha"].module.__name__)
    assert importlib.import_module(stable).VALUE == 7


def test_one_unusable_handler_does_not_cost_the_other_tools(active):
    manager, root = active
    _publish(root, "reload_alpha", 2, "    ctx.register_tool('reload_alpha_bad', 'reload_alpha', {'name': 'bad'}, None)\n")
    manager.discover_and_load(force=True)
    assert not manager.failed_loads()
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_a_hosted_category_plugin_reads_what_an_earlier_version_pickled(tmp_path):
    """The names of the released version, of an earlier load and of this one all mean the class loaded now."""
    import pickle

    (tmp_path / "__init__.py").write_text("class Fact:\n    def __init__(self):\n        self.n = 3\n", encoding="utf-8")
    base = "_hermes_user_memory.demo__source_0123456789abcdef"
    package = plugins_loader.load_package(tmp_path, f"{base}__load_1", category=True)
    saved = pickle.dumps(package.Fact())
    plugins_loader._evict_modules(package.__name__)
    (tmp_path / "__init__.py").write_text((tmp_path / "__init__.py").read_text() + "VERSION = 2\n", encoding="utf-8")
    updated = plugins_loader.load_package(tmp_path, f"{base}__load_2__1", category=True)
    try:
        released = pickle.dumps(updated.Fact(), 0).replace(updated.__name__.encode(), base.encode())
        assert type(pickle.loads(saved)) is updated.Fact  # noqa: S301 -- the test's own object: reading it back is what is asserted
        assert type(pickle.loads(released)) is updated.Fact  # noqa: S301 -- the test's own object: reading it back is what is asserted
    finally:
        plugins_loader._evict_modules(updated.__name__)
        sys.modules.pop("_hermes_user_memory", None)
_COUNTING_SDK_PLUGIN = """
from hermes_sdk import Plugin
from uuid import uuid4
plugin = Plugin()
identity = uuid4().hex
notes = []
@plugin.tool
def remember():
    from .helper import VERSION
    notes.append(1)
    return f"{VERSION}:{identity}:{len(notes)}"
"""


def _publish_sdk(root: Path, version: int, source: str = _COUNTING_SDK_PLUGIN, helper: int | None = None) -> None:
    _publish(root, "reload_alpha", version)
    directory = root / "reload_alpha"
    (directory / "__init__.py").write_text(source, encoding="utf-8")
    if helper is not None:
        (directory / "helper.py").write_text(f"VERSION = {helper}\n", encoding="utf-8")
    (directory / "release.txt").write_text(str(version), encoding="utf-8")
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes())
    records["reload_alpha"]["published_digest"] = tree_digest(directory)
    index.write_text(json.dumps(records), encoding="utf-8")


def _remember() -> list[str]:
    from tools.calls import handle_function_call

    return handle_function_call("remember", {}).split(":")


@pytest.mark.parametrize("change", ["code_edited_by_hand", "new_release_with_the_same_code"])
def test_a_changed_sdk_plugin_is_imported_again(active, change):
    """Keeping an unchanged module must not keep a stale one: neither half of "unchanged" is enough alone."""
    manager, root = active
    _publish_sdk(root, 2, helper=2)
    manager.discover_and_load(force=True)
    _version, identity, _count = _remember()
    if change == "code_edited_by_hand":
        (root / "reload_alpha" / "helper.py").write_text("VERSION = 22\n", encoding="utf-8")
        expected = "22"
    else:
        _publish_sdk(root, 3, helper=2)  # only a packaged file differs
        expected = "2"
    manager.discover_and_load(force=True)
    version, replacement, count = _remember()
    assert (version, count) == (expected, "1") and replacement != identity


_SLOW_SDK_PLUGIN = """
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.tool
def remember():
    from reload_test_events import entered, release
    entered.set()
    assert release.wait(timeout=30)
    from .helper import VERSION
    return str(VERSION)
"""


@pytest.mark.parametrize("change", ["updated", "disabled_then_updated", "reactivated_then_updated"])
def test_a_call_in_flight_into_an_sdk_plugin_keeps_its_lazy_imports(active, monkeypatch, change):
    manager, root = active
    events = SimpleNamespace(entered=threading.Event(), release=threading.Event())
    monkeypatch.setitem(sys.modules, "reload_test_events", events)
    _publish_sdk(root, 2, _SLOW_SDK_PLUGIN, helper=2)
    manager.discover_and_load(force=True)
    config = root.parent / "config.yaml"
    enabled = config.read_text(encoding="utf-8")
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(_remember)
        try:
            assert events.entered.wait(timeout=10)
            if change == "disabled_then_updated":
                config.write_text(enabled.replace("[reload_alpha, ", "["), encoding="utf-8")
                manager.discover_and_load(force=True)
            elif change == "reactivated_then_updated":  # the call belongs to an activation before the last
                manager.discover_and_load(force=True)
            _publish_sdk(root, 3, _SLOW_SDK_PLUGIN, helper=3)
            config.write_text(enabled, encoding="utf-8")
            manager.discover_and_load(force=True)
            gc.collect()
        finally:
            events.release.set()
        assert call.result(timeout=10) == ["2"]
    assert _remember() == ["3"]


def _answering_gateway(monkeypatch, manager):
    """The running gateway's real ``reload-plugins`` verb, over a loop of its own."""
    import asyncio
    from gateway import run_plugin_rewire
    from hermes_cli import plugins_activation

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    verb = run_plugin_rewire.reload_plugins_verb(SimpleNamespace(adapters={}), loop, published_only=True)
    monkeypatch.setattr(plugins_activation, "reload_running_gateway",
                        lambda *, updated_plugin="": verb({"updated_plugin": updated_plugin}))

    def stop():
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    return stop


def test_a_gateway_that_kept_the_previous_release_does_not_advise_a_restart(active, monkeypatch):
    from hermes_cli import plugins_activation

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    stop = _answering_gateway(monkeypatch, manager)
    try:
        _publish(root, "reload_alpha", 2, "    raise RuntimeError('broken')\n")
        result = plugins_activation.activate_plugin_now("reload_alpha")
        hint = plugins_activation.activation_hint(result)
    finally:
        stop()
    assert result["gateway_reloaded"] is False and result["restart_required"] is False
    assert "previous version is still running" in result["gateway_error"]
    assert "Gateway activation failed" in hint and "Restart" not in hint


def test_a_release_that_could_not_be_read_is_not_reported_as_broken(active, monkeypatch):
    """The watcher will try it again, so the running version is not "kept because the new code failed"."""
    from hermes_cli import plugins_activation
    from pm import store

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_activation, "reload_running_gateway",
                        lambda **_kwargs: {"reloaded": True, "activations": []})
    _publish(root, "reload_alpha", 2)

    def busy(_directory):
        raise BlockingIOError("in use")

    monkeypatch.setattr(store, "tree_digest", busy)
    result = plugins_activation.activate_plugin_now("reload_alpha")
    assert result["backend_error"] == "Plugin did not load in the backend"
    assert result["restart_required"] is True


def test_a_call_in_flight_does_not_import_a_local_edit_of_its_version(active):
    """Edited code has the version of the receipt, but is other code: it must not take over the running name."""
    manager, root = active
    running = registry.get_entry("reload_alpha_one").handler
    (root / "reload_alpha" / "helper.py").write_text("VERSION = 999\n", encoding="utf-8")
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one").handler({}) == 999
    assert running({}) == 1


@pytest.mark.parametrize("when", ["before its code is read again", "after its register() failed",
                                  "after its import failed"])
def test_reactivating_an_unchanged_plugin_leaves_a_running_call_its_lazy_imports(active, tmp_path, monkeypatch, when):
    """E.g. another plugin was enabled while the call runs. Its first import of a module can come at any moment."""
    manager, root = active
    signed_out = tmp_path / "signed-out"
    _publish(root, "reload_alpha", 2, f"    from pathlib import Path\n    if Path({str(signed_out)!r}).exists():\n"
                                      "        raise RuntimeError('sign in again')\n")
    if when == "after its import failed":
        init = root / "reload_alpha" / "__init__.py"
        init.write_text(f"from pathlib import Path\nif Path({str(signed_out)!r}).exists():\n"
                        "    raise RuntimeError('sign in again')\n" + init.read_text())
        index = json.loads((root / ".install-metadata.json").read_bytes())
        index["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
        (root / ".install-metadata.json").write_text(json.dumps(index))
    manager.discover_and_load(force=True)
    running = registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler
    if when != "before its code is read again":
        signed_out.touch()
        manager.discover_and_load(force=True)
        assert [p.manifest.name for p in manager.failed_loads()] == ["reload_alpha"]
        assert running({}) == 2
        return
    load, seen = plugins_loader.run_with_load_deadline, []

    def during(key, ctx, work):
        if key == "reload_alpha":
            seen.append(running({}))
        return load(key, ctx, work)

    monkeypatch.setattr(plugins_loader, "run_with_load_deadline", during)
    manager.discover_and_load(force=True)
    assert seen == [2]


def test_a_call_from_two_activations_ago_keeps_its_lazy_imports(active):
    """Every activation of one version shares its name, so the last call of the newer one must not clear it."""
    manager, root = active
    _publish(root, "reload_alpha", 2)
    manager.discover_and_load(force=True)
    running = registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler
    manager.discover_and_load(force=True)
    name = manager._plugins["reload_alpha"].module.__name__
    manager.unload("reload_alpha")
    gc.collect()
    assert running({}) == 2
    del running
    gc.collect()
    assert name not in sys.modules


def test_a_package_replaced_while_its_last_call_ends_stays_loaded(active, monkeypatch):
    """The handler of the old activation may be collected on any thread, at any step of the new import."""
    manager, root = active
    _publish(root, "reload_alpha", 2)
    manager.discover_and_load(force=True)
    held = [registry.get_entry(name, scope=manager.scope_key).handler for name in ("reload_alpha_one", "reload_alpha_two")]
    evict, load = plugins_loader._evict_modules, plugins_loader.run_with_load_deadline
    entered, finish = threading.Event(), threading.Event()

    def slow(name, **options):
        if threading.current_thread() is ending:
            entered.set()
            finish.wait(0.5)  # the import must not fit in here
        evict(name, **options)

    def during(key, ctx, work):
        if key == "reload_alpha":
            ending.start()
            assert entered.wait(10)
        return load(key, ctx, work)

    ending = threading.Thread(target=held.clear)
    monkeypatch.setattr(plugins_loader, "_evict_modules", slow)
    monkeypatch.setattr(plugins_loader, "run_with_load_deadline", during)
    manager.discover_and_load(force=True)
    ending.join(10)
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 2
