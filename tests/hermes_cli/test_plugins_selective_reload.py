"""Committed plugin updates replace their own tools without disturbing other live registrations."""

import gc
import json
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import plugins, plugins_loader, plugins_revision
from hermes_cli.plugins_revision import activate_published, reconcile_publications
from pm import store
from pm.store import tree_digest
from tests.waiting import wait_until
from tools.registry import registry


def _publish(root: Path, name: str, version: int, extra: str = "", options: str = "", *,
             before: str = "", schema: str = "{'name': name}") -> None:
    directory = root / name
    directory.mkdir(exist_ok=True)
    (directory / "plugin.yaml").write_text(f"name: {name}\nversion: '1.{version}'\n", encoding="utf-8")
    (directory / "lazy.py").write_text(f"VALUE = {version}\n", encoding="utf-8")
    (directory / "__init__.py").write_text(
        "handles = []\n"
        "def handler(args):\n"
        "    '''Return the active version.'''\n"
        "    from .lazy import VALUE\n"
        "    return VALUE\n"
        f"handler.version = {version}\n"
        "def register(ctx):\n"
        f"{before}"
        f"    for name in ('{name}_one', '{name}_two'):\n"
        f"        handles.append(ctx.register_tool(name, '{name}', {schema}, handler{options}))\n"
        + extra, encoding="utf-8",
    )
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes()) if index.exists() else {}
    records[name] = {"generation": version, "published_digest": tree_digest(directory)}
    index.write_text(json.dumps(records), encoding="utf-8")


@pytest.fixture
def first_profile(monkeypatch):
    """The plugins get the names a process with one profile gives them. An earlier test's home has taken those."""
    monkeypatch.setattr(plugins_loader, "_BARE_MODULE_SCOPE", {})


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
        assert registry.get_entry("reload_alpha_one").handler({}) == 1
        yield manager, root
    finally:
        manager.unload()


def test_managed_handlers_keep_metadata_across_replacement(active):
    manager, root = active
    old = registry.get_entry("reload_alpha_one").handler
    _publish(root, "reload_alpha", 2)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    for version, handler in enumerate((old, registry.get_entry("reload_alpha_one").handler), 1):
        assert handler.__name__ == handler.__qualname__ == "handler"
        assert handler.__doc__ == "Return the active version."
        assert handler.version == handler({}) == version


def test_reload_only_committed_tool_set(active):
    manager, root = active
    old = registry.get_entry("reload_alpha_one")
    untouched = registry.get_entry("reload_beta_one")
    observed = []
    manager.on_plugins_reloaded(observed.append)
    assert manager.can_reload_tools("reload_alpha")
    assert not manager.can_reload_tools("not_installed")
    _publish(root, "reload_alpha", 2)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    assert observed == [["reload_alpha"]]
    assert old.handler({}) == 1
    assert registry.get_entry("reload_alpha_one").handler({}) == 2
    assert registry.get_entry("reload_alpha_two").handler({}) == 2
    assert registry.get_entry("reload_beta_one") is untouched
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    _publish(root, "reload_alpha", 3)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    assert registry.get_entry("reload_alpha_one").handler({}) == 3
    manager.unload("reload_alpha")
    assert registry.get_entry("reload_alpha_one") is None


@pytest.mark.parametrize("extra", [
    "    raise RuntimeError('broken candidate')\n",
    "    ctx.register_hook('pre_tool_call', lambda **kw: None)\n",
    "    ctx.register_tool('unapproved_tool', 'reload_alpha', {}, lambda args: 3)\n",
    "    try:\n        ctx.register_tool('unapproved_tool', 'reload_alpha', {}, handler=None)\n"
    "    except (TypeError, ValueError):\n        pass\n",
])
def test_rejected_reload_keeps_the_live_registrations(active, extra):
    manager, root = active
    old = registry.get_entry("reload_alpha_one")
    _publish(root, "reload_alpha", 2, extra)
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one") is old
    assert registry.get_entry("unapproved_tool") is None
    assert not manager.has_hook("pre_tool_call")
    _publish(root, "reload_alpha", 3)
    (root / "reload_alpha" / "__init__.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('executed').touch()\n", encoding="utf-8")
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one") is old
    assert not (root / "reload_alpha" / "executed").exists()


def test_audit_recovers_an_update_before_its_first_tick_and_only_reloads_changed_tools(active):
    manager, root = active
    observed = []
    manager.on_plugins_reloaded(observed.append)
    beta = registry.get_entry("reload_beta_one")
    _publish(root, "reload_alpha", 2)
    reconcile_publications(manager, audit=True)
    alpha = registry.get_entry("reload_alpha_one")
    assert alpha.handler({}) == 2
    assert registry.get_entry("reload_beta_one") is beta

    _publish(root, "reload_beta", 2)
    reconcile_publications(manager, audit=False)
    assert registry.get_entry("reload_beta_one").handler({}) == 2
    assert registry.get_entry("reload_alpha_one") is alpha
    reconcile_publications(manager, audit=True)
    assert observed == [["reload_alpha"], ["reload_beta"]]


def _live_tool(name):
    entry = registry.get_entry(name)
    assert entry is not None
    return entry


def test_publication_during_forced_scan_keeps_live_plugins(active, monkeypatch):
    manager, root = active
    alpha = _live_tool("reload_alpha_one")
    beta = _live_tool("reload_beta_one")
    manifests = manager._installed_manifests
    index = manager._publication_index
    signature = manager.tree_signature
    _publish(root, "reload_alpha", 2)

    def publish_during_scan():
        # Directory manifests have been read, but the scan is still collecting entry points.
        _publish(root, "reload_alpha", 3)
        return []

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_scan_entry_points", publish_during_scan)
        with pytest.raises(BlockingIOError):
            manager.discover_and_load(force=True)
    assert _live_tool("reload_beta_one") is beta
    assert _live_tool("reload_alpha_one") is alpha
    assert beta.handler({}) == alpha.handler({}) == 1
    assert manager._discovered and manager._sweep_finished
    assert manager._installed_manifests is manifests
    assert manager._publication_index == index
    assert manager.tree_signature == signature
    manager.discover_and_load(force=True)
    assert _live_tool("reload_alpha_one").handler({}) == 3


@pytest.mark.parametrize("failure", [
    "    raise RuntimeError('startup failed')\n",
    "    raise FileNotFoundError('missing resource after registration')\n",
    "    ctx.register_hook('pre_tool_call', lambda **kw: None)\n",
])
def test_watcher_retries_failed_registration_only_on_request_or_update(active, tmp_path, monkeypatch, failure):
    manager, root = active
    previous = _live_tool("reload_alpha_one")
    calls = tmp_path / "calls"
    now = 0
    monkeypatch.setattr(plugins_revision, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
    _publish(root, "reload_alpha", 2,
             f"    with open({str(calls)!r}, 'a') as f:\n        f.write('attempt\\n')\n" + failure)
    reconcile_publications(manager, audit=False)
    now += 3600
    reconcile_publications(manager, audit=True)
    assert calls.read_text().splitlines() == ["attempt"]
    assert _live_tool("reload_alpha_one") is previous
    # A new kind of registration needs full discovery; a failing candidate must not get one.
    assert activate_published(manager, "reload_alpha") is (None if "register_hook" in failure else False)
    now += 3600
    reconcile_publications(manager, audit=False)
    assert calls.read_text().splitlines() == ["attempt", "attempt"]
    assert previous.handler({}) == 1
    _publish(root, "reload_alpha", 3)
    reconcile_publications(manager, audit=False)
    assert _live_tool("reload_alpha_one").handler({}) == 3


def test_a_request_after_a_failed_release_can_still_move_it_to_full_discovery(active, tmp_path):
    manager, root = active
    ready = tmp_path / "ready"
    _publish(root, "reload_alpha", 2,
             f"    from pathlib import Path\n    if not Path({str(ready)!r}).exists():\n"
             "        raise RuntimeError('sign in first')\n"
             "    ctx.register_hook('post_tool_call', lambda **kwargs: None)\n")
    assert activate_published(manager, "reload_alpha") is False
    ready.touch()
    assert activate_published(manager, "reload_alpha") is None


def test_failed_explicit_preflight_does_not_rearm_rejected_registration(active, tmp_path, monkeypatch):
    manager, root = active
    calls = tmp_path / "calls"
    now = 0
    monkeypatch.setattr(plugins_revision, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
    _publish(root, "reload_alpha", 2,
             f"    with open({str(calls)!r}, 'a') as f:\n        f.write('attempt\\n')\n"
             "    raise RuntimeError('rejected')\n")
    reconcile_publications(manager, audit=False)
    assert calls.read_text().splitlines() == ["attempt"]

    reads = []

    def busy(directory):
        reads.append(directory)
        raise BlockingIOError("publication still in progress")

    with monkeypatch.context() as patch:
        patch.setattr(store, "tree_digest", busy)
        assert activate_published(manager, "reload_alpha") is False
    assert reads == [root / "reload_alpha"]
    now += 3600
    reconcile_publications(manager, audit=False)
    assert calls.read_text().splitlines() == ["attempt"]


def test_reinstall_resets_generation_without_repeating_failed_registration(active, tmp_path):
    manager, root = active
    calls = tmp_path / "calls"
    failure = (f"    with open({str(calls)!r}, 'a') as f: f.write('attempt\\n')\n"
               "    raise RuntimeError('rejected')\n")
    # Reinstalling the same name can restart generation numbering with a new digest.
    for generation in (5, 1):
        _publish(root, "reload_alpha", generation, failure)
        reconcile_publications(manager, audit=False)
        reconcile_publications(manager, audit=False)
    assert calls.read_text().splitlines() == ["attempt", "attempt"]
    assert _live_tool("reload_alpha_one").handler({}) == 1


def test_late_failure_cannot_rearm_a_newer_rejected_publication(active, tmp_path, monkeypatch):
    manager, root = active
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(plugins_loader, "_LOAD_TIMEOUT_SECS", 60)
    monkeypatch.setitem(sys.modules, "reload_test_events", SimpleNamespace(entered=entered, release=release))
    _publish(root, "reload_alpha", 2,
             "    from reload_test_events import entered, release\n"
             "    entered.set()\n"
             "    assert release.wait(timeout=30)\n"
             "    raise RuntimeError('older failure')\n")
    calls = tmp_path / "calls"
    with ThreadPoolExecutor(max_workers=1) as pool:
        older = pool.submit(activate_published, manager, "reload_alpha")
        try:
            assert entered.wait(timeout=10)
            _publish(root, "reload_alpha", 3,
                     f"    with open({str(calls)!r}, 'a') as f:\n        f.write('newer\\n')\n"
                     "    raise RuntimeError('newer failure')\n")
            reconcile_publications(manager, audit=False)
            assert calls.read_text().splitlines() == ["newer"]
            assert not older.done()
        finally:
            release.set()
        assert older.result(timeout=10) is False
    reconcile_publications(manager, audit=False)
    assert calls.read_text().splitlines() == ["newer"]
    assert _live_tool("reload_alpha_one").handler({}) == 1


def test_watcher_backs_off_transient_read_errors_then_activates_same_receipt(active, monkeypatch):
    manager, root = active
    previous = _live_tool("reload_alpha_one")
    _publish(root, "reload_alpha", 2)
    now = 0
    errors = []

    def unstable_digest(directory):
        if directory == root / "reload_alpha" and len(errors) < 2:
            errors.append(now)
            raise BlockingIOError("publication still in progress")
        return tree_digest(directory)

    # Advance just the retry clock. Worker deadlines must keep their real monotonic clock.
    monkeypatch.setattr(plugins_revision, "time", SimpleNamespace(monotonic=lambda: now), raising=False)
    monkeypatch.setattr(store, "tree_digest", unstable_digest)
    for now in (0, 30, 60, 120, 179):
        reconcile_publications(manager, audit=False)
        assert _live_tool("reload_alpha_one") is previous
    assert errors == [0, 60]
    now = 180
    reconcile_publications(manager, audit=False)
    assert _live_tool("reload_alpha_one").handler({}) == 2


def test_failed_publication_is_not_a_request_for_full_discovery(active):
    manager, root = active
    previous = registry.get_entry("reload_alpha_one")
    _publish(root, "reload_alpha", 2, "    raise RuntimeError('startup failed')\n")
    assert activate_published(manager, "reload_alpha") is False
    assert registry.get_entry("reload_alpha_one") is previous
    assert previous.handler({}) == 1


@pytest.mark.parametrize("platforms", ["platforms", "iter(platforms)"])
def test_replacement_publishes_the_same_contract_it_validated(active, platforms):
    manager, root = active
    before = "    platforms = ['telegram']\n    required = ['TOKEN']\n    parameters = {'type': 'object'}\n"
    schema = "{'name': name, 'parameters': parameters}"
    _publish(root, "reload_alpha", 2, before=before, schema=schema,
             options=", requires_env=required, default_platforms=platforms")
    manager.discover_and_load(force=True)
    _publish(root, "reload_alpha", 3, before=before, schema=schema,
             options=f", requires_env=required, default_platforms={platforms}",
             extra="    platforms.clear()\n    required.clear()\n    parameters.clear()\n")
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    entry = registry.get_entry("reload_alpha_one")
    assert entry.handler({}) == 3
    assert entry.default_platforms == {"telegram"}
    assert entry.requires_env == ["TOKEN"]
    assert entry.schema["parameters"] == {"type": "object"}


def test_caught_invalid_platforms_cannot_be_retried_as_an_unrestricted_tool(active):
    manager, root = active
    old = registry.get_entry("reload_alpha_one")
    _publish(root, "reload_alpha", 2, before=(
        "    try:\n"
        "        ctx.register_tool('reload_alpha_one', 'reload_alpha', {'name': 'reload_alpha_one'},\n"
        "                          handler, default_platforms=None)\n"
        "    except (TypeError, ValueError):\n"
        "        pass\n"
    ))
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one") is old


@pytest.mark.parametrize("options", [
    ", requires_env=['NEW_SECRET']", ", default_platforms=('telegram',)", ", is_async=True",
    ", description='changed'", ", check_fn=lambda: True",
    ", strict_args=True", ", validate_args=lambda args: None",
])
def test_new_calling_or_availability_contract_requires_fresh_activation(active, options):
    manager, root = active
    old = registry.get_entry("reload_alpha_one")
    _publish(root, "reload_alpha", 2, options=options)
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert registry.get_entry("reload_alpha_one") is old
    # A requested update is not stuck behind a restart: discovery installs it, and a held handler keeps its code.
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one").handler({}) == 2
    assert old.handler({}) == 1


def test_an_update_that_imports_badly_after_a_contract_change_reports_a_failure(active):
    manager, root = active
    old = registry.get_entry("reload_alpha_one")
    _publish(root, "reload_alpha", 2, "    ctx.register_tool('extra', 'reload_alpha', {}, handler=None)\n")
    assert activate_published(manager, "reload_alpha") is False
    assert registry.get_entry("reload_alpha_one") is old


def test_a_swallowed_contract_refusal_does_not_hide_a_broken_registration(active):
    manager, root = active
    _publish(root, "reload_alpha", 2,
             "    try:\n        ctx.register_hook('on_session_start', handler)\n    except ValueError:\n        pass\n"
             "    ctx.register_tool('extra', 'reload_alpha', {}, handler=None)\n")
    assert activate_published(manager, "reload_alpha") is False
    assert registry.get_entry("reload_alpha_one").handler({}) == 1


def test_an_update_that_moves_to_the_sdk_goes_live(active):
    manager, root = active
    directory = root / "reload_alpha"
    (directory / "__init__.py").write_text(
        "from hermes_sdk import Plugin\nplugin = Plugin()\n"
        "@plugin.tool\ndef reload_alpha_one() -> str:\n    \"\"\"One.\"\"\"\n    return 'sdk'\n", encoding="utf-8")
    _write_receipt(root, "reload_alpha", 2)
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    assert "sdk" in str(registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("declared", [
    ("pyproject.toml", "[project]\nname = 'x'\nversion = '2'\ndependencies = ['reload-proof-missing']\n"),
    ("plugin.yaml", "name: reload_alpha\nversion: '1.2'\npip_dependencies: [reload-proof-missing]\n"),
    ("plugin.yaml", "name: reload_alpha\nversion: '1.2'\npython_dependencies: [reload-proof-missing]\n"),
], ids=["pyproject", "pip_dependencies", "python_dependencies"])
def test_an_update_that_needs_a_new_package_goes_live_through_full_discovery(active, monkeypatch, declared):
    """Only that adopts the environment the update published. Before it the new code cannot be imported."""
    manager, root = active
    adopted = []
    monkeypatch.setattr(plugins_loader, "installed_in_selected_environment", lambda missing: True)

    def adopt() -> bool:
        adopted.append(True)
        monkeypatch.setitem(sys.modules, "reload_proof_missing", SimpleNamespace(VALUE=2))
        monkeypatch.setattr(plugins_loader, "missing_python_dependencies", lambda manifest: [])
        return True

    monkeypatch.setattr(plugins_loader, "adopt_published_dependencies", adopt)
    _publish(root, "reload_alpha", 2, before="    import reload_proof_missing\n")
    (root / "reload_alpha" / declared[0]).write_text(declared[1], encoding="utf-8")
    index = json.loads((root / ".install-metadata.json").read_bytes())
    index["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
    (root / ".install-metadata.json").write_text(json.dumps(index), encoding="utf-8")
    assert activate_published(manager, "reload_alpha") is None and not adopted
    manager.discover_and_load(force=True)
    assert adopted and registry.get_entry("reload_alpha_one").handler({}) == 2


def test_an_unreadable_install_index_does_not_keep_plugins_from_loading(active, monkeypatch):
    """Another account's, after an install with sudo."""
    from pm import environments

    manager, _root = active

    def read(path: Path) -> bytes:
        raise PermissionError(f"[Errno 13] Permission denied: {path}")

    monkeypatch.setattr("pm.filesystem.read_bytes_or_none", read)
    with monkeypatch.context() as installing, pytest.raises(BlockingIOError):
        installing.setattr(environments, "_publication_pending", lambda journal: True)
        environments.published_plugin_records(manager.owner_home)
    fresh = plugins.PluginManager()
    try:
        manager.unload()
        fresh.discover_and_load()
        assert registry.get_entry("reload_alpha_one").handler({}) == 1
        fresh.discover_and_load(force=True)
        assert registry.get_entry("reload_alpha_one").handler({}) == 1
    finally:
        fresh.unload()


def _activate(manager, key: str) -> None:
    """As an update does: the hot replacement if possible, else a full discovery."""
    if activate_published(manager, key) is None:
        manager.discover_and_load(force=True)


@pytest.mark.parametrize("declared", ["", "requires_plugins: [reload_alpha]\n"], ids=["undeclared", "declared"])
def test_a_plugin_that_imports_an_updated_one_moves_to_its_new_version(first_profile, active, declared):
    manager, root = active
    _publish(root, "reload_beta", 2, before="    from hermes_plugins.reload_alpha import handler\n"
                                            "    from hermes_plugins import reload_alpha\n"
                                            "    reload_alpha.handles.append('beta')\n")
    if declared:
        manifest = root / "reload_beta" / "plugin.yaml"
        manifest.write_text(manifest.read_text() + declared, encoding="utf-8")
        _write_receipt(root, "reload_beta", 2)
    _activate(manager, "reload_beta")
    _publish(root, "reload_alpha", 2)
    _activate(manager, "reload_alpha")
    assert registry.get_entry("reload_beta_one").handler({}) == 2
    assert "beta" in manager._plugins["reload_alpha"].module.handles


@pytest.mark.parametrize("order", ["server_first", "tool_first"])
def test_an_update_that_opens_a_port_and_changes_a_tool_goes_live(active, order):
    """register() runs once to see whether the tools may be replaced, and again in the full load."""
    manager, root = active
    server = ("    import socket\n    server = socket.create_server(('127.0.0.1', PORT))\n"
              "    ctx.on_unload(server.close)\n")
    with socket.create_server(("127.0.0.1", 0)) as probe:
        server = server.replace("PORT", str(probe.getsockname()[1]))
    _publish(root, "reload_alpha", 2, schema="{'name': name, 'description': 'new'}",
             **{"before" if order == "server_first" else "extra": server})
    _activate(manager, "reload_alpha")
    assert not manager._plugins["reload_alpha"].error
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_a_plugin_that_imports_another_still_follows_it_after_an_old_call_ended(first_profile, active):
    """The end of the last call into version 1 removes that version, not what is known of version 2."""
    manager, root = active
    _publish(root, "reload_beta", 2, before="    from hermes_plugins import reload_alpha\n"
                                            "    reload_alpha.handles.append('beta')\n")
    _activate(manager, "reload_beta")
    running = registry.get_entry("reload_alpha_one").handler
    _publish(root, "reload_alpha", 2)
    _activate(manager, "reload_alpha")
    assert running({}) == 1
    del running
    gc.collect()
    _publish(root, "reload_alpha", 3)
    _activate(manager, "reload_alpha")
    assert registry.get_entry("reload_alpha_one").handler({}) == 3
    assert "beta" in manager._plugins["reload_alpha"].module.handles


@pytest.mark.parametrize("cleanup", ["handles[0].dispose", "lambda: [h.dispose() for h in handles]", "lambda: 1 / 0",
                                     "lambda: '__attempt_' in __name__ and sys.exit(1)"])
def test_an_update_goes_live_whatever_its_cleanup_does_to_the_trial_run(active, cleanup):
    manager, root = active
    _publish(root, "reload_alpha", 2, f"    import sys\n    ctx.on_unload({cleanup})\n")
    _activate(manager, "reload_alpha")
    assert not manager._plugins["reload_alpha"].error
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_an_update_of_a_plugin_with_its_own_availability_check_registers_once(active, tmp_path):
    manager, root = active
    log = tmp_path / "log"
    options = ", check_fn=lambda: True"
    for version in (2, 3):
        _publish(root, "reload_alpha", version, options=options,
                 before=f"    open({str(log)!r}, 'a').write('{version}')\n")
        if version == 2:
            _activate(manager, "reload_alpha")
            log.unlink()
    _activate(manager, "reload_alpha")
    assert log.read_text() == "3"
    assert registry.get_entry("reload_alpha_one").handler({}) == 3


def test_a_plugin_can_reload_a_module_it_rewrote(active):
    import importlib

    manager, root = active
    handler = registry.get_entry("reload_alpha_one").handler
    assert handler({}) == 1
    module = sys.modules[manager._plugins["reload_alpha"].module.__name__ + ".lazy"]
    (root / "reload_alpha" / "lazy.py").write_text("VALUE = 77\n", encoding="utf-8")
    assert importlib.reload(module).VALUE == handler({}) == 77


def test_a_log_level_set_on_the_plugins_name_applies_to_its_versions(first_profile, active):
    import logging

    manager, root = active
    logger = logging.getLogger("hermes_plugins.reload_alpha")
    logger.setLevel(logging.ERROR)
    try:
        for version in (1, 2):
            if version == 2:
                _publish(root, "reload_alpha", 2)
                _activate(manager, "reload_alpha")
            name = manager._plugins["reload_alpha"].module.__name__
            assert logging.getLogger(name + ".lazy").getEffectiveLevel() == logging.ERROR
    finally:
        logger.setLevel(logging.NOTSET)


@pytest.mark.platforms("posix")
def test_a_pipe_in_a_plugin_folder_does_not_hang_the_audit(active):
    import os

    manager, root = active
    os.mkfifo(root / "reload_alpha" / "control")
    audit = threading.Thread(target=reconcile_publications, args=(manager,), kwargs={"audit": True}, daemon=True)
    audit.start()
    audit.join(20)
    assert not audit.is_alive()


def test_an_update_that_adds_a_link_goes_live(active):
    """A linked file needs the ordinary importer. That is a reason for full discovery, not a read error to retry."""
    manager, root = active
    (root / "reload_alpha" / "AGENTS.md").write_text("notes\n", encoding="utf-8")
    (root / "reload_alpha" / "CLAUDE.md").symlink_to("AGENTS.md")
    _publish(root, "reload_alpha", 2)
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({}) == 2


@pytest.mark.parametrize("held", [True, False])
def test_an_update_with_a_link_runs_its_own_modules_though_another_plugin_imported_the_old_one(first_profile, active, held):
    """It loads under the plain name, which stood for the version the other plugin had imported."""
    manager, root = active
    _publish(root, "reload_beta", 2, before="    from hermes_plugins import reload_alpha\n"
                                            "    reload_alpha.handles.append('beta')\n")
    _activate(manager, "reload_beta")
    running = registry.get_entry("reload_alpha_one").handler if held else None
    (root / "reload_alpha" / "CLAUDE.md").symlink_to("plugin.yaml")
    _publish(root, "reload_alpha", 2, "    from . import check\n")
    (root / "reload_alpha" / "check.py").write_text("from . import handler\nassert handler.version == 2\n", encoding="utf-8")
    _write_receipt(root, "reload_alpha", 2)
    _activate(manager, "reload_alpha")
    loaded = manager._plugins["reload_alpha"]
    assert not loaded.error and sys.modules[loaded.module.__name__] is loaded.module
    assert registry.get_entry("reload_alpha_one").handler({}) == 2
    assert "beta" in loaded.module.handles
    assert running is None or running({}) == 1


def test_data_written_after_an_update_does_not_block_its_activation(active):
    manager, root = active
    _publish(root, "reload_alpha", 2)
    (root / "reload_alpha" / "state.json").write_text("{}", encoding="utf-8")
    assert activate_published(manager, "reload_alpha") is None
    manager.discover_and_load(force=True)
    assert registry.get_entry("reload_alpha_one").handler({}) == 2


def test_the_last_handler_can_be_collected_while_the_check_cache_is_locked(active):
    """The garbage collector runs on whichever thread is allocating, whatever that thread has locked."""
    from tools import registry as registry_module

    manager, root = active
    old = registry.get_entry("reload_alpha_one"), registry.get_entry("reload_alpha_two")
    name = manager._plugins["reload_alpha"].module.__name__
    _publish(root, "reload_alpha", 2)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    held = [old]
    del old

    def collect():
        with registry_module._check_fn_cache_lock:
            held.clear()
            gc.collect()

    worker = threading.Thread(target=collect, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive()
    assert name not in sys.modules


def test_parallel_activation_runs_register_only_once(active, tmp_path):
    manager, root = active
    calls = tmp_path / "calls"
    _publish(root, "reload_alpha", 2,
             f"    with open({str(calls)!r}, 'a') as f:\n        f.write('registered\\n')\n")
    barrier = threading.Barrier(4)

    def activate():
        barrier.wait(timeout=10)
        return activate_published(manager, "reload_alpha")

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: activate(), range(4)))
    # Whoever arrives after the swap has nothing new to publish and takes ordinary discovery.
    assert True in outcomes and False not in outcomes
    assert calls.read_text().splitlines() == ["registered"]


def test_hundred_updates_keep_only_live_handlers_and_their_lazy_imports(active):
    manager, root = active
    held = None
    names = []
    for generation in range(2, 102):
        _publish(root, "reload_alpha", generation)
        assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
        names.append(manager._plugins["reload_alpha"].module.__name__)
        if generation == 2:
            held = registry.get_entry("reload_alpha_one").handler
    gc.collect()
    assert held({}) == 2
    assert set(names).intersection(sys.modules) == {names[0], names[-1]}
    del held
    gc.collect()
    assert set(names).intersection(sys.modules) == {names[-1]}
    assert registry.get_entry("reload_alpha_one").handler({}) == 101


def _write_receipt(root: Path, name: str, generation: int) -> None:
    index = root / ".install-metadata.json"
    records = json.loads(index.read_bytes()) if index.exists() else {}
    records[name] = {"generation": generation, "published_digest": tree_digest(root / name)}
    index.write_text(json.dumps(records), encoding="utf-8")


def test_published_platform_plugin_live_update_runs_discovery_and_reconciles(tmp_path, monkeypatch):
    import asyncio
    from gateway import run_plugin_rewire
    from hermes_cli import plugins_activation

    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [plat_live]\n  isolation: in_process\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])

    def publish_platform(version: int) -> None:
        directory = root / "plat_live"
        directory.mkdir(exist_ok=True)
        (directory / "plugin.yaml").write_text(f"name: plat_live\nversion: '1.{version}'\n", encoding="utf-8")
        (directory / "__init__.py").write_text(
            f"VERSION = {version}\n"
            "def register(ctx):\n"
            "    ctx.register_platform('plat_live_chat', 'PlatLive', "
            "adapter_factory=lambda cfg: object(), check_fn=lambda: True)\n",
            encoding="utf-8",
        )
        _write_receipt(root, "plat_live", version)

    publish_platform(1)
    manager = plugins.PluginManager()
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    try:
        manager.discover_and_load()
        assert not manager.can_reload_tools("plat_live")
        assert manager._plugins["plat_live"].module.VERSION == 1

        publish_platform(2)
        assert activate_published(manager, "plat_live") is None

        old_adapter = object()
        new_adapter = object()
        reconcile_calls: list[tuple[object, str]] = []

        class _FakeRunner:
            adapters = {"plat_live_chat": old_adapter}

            async def reconcile_profile_platforms(self, profile_name, *, reason=""):
                reconcile_calls.append((profile_name, reason))
                self.adapters["plat_live_chat"] = new_adapter
                return {"pending": False}

        runner = _FakeRunner()
        monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
        monkeypatch.setattr(plugins, "discover_plugins", lambda force=False: manager.discover_and_load(force=force))
        monkeypatch.setattr(run_plugin_rewire, "_reconcile_plugin_mcp_servers", lambda r, h: None)

        verb = run_plugin_rewire.reload_plugins_verb(runner, loop, published_only=True)
        answer = verb({"updated_plugin": "plat_live"})
        assert answer["reloaded"] is True
        assert answer["platforms_restarted"] == ["plat_live_chat"]
        assert reconcile_calls == [(None, "reload-plugins")]
        assert manager._plugins["plat_live"].module.VERSION == 2

        # Unpublished plugin name is still rejected under published_only=True.
        assert verb({"updated_plugin": "not_published"})["reloaded"] is False

        # activate_plugin_now succeeds with restart_required=False and no errors.
        publish_platform(3)
        runner.adapters["plat_live_chat"] = object()
        monkeypatch.setattr(plugins_activation, "reload_running_gateway",
                            lambda *, updated_plugin="": verb({"updated_plugin": updated_plugin}))
        outcome = plugins_activation.activate_plugin_now("plat_live")
        assert outcome["gateway_reloaded"] is True
        assert outcome["restart_required"] is False
        assert outcome["platforms_restarted"] == ["plat_live_chat"]
        assert "backend_error" not in outcome
        assert "gateway_error" not in outcome
        assert manager._plugins["plat_live"].module.VERSION == 3
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5)
        loop.close()
        manager.unload()


def test_published_dashboard_plugin_live_update_runs_discovery_and_remounts(tmp_path, monkeypatch):
    from hermes_cli import plugins_activation

    home = tmp_path / "home"
    root = home / "plugins"
    root.mkdir(parents=True)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [dash_live]\n  isolation: in_process\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])

    def publish_dashboard(version: int) -> None:
        directory = root / "dash_live"
        directory.mkdir(exist_ok=True)
        (directory / "plugin.yaml").write_text(
            f"name: dash_live\nversion: '1.{version}'\ndashboard:\n  api: api.py\n", encoding="utf-8")
        (directory / "api.py").write_text(f"VERSION = {version}\n", encoding="utf-8")
        (directory / "__init__.py").write_text(
            f"VERSION = {version}\n"
            "def register(ctx):\n"
            "    ctx.register_hook('post_tool_call', lambda **kw: None)\n",
            encoding="utf-8",
        )
        _write_receipt(root, "dash_live", version)

    publish_dashboard(1)
    manager = plugins.PluginManager()
    try:
        manager.discover_and_load()
        assert not manager.can_reload_tools("dash_live")
        assert manager._plugins["dash_live"].module.VERSION == 1

        publish_dashboard(2)
        assert activate_published(manager, "dash_live") is None

        remount_calls: list[int] = []
        monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
        monkeypatch.setattr(plugins, "_join_background_discovery", lambda: None)
        monkeypatch.setattr(
            plugins_activation,
            "_remount_dashboard_apis",
            lambda: (remount_calls.append(1) or {"remounted": ["dash_live"], "failed": []}),
        )

        activation, failed = plugins_activation.go_live_outcome("dash_live")
        assert failed is False
        assert activation is not None
        assert remount_calls == [1]
        assert activation["live_now"]["dashboard_apis"] == ["dash_live"]
        assert manager._plugins["dash_live"].module.VERSION == 2
    finally:
        manager.unload()


def test_published_mixed_standalone_plugin_returns_none_from_activate_published(active):
    manager, root = active
    _publish(root, "reload_alpha", 2, extra="    ctx.register_hook('post_tool_call', lambda **kw: None)\n")
    manager.discover_and_load(force=True)
    assert not manager.can_reload_tools("reload_alpha")
    _publish(root, "reload_alpha", 3, extra="    ctx.register_hook('post_tool_call', lambda **kw: None)\n")
    assert activate_published(manager, "reload_alpha") is None


def test_an_updated_plugin_can_still_register_after_it_loaded(active):
    """From a handler's first call, and from the plugin's own thread while the versions are being switched."""
    manager, root = active
    late = ("    def connect(args):\n"
            "        ctx.on_unload(lambda: None)\n"
            "        return 'connected'\n"
            "    ctx.register_tool('reload_alpha_connect', 'reload_alpha', {'name': 'connect'}, connect)\n"
            "    import threading\n"
            "    def discover():\n"
            "        ctx.register_tool('reload_alpha_late', 'reload_alpha', {'name': 'late'}, handler)\n"
            "    threads.append(threading.Thread(target=lambda: (returned.wait(30), discover())))\n"
            "    threads[-1].start()\n")
    head = "import threading\nthreads, returned = [], threading.Event()\n"

    def publish(version: int) -> None:
        _publish(root, "reload_alpha", version, late)
        init = root / "reload_alpha" / "__init__.py"
        init.write_text(head + init.read_text(encoding="utf-8"), encoding="utf-8")
        index = root / ".install-metadata.json"
        records = json.loads(index.read_bytes())
        records["reload_alpha"]["published_digest"] = tree_digest(root / "reload_alpha")
        index.write_text(json.dumps(records), encoding="utf-8")

    def late_tool() -> int:
        module = manager._plugins["reload_alpha"].module
        module.returned.set()
        module.threads[0].join(30)
        return registry.get_entry("reload_alpha_late", scope=manager.scope_key).handler({})

    publish(2)
    manager.discover_and_load(force=True)
    assert late_tool() == 2
    running = registry.get_entry("reload_alpha_late", scope=manager.scope_key)
    publish(3)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    assert running.handler({}) == 2  # a call to the late tool that is still running keeps its own version
    assert late_tool() == 3
    assert registry.get_entry("reload_alpha_connect", scope=manager.scope_key).handler({}) == "connected"


def test_a_registration_made_during_the_switch_lands_after_it(active, monkeypatch):
    from hermes_cli import plugins_tool_reload

    manager, root = active
    _publish(root, "reload_alpha", 2)
    publish, threads = plugins_tool_reload._publish_tool_replacement, []

    def switch(manager, key, old, loaded, ctx, prior):
        threads.append(threading.Thread(target=lambda: ctx.register_tool(
            "reload_alpha_late", "reload_alpha", {"name": "late"}, loaded.module.handler)))
        threads[0].start()
        return publish(manager, key, old, loaded, ctx, prior)

    monkeypatch.setattr(plugins_tool_reload, "_publish_tool_replacement", switch)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    threads[0].join(40)
    assert registry.get_entry("reload_alpha_late", scope=manager.scope_key).handler({}) == 2
def _grant_override(root: Path, granted: bool) -> None:
    (root.parent / "config.yaml").write_text(
        "plugins:\n  enabled: [reload_alpha, reload_beta]\n  isolation: in_process\n"
        f"  entries:\n    reload_alpha:\n      allow_tool_override: {str(granted).lower()}\n", encoding="utf-8")


@pytest.fixture
def stock_tool():
    registry.register(name="stock_tool", toolset="stock", schema={"name": "stock_tool"}, handler=lambda args: "stock")
    yield "stock_tool"
    registry.deregister("stock_tool")


_TAKE_STOCK_TOOL = ("registry.register('stock_tool', 'reload_alpha', {'name': 'stock_tool'},\n"
                    "                      lambda args: 'plugin', override=True)\n")


@pytest.mark.parametrize("granted", [True, False], ids=["granted", "revoked"])
def test_a_replaced_plugin_runs_with_the_operators_current_override_permission(active, stock_tool, granted):
    """The permission has to hold after publication too: handlers use it long after register() returned."""
    manager, root = active
    _grant_override(root, not granted)
    manager.discover_and_load(force=True)
    _grant_override(root, granted)
    _publish(root, "reload_alpha", 2,
             "def handler(args):\n    from tools.registry import registry\n    " + _TAKE_STOCK_TOOL)
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    try:
        registry.get_entry("reload_alpha_one", scope=manager.scope_key).handler({})
    except Exception:
        assert not granted  # a refused override may raise
    try:
        expected = "plugin" if granted else "stock"
        assert registry.get_entry(stock_tool, scope=manager.scope_key).handler({}) == expected
    finally:
        registry.deregister(stock_tool, scope=manager.scope_key)


@pytest.mark.parametrize("meanwhile", [
    "config.write_text(config.read_text().replace('[reload_alpha, ', '['))",
    "index.write_text(index.read_text().replace('\"generation\": 2', '\"generation\": 3'))",
], ids=["disabled", "superseded"])
def test_a_replacement_overtaken_while_it_registers_is_not_published(active, meanwhile):
    manager, root = active
    previous = _live_tool("reload_alpha_one")
    _publish(root, "reload_alpha", 2,
             "    from pathlib import Path\n"
             f"    config = Path({str(root.parent / 'config.yaml')!r})\n"
             f"    index = Path({str(root / '.install-metadata.json')!r})\n"
             f"    {meanwhile}\n")
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert _live_tool("reload_alpha_one") is previous


def test_an_update_that_drops_a_tool_needs_a_fresh_activation(active):
    manager, root = active
    one, two = _live_tool("reload_alpha_one"), _live_tool("reload_alpha_two")
    _publish(root, "reload_alpha", 2,
             "def register(ctx):\n"
             "    ctx.register_tool('reload_alpha_one', 'reload_alpha', {'name': 'reload_alpha_one'}, handler)\n")
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert (_live_tool("reload_alpha_one"), _live_tool("reload_alpha_two")) == (one, two)
    assert activate_published(manager, "reload_alpha") is None


def _events(monkeypatch, *names):
    events = SimpleNamespace(**{name: threading.Event() for name in names})
    monkeypatch.setitem(sys.modules, "reload_test_events", events)
    return events


def test_disabling_a_plugin_while_its_replacement_registers_keeps_it_unloaded(active, monkeypatch):
    manager, root = active
    events = _events(monkeypatch, "entered", "release")
    monkeypatch.setattr(plugins_loader, "_LOAD_TIMEOUT_SECS", 60)
    _publish(root, "reload_alpha", 2,
             "    from reload_test_events import entered, release\n"
             "    entered.set()\n"
             "    assert release.wait(timeout=30)\n")
    with ThreadPoolExecutor(max_workers=1) as pool:
        update = pool.submit(manager.reload_changed_plugins, {"reload_alpha"})
        try:
            assert events.entered.wait(timeout=10)
            manager.unload("reload_alpha")
        finally:
            events.release.set()
        assert update.result(timeout=10) == set()
    assert registry.get_entry("reload_alpha_one") is None
    assert registry.get_entry("reload_alpha_two") is None


def test_a_replacement_that_overruns_its_deadline_gets_no_permission_and_leaves_nothing(
        active, stock_tool, monkeypatch):
    manager, root = active
    events = _events(monkeypatch, "release", "finished")
    _grant_override(root, True)
    manager.discover_and_load(force=True)
    previous = _live_tool("reload_alpha_one")
    _publish(root, "reload_alpha", 2,
             "    from reload_test_events import release, finished\n"
             "    from tools.registry import registry\n"
             "    release.wait(timeout=30)\n"
             "    try:\n        " + _TAKE_STOCK_TOOL +
             "    except Exception:\n        pass\n"  # the abandoned register() carries on to the end
             "    finally:\n        finished.set()\n")
    stable = plugins_loader._stable_name(manager._plugins["reload_alpha"].module.__name__)

    def packages() -> set[str]:
        return {name for name in list(sys.modules)
                if name.count(".") == 1 and plugins_loader._stable_name(name) == stable}

    gc.collect()
    known = packages()
    monkeypatch.setattr(plugins_loader, "_LOAD_TIMEOUT_SECS", 2)
    try:
        assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    finally:
        events.release.set()
    assert events.finished.wait(timeout=10)
    wait_until(lambda: packages() <= known, what="the abandoned candidate's modules to be dropped")
    try:
        assert _live_tool("reload_alpha_one") is previous and previous.handler({}) == 1
        assert registry.get_entry(stock_tool, scope=manager.scope_key).handler({}) == "stock"
    finally:
        registry.deregister(stock_tool, scope=manager.scope_key)


@pytest.mark.parametrize("change", ["replaced", "disabled", "reinstalled"])
def test_a_call_in_flight_finishes_on_its_own_version(active, monkeypatch, change):
    manager, root = active
    events = _events(monkeypatch, "entered", "release")
    _publish(root, "reload_alpha", 2,
             "def handler(args):\n"
             "    from reload_test_events import entered, release\n"
             "    entered.set()\n"
             "    assert release.wait(timeout=30)\n"
             "    from .lazy import VALUE\n"
             "    return VALUE\n")
    assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
    with ThreadPoolExecutor(max_workers=1) as pool:
        # Nothing but the running call keeps the version it started in.
        call = pool.submit(lambda: _live_tool("reload_alpha_one").handler({}))
        try:
            assert events.entered.wait(timeout=10)
            if change == "replaced":
                _publish(root, "reload_alpha", 3)
                assert manager.reload_changed_plugins({"reload_alpha"}) == {"reload_alpha"}
            else:
                manager.unload("reload_alpha")
            if change == "reinstalled":
                _publish(root, "reload_alpha", 1)
                manager.discover_and_load(force=True)
            gc.collect()
        finally:
            events.release.set()
        assert call.result(timeout=10) == 2


def test_an_update_that_starts_to_override_needs_the_operators_grant(active):
    """A hot replacement would publish it without asking; full discovery checks the grant."""
    manager, root = active
    previous = _live_tool("reload_alpha_one")
    _publish(root, "reload_alpha", 2, options=", override=True")
    reconcile_publications(manager, audit=False)
    assert _live_tool("reload_alpha_one") is previous
    assert activate_published(manager, "reload_alpha") is None


@pytest.mark.parametrize("why", ["needs_full_discovery", "another_install_is_running"])
def test_only_a_release_that_failed_is_reported_as_broken(active, monkeypatch, why):
    from hermes_cli.plugins_activation import failed_activation
    from pm import paths
    from pm.environments import install_state_dir

    manager, root = active
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    _publish(root, "reload_alpha", 2, "    ctx.register_hook('post_tool_call', lambda **kwargs: None)\n"
             if why == "needs_full_discovery" else "    raise RuntimeError('broken')\n")
    reconcile_publications(manager, audit=False)
    assert manager._plugins["reload_alpha"].reload_failure is not None
    if why == "another_install_is_running":
        assert "previous version is still running" in failed_activation("reload_alpha")
        state = install_state_dir(paths.repo_root())
        state.mkdir(parents=True, exist_ok=True)
        (state / "publication.json").write_text("{}", encoding="utf-8")
    assert failed_activation("reload_alpha") == "Plugin did not load in the backend"


def test_safe_mode_runs_no_update(active, monkeypatch):
    manager, root = active
    previous = _live_tool("reload_alpha_one")
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    _publish(root, "reload_alpha", 2)
    assert manager.reload_changed_plugins({"reload_alpha"}) == set()
    assert _live_tool("reload_alpha_one") is previous


def test_the_gateways_update_watch_replaces_an_updated_tool(active, monkeypatch):
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from hermes_constants import hermes_home_key

    manager, root = active
    home = root.parent
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {hermes_home_key(home): manager})
    _publish(root, "reload_alpha", 2)
    _watch_plugin_updates((home,), False, False)
    assert registry.get_entry("reload_alpha_one").handler({}) == 2
