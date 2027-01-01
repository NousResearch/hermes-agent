"""An updated ``$HERMES_HOME`` provider plugin is swapped in whole by the forced plugin sweep.

Regression for #153300: a provider plugin was imported once per process and never again, so an update reached
a running gateway only through files the plugin imported lazily (inside ``create_client``), which then ran
against siblings still loaded from the old tree ("cannot import name ..."). The update surfaces meanwhile said
nothing of the plugin needed a restart.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

_INIT = textwrap.dedent("""
    from providers import register_provider
    from providers.base import ProviderProfile
    from .setup import fn  # imported at load, like the DirectSDK plugin's directsdk_setup

    class Profile(ProviderProfile):
        def create_client(self, **kw):
            from .client import Client  # imported on first use, like `from .directsdk import Client`
            return Client(**kw)

    register_provider(Profile(name="demo-provider", aliases=ALIASES,
                              base_url="process://demo-provider", auth_type="external_process"))
""")


def _write(plugin: Path, version: int, *, extra: bool = False, broken: bool = False) -> None:
    """One release of the demo plugin; ``extra`` also registers a second profile and a second alias, ``broken``
    raises at import after loading its ``setup`` submodule."""
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: demo-provider\nkind: model-provider\nversion: {version}.0\n")
    (plugin / "setup.py").write_text(f"def fn():\n    return 'v{version}'\n")
    # A client file from one release running against another release's ``setup`` reports "mixed".
    (plugin / "client.py").write_text(
        f"from .setup import fn\nclass Client:\n    def __init__(self, **kw):\n"
        f"        self.version = fn() if fn() == 'v{version}' else 'mixed'\n")
    tail = ""
    if extra:
        tail += ('register_provider(ProviderProfile(name="demo-extra", base_url="process://demo-extra", '
                 'auth_type="external_process"))\n')
    if broken:
        tail += "raise RuntimeError('broken release')\n"
    aliases = ("demo-alias", "demo-old") if extra else ("demo-alias",)
    (plugin / "__init__.py").write_text(f"ALIASES = {aliases!r}\n" + _INIT + tail)
    # Every release gets newer files than the last, as an update writes them.
    stamp = (version + 1) * 10**12
    for path in plugin.rglob("*"):
        if path.is_file():
            os.utime(path, ns=(stamp, stamp))
    shutil.rmtree(plugin / "__pycache__", ignore_errors=True)


def _reset_providers():
    import providers

    providers._REGISTRY.clear()
    providers._ALIASES.clear()
    providers._HOME_LAYERS.clear()
    providers._PROVIDER_LIST_CACHE = None
    providers._discovered = False
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _reset_providers()
    yield tmp_path / "plugins" / "demo-provider"
    _reset_providers()


def _forced_sweep():
    """What the gateway's ``reload-plugins`` verb runs after an install / enable / update."""
    from hermes_cli.plugins import PluginManager

    manager = PluginManager()
    manager.discover_and_load(force=True)
    return manager


def _journal(plugin: Path) -> Path:
    from pm import paths
    from pm.environments import install_key

    journal = plugin.parents[1] / "installs" / install_key(paths.repo_root()) / "publication.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    return journal


def test_pending_provider_update_never_runs_code_or_withdraws_live_profile(plugin):
    from providers import get_provider_profile, refresh_bound_home

    _write(plugin, 1)
    live = get_provider_profile("demo-provider")
    journal = _journal(plugin)
    journal.write_text("{}")
    shutil.rmtree(plugin)
    refresh_bound_home()
    assert get_provider_profile("demo-provider") is live

    marker = plugin.parents[1] / "ran"
    _write(plugin, 2)
    with (plugin / "__init__.py").open("a") as stream:
        stream.write(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    refresh_bound_home()
    assert not marker.exists()
    assert get_provider_profile("demo-provider") is live

    _write(plugin, 1)
    journal.unlink()  # rollback
    refresh_bound_home()
    assert get_provider_profile("demo-provider") is live
    _write(plugin, 3)
    refresh_bound_home()
    assert get_provider_profile("demo-provider").create_client().version == "v3"


def test_publication_started_during_import_does_not_publish_staged_profile(plugin):
    from providers import get_provider_profile, refresh_bound_home

    _write(plugin, 1)
    live = get_provider_profile("demo-provider")
    journal = _journal(plugin)
    _write(plugin, 2, extra=True)
    with (plugin / "__init__.py").open("a") as stream:
        stream.write(f"from pathlib import Path\nPath({str(journal)!r}).touch()\n")
    refresh_bound_home()
    assert journal.is_file()
    assert get_provider_profile("demo-provider") is live
    assert get_provider_profile("demo-extra") is None
    _write(plugin, 2, extra=True)
    journal.unlink()
    refresh_bound_home()
    assert get_provider_profile("demo-extra") is not None
    assert get_provider_profile("demo-provider").create_client().version == "v2"


@pytest.mark.parametrize("next_look", ["update watch", "ordinary lookup"])
def test_a_scan_that_waited_for_a_discarded_import_does_not_count_the_release_as_seen(plugin, monkeypatch, next_look):
    """Two threads scan while another plugin's install commits: the importer drops what it staged, and the
    thread that waited for it must not record that release as loaded."""
    import threading
    from types import SimpleNamespace

    from providers import get_provider_profile, plugin_reload, refresh_bound_home, refresh_published_home

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    events = SimpleNamespace(entered=threading.Event(), release=threading.Event(), waiting=threading.Event())
    monkeypatch.setitem(sys.modules, "provider_test_events", events)
    index = plugin.parent / ".install-metadata.json"

    def receipts(**versions: int) -> None:
        index.write_text(json.dumps({name.replace("_", "-"): {"generation": g, "published_digest": "0" * 64}
                                     for name, g in versions.items()}))

    _write(plugin, 1)
    receipts(demo_provider=1)
    os.utime(plugin.parent, ns=(10**12, 10**12))  # an update leaves the folder above as it was
    assert get_provider_profile("demo-provider").create_client().version == "v1"
    _write(plugin, 2)
    with (plugin / "__init__.py").open("a") as stream:
        stream.write("from provider_test_events import entered, release\nentered.set()\nrelease.wait(30)\n")
    receipts(demo_provider=2)
    first = threading.Thread(target=refresh_published_home, daemon=True)  # the update watch
    first.start()
    assert events.entered.wait(10)
    receipts(demo_provider=2, other=1)  # another plugin finishes installing
    (done, _importer), = plugin_reload._in_flight.values()
    wait = done.wait

    def waited(timeout=None):
        events.waiting.set()
        finished = wait(timeout)
        first.join(10)
        return finished

    done.wait = waited
    second = threading.Thread(target=refresh_bound_home, daemon=True)  # that install's activation
    second.start()
    assert events.waiting.wait(10)
    events.release.set()
    second.join(20)
    assert not first.is_alive() and not second.is_alive()
    if next_look == "update watch":
        refresh_published_home()
    else:  # a one-off CLI process has no watch
        monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 0)
    assert get_provider_profile("demo-provider").create_client().version == "v2"


def test_an_unreadable_provider_does_not_make_the_update_watch_rerun_a_broken_one(plugin, monkeypatch):
    from providers import get_provider_profile, plugin_reload, refresh_published_home

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    runs = plugin.parents[1] / "runs"
    runs.write_text("")
    _write(plugin, 1, broken=True)
    (plugin / "__init__.py").write_text(f"open({str(runs)!r}, 'a').write('x')\n" + (plugin / "__init__.py").read_text())
    locked = plugin.parent / "locked-provider"
    locked.mkdir()
    (locked / "plugin.yaml").write_text("name: locked-provider\nkind: model-provider\n")
    (locked / "__init__.py").write_text("")
    real = plugin_reload.tree_fingerprint

    def fingerprint(directory):
        if directory.name == "locked-provider":
            raise PermissionError("not readable by this user")
        return real(directory)

    monkeypatch.setattr(plugin_reload, "tree_fingerprint", fingerprint)
    get_provider_profile("demo-provider")
    before = runs.read_text()
    for _ in range(3):
        refresh_published_home()
    assert before and runs.read_text() == before


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_refresh_sees_nested_source_with_identical_size_and_timestamp(plugin, isolation):
    from providers import get_provider_profile, refresh_bound_home

    _write(plugin, 1)
    (plugin.parents[1] / "config.yaml").write_text(f"plugins:\n  isolation: {isolation}\n")
    package = plugin / "helpers"
    package.mkdir()
    (package / "__init__.py").write_text("")
    source = package / "settings.py"
    source.write_text("VERSION = 'one'\n")
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "from .helpers.settings import VERSION\n"
        "class Profile(ProviderProfile):\n"
        "    def build_extra_body(self, **kwargs):\n"
        "        return {'version': VERSION}\n"
        "register_provider(Profile(name='demo-provider', base_url='https://demo.example/' + VERSION))\n"
    )
    held = get_provider_profile("demo-provider")
    assert held.base_url.endswith("/one")
    before = source.stat()
    source.write_text("VERSION = 'two'\n")
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    refresh_bound_home()
    updated = get_provider_profile("demo-provider")
    assert updated.base_url.endswith("/two")
    assert held.base_url.endswith("/one")
    # A held proxy may make its first call after the update, in a fresh plugin host.
    from hermes_cli.plugins import get_plugin_manager

    try:
        assert updated.build_extra_body(session_id="s") == {"version": "two"}
        assert held.build_extra_body(session_id="s") == {"version": "one"}
    finally:
        if isolation == "host" and (host := get_plugin_manager()._running_plugin_host()):
            host.shutdown()
    refresh_bound_home()
    assert get_provider_profile("demo-provider") is updated


def test_an_update_serves_new_sessions_whole_while_old_clients_stay_on_their_version(plugin):
    from providers import get_provider_profile

    _write(plugin, 1, extra=True)
    before = get_provider_profile("demo-provider")  # loaded, but its lazy ``client`` not imported yet
    assert get_provider_profile("demo-extra") is not None and get_provider_profile("demo-old") is before

    _write(plugin, 2)
    _forced_sweep()

    assert get_provider_profile("demo-provider").create_client().version == "v2"
    assert get_provider_profile("demo-alias") is get_provider_profile("demo-provider")
    # A profile and an alias the new release dropped are gone.
    assert get_provider_profile("demo-extra") is None and get_provider_profile("demo-old") is None
    # An agent still holding the old profile imports its lazy file for the first time now: still v1, no mix.
    assert before.create_client().version == "v1"


def test_the_frozen_copy_leaves_out_the_trees_the_provider_never_imports(plugin):
    # Regression for #159414: tests/ and evals/ were copied under the long snapshot prefix, so one deep test file
    # passed Windows' MAX_PATH and the plugin never staged ("Could not stage provider plugin").
    from providers import get_provider_profile

    _write(plugin, 1)
    for skipped in ("tests", "evals", "nested/tests"):
        (plugin / skipped).mkdir(parents=True)
        (plugin / skipped / "test_client.py").write_text("")
    (plugin / "nested" / "data.json").write_text("{}")
    (plugin / "data").mkdir()
    for kept in ("tests", "evals"):  # regular runtime files that merely share a skipped dir's name
        (plugin / "data" / kept).write_text(kept)

    profile = get_provider_profile("demo-provider")
    copy = Path(sys.modules[type(profile).__module__].__file__).parent

    assert copy != plugin and profile.create_client().version == "v1"
    assert (copy / "nested" / "data.json").is_file()
    assert [(copy / "data" / n).read_text() for n in ("tests", "evals")] == ["tests", "evals"]
    assert not [p for p in copy.rglob("*") if p.is_dir() and p.name in ("tests", "evals")]


@pytest.mark.platforms("windows")
def test_the_frozen_copy_stages_and_cleans_up_paths_past_windows_max_path(plugin):
    # Even without tests/ and evals/, a long plugin name plus deep non-test modules exceeds Windows' 260-char
    # MAX_PATH during snapshot staging, import and cleanup unless every path, the one CPython imports from
    # included, uses long_root() (runs with LongPathsEnabled=0 in windows-venv-e2e).
    from pm.filesystem import long_root
    from providers import get_provider_profile, plugin_reload

    long_plugin = plugin.parent / "claude-subscription-directsdk-experimental"
    _write(long_plugin, 1)
    deep_rel = Path("a" * 50) / ("b" * 50) / ("c" * 50) / ("d" * 50 + ".py")
    for pkg in (deep_rel.parents[2], deep_rel.parents[1], deep_rel.parent):
        (long_root(long_plugin) / pkg).mkdir()
        (long_root(long_plugin) / pkg / "__init__.py").write_text("")
    (long_root(long_plugin) / deep_rel).write_text("VALUE = 'deep'\n")
    with (long_plugin / "__init__.py").open("a", encoding="utf-8") as init:  # imported at load
        init.write(f"from .{'.'.join(deep_rel.with_suffix('').parts)} import VALUE as DEEP\n")

    try:
        profile = get_provider_profile("demo-provider")
        copy = Path(sys.modules[type(profile).__module__].__file__).parent

        assert profile.create_client().version == "v1"
        assert sys.modules[type(profile).__module__].DEEP == "deep"
        assert copy.name == long_plugin.name
        assert len(str(copy / deep_rel)) > 260
        assert (long_root(copy) / deep_rel).is_file()

        # Release the staged slot directly (leaving the process's own root and owner.lock intact)
        # to verify _release_root's long_root() cleanup removes files past Windows MAX_PATH.
        plugin_reload._release_root(copy.parent, None, os.getpid())
        assert not long_root(copy.parent).exists()
    finally:
        shutil.rmtree(long_root(long_plugin), ignore_errors=True)


def test_a_rolled_back_release_serves_again_after_its_successor(plugin):
    # v1's exact files (bytes and mtimes) come back after v2, e.g. a rollback that preserves timestamps: the
    # tree's fingerprint is v1's again while v1's package is still loaded, so importing it is a no-op.
    from providers import get_provider_profile

    _write(plugin, 1, extra=True)
    v1 = get_provider_profile("demo-provider")
    _write(plugin, 2)
    _forced_sweep()
    assert get_provider_profile("demo-provider").create_client().version == "v2"

    _write(plugin, 1, extra=True)
    _forced_sweep()

    assert get_provider_profile("demo-provider") is v1  # v1's registrations, not none and not v2's
    assert v1.create_client().version == "v1"
    assert get_provider_profile("demo-alias") is v1 and get_provider_profile("demo-old") is v1
    assert get_provider_profile("demo-extra") is not None


def test_a_broken_update_keeps_the_previous_version_and_says_so(plugin):
    from hermes_cli.plugins_activation import activation_hint, find_activation, plugin_activation_summary
    from providers import get_provider_profile
    from tui_gateway.contracts.tools_mcp_plugins import PluginActivation

    _write(plugin, 1)
    get_provider_profile("demo-provider")

    def update_to(version: int, **kw) -> dict:
        _write(plugin, version, **kw)
        manager = _forced_sweep()
        key = next(k for k in manager._plugins if k.endswith("demo-provider"))
        summary = find_activation([plugin_activation_summary(manager, key)], "demo-provider")
        PluginActivation.model_validate(summary)  # the shape Desktop / TUI clients receive
        return {"gateway_reloaded": True, "activation": summary}

    assert "model provider (new sessions use this version)" in activation_hint(update_to(2))

    hint = activation_hint(update_to(3, broken=True))
    assert "failed to load (RuntimeError: broken release)" in hint and "previous version keeps serving" in hint
    assert get_provider_profile("demo-provider").create_client().version == "v2"

    # The fixed release after it loads clean: nothing the broken one half-imported is reused.
    assert "new sessions use this version" in activation_hint(update_to(4))
    assert get_provider_profile("demo-provider").create_client().version == "v4"


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_update_missing_its_code_keeps_the_previous_version_until_the_plugin_is_gone(plugin, isolation):
    from hermes_cli.plugins_activation import plugin_activation_summary
    from providers import get_provider_profile

    config = plugin.parents[1] / "config.yaml"

    def configure(**plugins) -> None:
        config.write_text(json.dumps({"plugins": {"isolation": isolation, **plugins}}))

    def summary() -> dict:
        return plugin_activation_summary(_forced_sweep(), "demo-provider")

    code = plugin / "__init__.py"

    def install(version: int) -> None:
        _write(plugin, version)
        if isolation == "host":  # a profile with its own create_client cannot cross to the host
            code.write_text("from providers import register_provider\nfrom providers.base import ProviderProfile\n"
                            "register_provider(ProviderProfile(name='demo-provider', base_url='https://demo.example/v1'))\n")

    configure()
    install(1)
    live = get_provider_profile("demo-provider")
    assert live is not None and summary()["activated_now"] == {"provider": ["demo-provider"]}

    code.rename(plugin / "__init__.py.bak")
    broken = summary()
    assert get_provider_profile("demo-provider") is live
    assert broken["activated_now"] == {} and "__init__.py is missing" in broken["load_error"]

    (plugin / "__init__.py.bak").rename(code)  # the same tree is back: served, and no longer reported broken
    restored = summary()
    assert get_provider_profile("demo-provider") is live
    assert restored["activated_now"] == {"provider": ["demo-provider"]} and "load_error" not in restored

    code.unlink()
    configure(disabled=["demo-provider"])
    _forced_sweep()
    assert get_provider_profile("demo-provider") is None  # turned off while incomplete

    configure()
    install(2)
    _forced_sweep()
    assert get_provider_profile("demo-provider") is not None
    code.unlink()
    (plugin / "plugin.yaml").unlink()
    _forced_sweep()
    assert get_provider_profile("demo-provider") is None  # removed: leftover files are no plugin


@pytest.mark.parametrize("parent", ["plugins", "plugins/model-providers"])
def test_removing_the_rest_of_an_incomplete_update_clears_its_load_error(plugin, parent):
    from providers import get_provider_profile, plugin_load_error

    plugin = plugin.parents[1] / parent / plugin.name
    _write(plugin, 1)
    assert get_provider_profile("demo-provider") is not None
    (plugin / "__init__.py").unlink()
    _forced_sweep()
    assert "__init__.py is missing" in plugin_load_error("demo-provider")

    (plugin / "plugin.yaml").unlink()
    _forced_sweep()
    assert get_provider_profile("demo-provider") is None
    assert not plugin_load_error("demo-provider")


_FOLDERS = pytest.mark.parametrize("served, leftover", [("plugins", "plugins/model-providers"),
                                                         ("plugins/model-providers", "plugins")])


@_FOLDERS
def test_a_leftover_folder_without_code_does_not_mark_the_provider_served_from_another(plugin, served, leftover):
    from hermes_cli.auth_oauth_grants import _declared_single_use
    from hermes_cli.plugins_activation import plugin_activation_summary
    from providers import get_provider_profile, plugin_load_errors

    working, empty = (plugin.parents[1] / parent / plugin.name for parent in (served, leftover))
    _write(working, 1)
    empty.mkdir(parents=True)
    shutil.copy(working / "plugin.yaml", empty)
    live = get_provider_profile("demo-provider")
    for _ in range(2):  # the first scan imports the working folder, the next ones find it unchanged
        manager = _forced_sweep()
        assert get_provider_profile("demo-provider") is live is not None
        assert plugin_load_errors() == {} and _declared_single_use("unrelated-provider") is None
        for key in (k for k in manager._plugins if k.endswith("demo-provider")):
            assert plugin_activation_summary(manager, key)["activated_now"] == {"provider": ["demo-provider"]}


def test_a_companion_package_without_code_does_not_mark_a_provider_plugin_of_the_same_folder_name(plugin):
    from providers import get_provider_profile, plugin_load_errors

    _write(plugin, 1)
    kit = plugin.parent / "kit"
    (kit / plugin.name).mkdir(parents=True)
    (kit / "plugin.yaml").write_text(f"name: kit\nprovides_model_providers: [{plugin.name}]\n")
    (kit / "__init__.py").write_text("def register(ctx):\n    pass\n")
    shutil.copy(plugin / "plugin.yaml", kit / plugin.name)
    (plugin.parents[1] / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["kit"]}}))
    _forced_sweep()
    assert get_provider_profile("demo-provider") is not None and plugin_load_errors() == {}
    (plugin / "__init__.py").unlink()  # now nothing complete carries the name
    _forced_sweep()
    assert "__init__.py is missing" in plugin_load_errors()[plugin.name]


@_FOLDERS
def test_only_the_folder_that_provides_a_provider_keeps_it_serving_without_its_code(plugin, served, leftover):
    from providers import get_provider_profile, plugin_load_errors

    working, empty = (plugin.parents[1] / parent / plugin.name for parent in (served, leftover))
    _write(working, 1)
    empty.mkdir(parents=True)
    shutil.copy(working / "plugin.yaml", empty)
    live = get_provider_profile("demo-provider")
    (working / "__init__.py").unlink()  # half-written: this folder does count
    _forced_sweep()
    assert get_provider_profile("demo-provider") is live
    assert os.path.normcase(working / "__init__.py") in os.path.normcase(plugin_load_errors()["demo-provider"])

    shutil.rmtree(working)  # removed: the leftover never provided it, so it does not keep it serving
    _forced_sweep()
    assert get_provider_profile("demo-provider") is None


@pytest.mark.parametrize("removed, serving", [("plugins", False), ("plugins/model-providers", True)])
def test_a_second_folder_that_fails_to_import_does_not_take_over_the_served_provider(plugin, removed, serving):
    from hermes_cli.auth_oauth_grants import _declared_single_use
    from providers import get_provider_profile, plugin_load_error

    nested = plugin.parent / "model-providers" / plugin.name
    _write(plugin, 1)
    live = get_provider_profile("demo-provider")
    (plugin / "__init__.py").unlink()
    _write(nested, 2, broken=True)
    _forced_sweep()
    assert get_provider_profile("demo-provider") is live is not None
    assert "broken release" in plugin_load_error("demo-provider")

    shutil.rmtree(plugin.parents[1] / removed / plugin.name)
    if not serving:  # the folder that provided it is gone; the other one never did
        (nested / "__init__.py").unlink()
    _forced_sweep()
    assert get_provider_profile("demo-provider") is (live if serving else None)
    assert plugin_load_error("demo-provider").startswith("incomplete plugin")
    assert _declared_single_use("unrelated") is True


def test_a_provider_moved_unchanged_to_the_other_folder_is_kept_by_its_new_folder(plugin):
    from providers import get_provider_profile, plugin_load_error

    nested = plugin.parent / "model-providers" / plugin.name
    _write(plugin, 1)
    assert get_provider_profile("demo-provider") is not None
    nested.parent.mkdir()
    plugin.rename(nested)
    _forced_sweep()
    live = get_provider_profile("demo-provider")
    (nested / "__init__.py").unlink()
    _forced_sweep()
    assert get_provider_profile("demo-provider") is live is not None
    assert plugin_load_error("demo-provider").startswith("incomplete plugin")


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_provider_moved_to_the_other_plugin_folder_is_served_from_there(tmp_path, monkeypatch, isolation):
    """Its saved logins stay usable too, which takes knowing what the folder that is left registered."""
    from hermes_cli.plugins import get_plugin_manager
    from providers import _home_layer, get_provider_profile, refresh_bound_home, user_provider_package

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [demo-provider]\n  isolation: {isolation}\n", encoding="utf-8")
    first, second = tmp_path / "plugins" / "model-providers" / "demo-provider", tmp_path / "plugins" / "demo-provider"
    first.mkdir(parents=True)
    (first / "plugin.yaml").write_text("name: demo-provider\nkind: model-provider\nversion: 1.0\n", encoding="utf-8")
    (first / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='demo-provider', base_url='https://demo.invalid/v1'))\n",
        encoding="utf-8")
    _reset_providers()
    try:
        assert get_provider_profile("demo-provider") is not None
        assert user_provider_package("demo-provider") == first
        before = dict(_home_layer().trees)
        shutil.copytree(first, second)
        refresh_bound_home()
        # Both folders publish the name now, so neither alone may use its logins. Both were loaded, so no error.
        assert user_provider_package("demo-provider") is None
        shutil.rmtree(first)
        refresh_bound_home()
        assert get_provider_profile("demo-provider") is not None
        assert user_provider_package("demo-provider") == second
        assert _home_layer().trees != before
    finally:
        if host := get_plugin_manager()._running_plugin_host():
            host.shutdown()
        _reset_providers()


def test_removing_one_of_two_folders_with_equal_sizes_and_times_serves_the_others_code(plugin):
    from providers import get_provider_profile

    nested = plugin.parent / "model-providers" / plugin.name
    _write(nested, 1)
    _write(plugin, 2)
    for path in (*nested.iterdir(), *plugin.iterdir()):
        os.utime(path, (1, 1))
    assert get_provider_profile("demo-provider").create_client().version == "v2"
    shutil.rmtree(plugin)
    _forced_sweep()
    assert get_provider_profile("demo-provider").create_client().version == "v1"
    _write(plugin, 2)
    for path in plugin.iterdir():
        os.utime(path, (1, 1))
    _forced_sweep()  # added to a running process
    assert get_provider_profile("demo-provider").create_client().version == "v2"


def test_a_working_companion_package_does_not_hide_a_provider_plugin_of_the_same_name_without_code(plugin):
    from hermes_cli.auth_oauth_grants import _declared_single_use
    from hermes_cli.plugins_activation import plugin_activation_summary
    from providers import get_provider_profile, plugin_load_error

    _write(plugin, 1)
    live = get_provider_profile("demo-provider")
    (plugin / "__init__.py").unlink()
    kit = plugin.parent / "kit"
    (kit / plugin.name).mkdir(parents=True)
    (kit / "plugin.yaml").write_text(f"name: kit\nprovides_model_providers: [{plugin.name}]\n")
    (kit / "__init__.py").write_text("def register(ctx):\n    pass\n")
    shutil.copy(plugin / "plugin.yaml", kit / plugin.name)
    (kit / plugin.name / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='kit-route', base_url='https://kit.example/v1'))\n")
    (plugin.parents[1] / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["kit"]}}))
    manager = _forced_sweep()
    assert get_provider_profile("demo-provider") is live is not None
    assert get_provider_profile("kit-route") is not None
    assert plugin_load_error("demo-provider").startswith("incomplete plugin")
    assert plugin_activation_summary(manager, "demo-provider")["activated_now"] == {}
    assert _declared_single_use("unrelated") is True


@pytest.mark.platforms("posix")  # a directory symlink
@pytest.mark.parametrize("sweep_between", [False, True])
def test_code_restored_after_its_profile_link_was_renamed_is_no_longer_reported_missing(
        tmp_path, monkeypatch, plugin, sweep_between):
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, get_plugin_manager
    from providers import get_provider_profile, plugin_load_error

    def sweep():  # by the process's own manager, which runs under the profile's name, not its directory
        get_plugin_manager().discover_and_load(force=True)

    _reset_plugin_managers_for_tests()
    target, profiles = tmp_path / "outside", tmp_path / "root" / "profiles"
    plugin = target / "plugins" / plugin.name
    _write(plugin, 1)
    profiles.mkdir(parents=True)
    (profiles / "ops").symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(profiles / "ops"))
    live = get_provider_profile("demo-provider")
    (plugin / "__init__.py").rename(plugin / "__init__.py.bak")
    sweep()
    assert "__init__.py is missing" in plugin_load_error("demo-provider")

    (profiles / "ops").rename(profiles / "ops2")
    monkeypatch.setenv("HERMES_HOME", str(profiles / "ops2"))
    if sweep_between:
        sweep()
        assert get_provider_profile("demo-provider") is live  # still the same half-written update
    (plugin / "__init__.py.bak").rename(plugin / "__init__.py")
    sweep()
    assert get_provider_profile("demo-provider") is live is not None
    assert plugin_load_error("demo-provider") == ""


def test_going_back_to_the_served_release_through_a_missing_file_clears_a_failed_updates_error(plugin):
    from providers import get_provider_profile, plugin_load_error

    _write(plugin, 1)
    live = get_provider_profile("demo-provider")
    _write(plugin, 2, broken=True)
    _forced_sweep()
    assert "broken release" in plugin_load_error("demo-provider")
    (plugin / "__init__.py").unlink()
    _forced_sweep()
    assert "__init__.py is missing" in plugin_load_error("demo-provider")
    _write(plugin, 1)
    _forced_sweep()
    assert get_provider_profile("demo-provider") is live and plugin_load_error("demo-provider") == ""


def test_a_provider_plugin_that_never_had_code_is_not_reported_active(plugin):
    from hermes_cli.plugins_activation import plugin_activation_summary

    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: demo-provider\nkind: model-provider\n")
    summary = plugin_activation_summary(_forced_sweep(), "demo-provider")
    assert summary["activated_now"] == {} and "__init__.py is missing" in summary["load_error"]


def test_a_recalled_plugin_is_withdrawn_even_when_its_code_is_missing(plugin, monkeypatch):
    import providers

    _write(plugin, 1)
    assert providers.get_provider_profile("demo-provider") is not None
    (plugin / "__init__.py").unlink()
    monkeypatch.setattr(providers, "_plugin_recalled", lambda _dir: True)
    _forced_sweep()
    assert providers.get_provider_profile("demo-provider") is None


@pytest.mark.platforms("posix")  # a file symlink
def test_a_hosted_provider_with_a_linked_readme_loads_updates_and_answers(plugin):
    from hermes_cli.plugins import get_plugin_manager
    from providers import get_provider_profile, refresh_bound_home

    (plugin.parents[1] / "config.yaml").parent.mkdir(parents=True, exist_ok=True)
    (plugin.parents[1] / "config.yaml").write_text("plugins:\n  isolation: host\n")
    _write(plugin, 1)
    (plugin / "README.md").write_text("x")
    (plugin / "README.zh.md").symlink_to("README.md")
    for version in (1, 2):
        (plugin / "__init__.py").write_text(
            "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
            "class Profile(ProviderProfile):\n"
            f"    def build_extra_body(self, **kwargs):\n        return {{'version': {version}}}\n"
            f"register_provider(Profile(name='demo-provider', base_url='https://demo.example/{version}'))\n")
        refresh_bound_home()
        profile = get_provider_profile("demo-provider")
        assert profile is not None and profile.base_url.endswith(f"/{version}")
    try:
        assert profile.build_extra_body(session_id="s") == {"version": 2}
    finally:
        if host := get_plugin_manager()._running_plugin_host():
            host.shutdown()


def _receipt(plugin: Path, generation: int) -> None:
    from pm.store import tree_digest

    (plugin.parent / ".install-metadata.json").write_text(json.dumps(
        {plugin.name: {"generation": generation, "published_digest": tree_digest(plugin)}}))


@pytest.mark.parametrize("change", ["broken", "edited"])
def test_the_update_watch_runs_provider_code_only_for_a_new_release(tmp_path, monkeypatch, change):
    """An import that failed is not repeated every tick, and a half-made edit is not picked up."""
    import providers
    from gateway.run_profile_reconcile import _watch_plugin_updates

    plugin = tmp_path / "plugins" / "demo-provider"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    runs = tmp_path / "runs"
    runs.write_text("")
    count = f"open({str(runs)!r}, 'a').write('x')\n"
    _reset_providers()
    try:
        _write(plugin, 1, broken=change == "broken")
        (plugin / "__init__.py").write_text(count + (plugin / "__init__.py").read_text())
        _receipt(plugin, 1)
        providers.refresh_bound_home()
        if change == "edited":
            _write(plugin, 2)
        before = runs.read_text()
        for _ in range(3):
            _watch_plugin_updates((tmp_path,), False, False)
        assert before and runs.read_text() == before
        if change == "edited":
            assert providers.get_provider_profile("demo-provider").create_client().version == "v1"
        _write(plugin, 3)
        _receipt(plugin, 2)
        _watch_plugin_updates((tmp_path,), False, False)
        assert providers.get_provider_profile("demo-provider").create_client().version == "v3"
    finally:
        _reset_providers()


@pytest.mark.parametrize("missed", ["same-size-and-times", "unreadable"])
def test_the_update_watch_still_finds_a_release_an_earlier_scan_missed(tmp_path, monkeypatch, missed):
    import providers
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from providers import plugin_reload

    plugin = tmp_path / "plugins" / "demo-provider"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 0)
    _reset_providers()

    def served() -> str:
        return providers.get_provider_profile("demo-provider").create_client().version

    def unreadable(*_args):
        raise PermissionError("locked by another program")

    try:
        _write(plugin, 1)
        _receipt(plugin, 1)
        assert served() == "v1"
        times = {path: path.stat().st_mtime_ns for path in plugin.rglob("*") if path.is_file()}
        _write(plugin, 2)
        _receipt(plugin, 2)
        if missed == "unreadable":
            with monkeypatch.context() as during:
                during.setattr(plugin_reload, "_candidate", unreadable)
                _watch_plugin_updates((tmp_path,), False, False)
        else:
            for path, stamp in times.items():
                if path.is_file():
                    os.utime(path, ns=(stamp, stamp))
            (tmp_path / "plugins" / "unrelated").mkdir()  # an ordinary lookup scans again
        assert served() == "v1"
        _watch_plugin_updates((tmp_path,), False, False)
        assert served() == "v2"
    finally:
        _reset_providers()


def test_a_package_that_stays_unreadable_does_not_run_a_broken_one_again(tmp_path, monkeypatch):
    import providers
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from hermes_cli import plugins_revision

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    locked, broken, runs = tmp_path / "plugins" / "demo-provider", tmp_path / "plugins" / "broken", tmp_path / "runs"
    runs.write_text("")
    read = plugins_revision.reload_revision

    def refuse(root, **kwargs):
        if Path(root).name == locked.name:
            raise PermissionError("locked by another program")
        return read(root, **kwargs)

    _reset_providers()
    try:
        _write(locked, 1)
        _receipt(locked, 1)
        providers.refresh_bound_home()
        _write(broken, 1, broken=True)
        (broken / "__init__.py").write_text(f"open({str(runs)!r}, 'a').write('x')\n" + (broken / "__init__.py").read_text())
        monkeypatch.setattr(plugins_revision, "reload_revision", refuse)
        providers.refresh_bound_home()
        before = runs.read_text()
        for _ in range(3):
            _watch_plugin_updates((tmp_path,), False, False)
        assert before and runs.read_text() == before
    finally:
        _reset_providers()


def test_a_first_lookup_during_another_install_finds_the_provider(tmp_path, monkeypatch):
    import providers
    from hermes_cli import plugins_revision

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _write(tmp_path / "plugins" / "demo-provider", 1)
    _reset_providers()

    def installing(_home):
        raise BlockingIOError("publication pending")

    try:
        with monkeypatch.context() as during:
            during.setattr(plugins_revision, "publication_versions", installing)
            assert providers.get_provider_profile("demo-provider").create_client().version == "v1"
        providers.refresh_published_home()
        assert providers._home_layer().published is not None
        assert providers.get_provider_profile("demo-provider").create_client().version == "v1"
    finally:
        _reset_providers()


def test_the_update_watch_refreshes_each_profiles_own_provider(tmp_path, monkeypatch):
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from providers import get_provider_profile

    homes = (tmp_path / "a", tmp_path / "b")
    monkeypatch.setenv("HERMES_HOME", str(homes[0]))
    _reset_providers()

    def served(home: Path) -> str:
        token = set_hermes_home_override(str(home))
        try:
            return get_provider_profile("demo-provider").create_client().version
        finally:
            reset_hermes_home_override(token)

    try:
        for home in homes:
            _write(home / "plugins" / "demo-provider", 1)
            _receipt(home / "plugins" / "demo-provider", 1)
            assert served(home) == "v1"
        _write(homes[1] / "plugins" / "demo-provider", 2)
        _receipt(homes[1] / "plugins" / "demo-provider", 2)
        # Discovery's own periodic check would hide a watch that refreshed the wrong home.
        monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
        _watch_plugin_updates(homes, True, False)
        assert (served(homes[0]), served(homes[1])) == ("v1", "v2")
    finally:
        _reset_providers()


@pytest.fixture
def hosted(plugin):
    """Installs a release of the demo provider whose code runs in the plugin host; returns its live profile."""
    from hermes_cli.plugins import get_plugin_manager
    from providers import get_provider_profile, refresh_bound_home

    (plugin.parents[1] / "config.yaml").write_text("plugins:\n  isolation: host\n")

    def install(init: str, **files: str):
        plugin.mkdir(parents=True, exist_ok=True)
        (plugin / "plugin.yaml").write_text("name: demo-provider\nkind: model-provider\n")
        (plugin / "__init__.py").write_text(
            "from pathlib import Path\nfrom providers import register_provider\n"
            "from providers.base import ProviderProfile\nHERE = Path(__file__).parent\n" + init)
        for name, text in files.items():
            (plugin / f"{name}.py").write_text(text)
        refresh_bound_home()
        return get_provider_profile("demo-provider")

    install.host = lambda: get_plugin_manager()._running_plugin_host()
    yield install
    if host := install.host():
        host.shutdown()


_HOSTED = """
class Demo(ProviderProfile):
    def build_extra_body(self, **context):
        from .later import VALUE
        data = HERE / "node_modules" / "bridge.js"
        return {"code": VALUE, "data": data.read_text(), "file": __file__}
register_provider(Demo(name="demo-provider", base_url=(HERE / "server.py").as_uri()))
"""


@pytest.mark.parametrize("record", ["same", "other"])
def test_a_held_provider_with_a_link_never_starts_another_publishers_code(plugin, hosted, record):
    """Its code is read where it is installed when a host process first needs it. An ordinary update may be there."""
    def publish(source: str) -> None:
        (plugin.parent / ".install-metadata.json").write_text(json.dumps({plugin.name: {"source": source}}))

    plugin.mkdir(parents=True)
    (plugin / "CHANGES.md").symlink_to("plugin.yaml")
    (plugin / "node_modules").mkdir()
    (plugin / "node_modules" / "bridge.js").write_text("data")
    publish("https://example.com/same")
    held = hosted(_HOSTED, later="VALUE = 1")
    warm = hosted(_HOSTED, later="VALUE = 1  # warm")
    assert warm.build_extra_body()["code"] == 1
    publish(f"https://example.com/{record}")
    fresh = hosted(_HOSTED, later="VALUE = 2  # next")
    assert fresh.build_extra_body()["code"] == 2
    assert warm.build_extra_body()["code"] == 1
    if record == "same":
        assert held.build_extra_body()["code"] == 2
    else:
        with pytest.raises(PermissionError, match="Another package replaced"):
            held.build_extra_body()


def test_a_held_hosted_provider_keeps_its_code_and_reads_files_where_it_is_installed(plugin, hosted):
    """Also once its host process was replaced. Nothing it stores or writes may name a place that goes away."""
    (plugin / "node_modules").mkdir(parents=True)
    data = plugin / "node_modules" / "bridge.js"
    data.write_text("first")
    held = hosted(_HOSTED, later="VALUE = 1")
    here = str(plugin / "__init__.py")
    current = hosted(_HOSTED, later="VALUE = 2")
    data.write_text("second")
    for _ in range(2):
        assert held.build_extra_body() == {"code": 1, "data": "second", "file": here}
        assert current.build_extra_body() == {"code": 2, "data": "second", "file": here}
        assert held.base_url == current.base_url == (plugin / "server.py").as_uri()
        hosted.host().shutdown()
    shutil.rmtree(plugin)
    with pytest.raises(FileNotFoundError, match="no longer installed"):
        held.build_extra_body()


def test_hosted_extraction_during_replacement_cannot_cache_another_release(plugin, monkeypatch):
    from hermes_cli import plugin_host_profiles as profiles

    _write(plugin, 1)
    init = plugin / "__init__.py"
    original = (
        "from providers import register_provider\n"
        "from providers.base import ProviderProfile\n"
        "register_provider(ProviderProfile(name='demo-provider', base_url='https://demo.example/one'))\n"
    )
    init.write_text(original)
    revision = profiles.HostedRevision(plugin)
    name = "_hermes_user_provider_demo_" + revision.code
    extract = profiles._extract

    def replace_then_rollback(*args):
        init.write_text(original.replace("/one", "/two"))
        try:
            return extract(*args)
        finally:
            init.write_text(original)

    with monkeypatch.context() as patch:
        patch.setattr(profiles, "_extract", replace_then_rollback)
        first, _ = profiles.load_hosted_profiles(plugin, name, archive=revision)
    monkeypatch.setattr(profiles, "_extract", lambda *_: pytest.fail("cache miss on rollback"))
    cached, _ = profiles.load_hosted_profiles(plugin, name, archive=profiles.HostedRevision(plugin))
    assert cached[0].base_url == first[0].base_url == "https://demo.example/one"


def test_an_extraction_that_read_changing_data_is_not_cached(plugin, monkeypatch):
    from hermes_cli import plugin_host_profiles as profiles

    _write(plugin, 1)
    (plugin / "models.json").write_text("one")
    revision = profiles.HostedRevision(plugin)

    def extract(*_):
        (plugin / "models.json").write_text("other")
        return {"profiles": []}

    monkeypatch.setattr(profiles, "_extract", extract)
    profiles.load_hosted_profiles(plugin, revision.code, archive=revision)
    assert not profiles._cache_file(plugin).exists()


def test_hosted_proxy_reads_its_captured_manifest_during_rollback(plugin, monkeypatch):
    from hermes_cli import plugin_host_profiles as profiles
    from hermes_cli.plugin_sdk import services

    _write(plugin, 1)
    path = plugin / "plugin.yaml"
    original = b"\xef\xbb\xbfname: demo-provider\r\nkind: model-provider\r\nrequires_env: [ORIGINAL]\r\n"
    path.write_bytes(original)
    revision = profiles.HostedRevision(plugin)
    parse = services.model_manifest

    def temporary_install(*args, **kwargs):
        path.write_bytes(original.replace(b"ORIGINAL", b"REPLACEMENT"))
        try:
            return parse(*args, **kwargs)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(services, "model_manifest", temporary_install)
    monkeypatch.setattr(profiles, "_cached_extraction", lambda *_: {"profiles": [{"name": "demo-provider"}]})
    monkeypatch.setattr(profiles, "_profile_proxy", lambda base, address, name, entry, manifest, **kw: manifest)
    captured, _ = profiles.load_hosted_profiles(plugin, revision.digest, archive=revision)
    assert captured[0].requires_env == ["ORIGINAL"]


@pytest.mark.parametrize("manifests", [(), ("plugin.yaml", "plugin.yml")])
def test_invalid_frozen_manifest_never_borrows_a_later_valid_one(plugin, manifests):
    from hermes_cli import plugin_host_profiles as profiles

    _write(plugin, 1)
    path = plugin / "plugin.yaml"
    original = path.read_bytes()
    path.unlink()
    for name in manifests:
        (plugin / name).write_bytes(original)
    revision = profiles.HostedRevision(plugin)
    (plugin / "plugin.yml").unlink(missing_ok=True)
    path.write_bytes(original)
    assert profiles.loaded_manifest(plugin, None) is not None
    assert profiles.loaded_manifest(plugin, revision.sources) is None


@pytest.mark.parametrize("loaded, install", [(False, "pending"), (False, "committed"), (True, "committed")],
                         ids=["first-load-pending", "first-load-committed", "update-committed"])
def test_an_install_that_moves_while_a_provider_imports_holds_back_the_staged_profile(
        plugin, monkeypatch, loaded, install):
    """What was staged against an install that changed under the scan is dropped, then read again."""
    from providers import get_provider_profile, list_providers, refresh_bound_home

    def offered() -> set[str]:
        return {profile.name for profile in list_providers()}  # unlike a missed lookup, never forces a rescan

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    index = plugin.parent / ".install-metadata.json"
    _write(plugin, 1)
    _receipt(plugin, 1)
    live = get_provider_profile("demo-provider") if loaded else None
    _write(plugin, 2, extra=True)
    flag = plugin.parents[1] / "install-now"
    journal = _journal(plugin)
    moves = (f"Path({str(journal)!r}).write_text('{{}}')" if install == "pending" else
             f"index = Path({str(index)!r})\n"
             "    index.write_text(json.dumps({**json.loads(index.read_text()),\n"
             "                                 'other': {'generation': 1, 'published_digest': '0' * 64}}))")
    with (plugin / "__init__.py").open("a") as stream:
        stream.write(f"import json\nfrom pathlib import Path\nflag = Path({str(flag)!r})\n"
                     f"if flag.exists():\n    flag.unlink()\n    {moves}\n")
    _receipt(plugin, 2)
    flag.touch()
    if loaded:
        refresh_bound_home()
    assert "demo-extra" not in offered()
    assert not flag.exists()  # the import ran, and the install moved under it
    if loaded:
        assert get_provider_profile("demo-provider") is live
    else:
        assert "demo-provider" not in offered()
    journal.unlink(missing_ok=True)
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 0)
    assert "demo-extra" in offered()
    assert get_provider_profile("demo-provider").create_client().version == "v2"


def test_a_release_that_could_not_be_read_is_tried_again_by_the_update_watch(plugin, monkeypatch):
    from providers import get_provider_profile, plugin_load_error, plugin_reload, refresh_published_home

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    _write(plugin, 1)
    _receipt(plugin, 1)
    live = get_provider_profile("demo-provider")
    _write(plugin, 2)
    _receipt(plugin, 2)

    def locked(_path):
        raise PermissionError("locked by another program")

    with monkeypatch.context() as during:
        during.setattr(plugin_reload, "tree_fingerprint", locked)
        refresh_published_home()
    assert get_provider_profile("demo-provider") is live
    assert "PermissionError" in plugin_load_error("demo-provider")
    refresh_published_home()  # the receipt has not moved since the attempt that could not read it
    assert get_provider_profile("demo-provider").create_client().version == "v2"
    assert not plugin_load_error("demo-provider")


def test_a_provider_loaded_during_an_install_is_read_again_once_it_finishes(plugin, monkeypatch):
    """A one-off CLI process has no update watch: its next lookup has to notice."""
    from providers import get_provider_profile

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 0)
    _write(plugin, 1)
    # An update rewrites files inside a plugin, so the directory above it keeps its old timestamp.
    os.utime(plugin.parent, ns=(10**12, 10**12))
    journal = _journal(plugin)
    journal.write_text("{}")
    assert get_provider_profile("demo-provider").create_client().version == "v1"
    _write(plugin, 2)
    journal.unlink()
    assert get_provider_profile("demo-provider").create_client().version == "v2"


def test_the_update_watch_takes_a_new_release_of_a_companion_provider(tmp_path, monkeypatch):
    """A companion package is published under its parent plugin's name, not under its own."""
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from providers import get_provider_profile

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    kit = tmp_path / "plugins" / "kit"
    _reset_providers()
    try:
        _write(kit / "demo-provider", 1)
        (kit / "plugin.yaml").write_text("name: kit\nprovides_model_providers: [demo-provider]\n")
        (kit / "__init__.py").write_text("def register(ctx):\n    pass\n")
        (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [kit]\n")
        _receipt(kit, 1)
        assert get_provider_profile("demo-provider").create_client().version == "v1"
        _write(kit / "demo-provider", 2)
        _receipt(kit, 2)
        _watch_plugin_updates((tmp_path,), False, False)
        assert get_provider_profile("demo-provider").create_client().version == "v2"
    finally:
        _reset_providers()


def test_an_uninstalled_hosted_provider_does_not_come_back_with_a_restarted_host(plugin):
    """Its private copy outlives the uninstall. The running host finishes with it, a new one must not load it."""
    from hermes_cli.plugins import get_plugin_manager
    from providers import get_provider_profile
    from tests.hermes_cli.plugin_host_support import kill_host_and_wait

    (plugin.parents[1]).mkdir(parents=True, exist_ok=True)
    (plugin.parents[1] / "config.yaml").write_text("plugins:\n  isolation: host\n")
    _write(plugin, 1)
    (plugin / "__init__.py").write_text(
        "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
        "class Profile(ProviderProfile):\n"
        "    def build_extra_body(self, **kwargs):\n        return {'served': True}\n"
        "register_provider(Profile(name='demo-provider', base_url='https://demo.example/v1'))\n")
    held = get_provider_profile("demo-provider")
    try:
        assert held.build_extra_body(session_id="s") == {"served": True}
        shutil.rmtree(plugin)
        assert held.build_extra_body(session_id="s") == {"served": True}
        kill_host_and_wait(get_plugin_manager()._running_plugin_host())
        with pytest.raises(FileNotFoundError, match="no longer installed"):
            held.build_extra_body(session_id="s")
    finally:
        if host := get_plugin_manager()._running_plugin_host():
            host.shutdown()


_TWIN = ("from providers import register_provider\nfrom providers.base import ProviderProfile\n"
         "register_provider(ProviderProfile(name={name!r}, base_url='https://demo.invalid/v1'))\n")


def _twins(home: Path) -> tuple[Path, Path]:
    """Two folders that load under one label; only the second publishes ``demo-provider``."""
    first, second = home / "plugins" / "model-providers" / "demo-provider", home / "plugins" / "demo-provider"
    for folder, name in ((first, "demo-other"), (second, "demo-provider")):
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text("name: demo-provider\nkind: model-provider\nversion: 1.0\n", encoding="utf-8")
        (folder / "__init__.py").write_text(_TWIN.format(name=name), encoding="utf-8")
    return first, second


def test_a_folder_whose_rewritten_code_fails_no_longer_answers_for_its_twins_logins(tmp_path, monkeypatch):
    """Same size and times as the code that loaded, so only the failed import tells that the names it had are stale."""
    from providers import refresh_bound_home, user_provider_package

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n  isolation: in_process\n", encoding="utf-8")
    first, second = _twins(tmp_path)
    _reset_providers()
    try:
        refresh_bound_home()
        assert user_provider_package("demo-provider") == second
        init = first / "__init__.py"
        before = init.stat()
        broken = "raise RuntimeError('broken')\n"
        init.write_text(broken + "#" * (before.st_size - len(broken)), encoding="utf-8")
        os.utime(init, ns=(before.st_atime_ns, before.st_mtime_ns))
        refresh_bound_home()
        with pytest.raises(PermissionError, match="is not loaded"):
            user_provider_package("demo-provider")
    finally:
        _reset_providers()


def test_a_folder_with_a_refused_profile_does_not_answer_for_its_twins_logins(tmp_path, monkeypatch):
    """What a hosted folder registered leaves the refused profile out, and that one may use the same name."""
    from providers import refresh_bound_home, user_provider_package

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("plugins:\n  isolation: host\n", encoding="utf-8")
    first, _second = _twins(tmp_path)
    with (first / "__init__.py").open("a", encoding="utf-8") as stream:
        stream.write("class Local(ProviderProfile):\n    def create_client(self, **kwargs):\n        return None\n"
                     "register_provider(Local(name='demo-provider', base_url='acp://demo'))\n")
    _reset_providers()
    try:
        refresh_bound_home()
        with pytest.raises(PermissionError, match="is not loaded"):
            user_provider_package("demo-provider")
    finally:
        _reset_providers()


def test_a_copy_made_while_an_install_finished_is_never_run(plugin, monkeypatch):
    """It can hold files of two releases. Dropping what it registered would be too late for what its code did."""
    from providers import get_provider_profile, plugin_reload, refresh_bound_home

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    runs = plugin.parents[1] / "runs"
    _write(plugin, 1)
    _receipt(plugin, 1)
    live = get_provider_profile("demo-provider")
    _write(plugin, 2)
    (plugin / "__init__.py").write_text(f"open({str(runs)!r}, 'a').write('x')\n" + (plugin / "__init__.py").read_text())
    _receipt(plugin, 2)
    copy = plugin_reload._snapshot

    def copy_during_install(*args):
        made = copy(*args)
        _receipt(plugin, 3)
        return made

    with monkeypatch.context() as during:
        during.setattr(plugin_reload, "_snapshot", copy_during_install)
        refresh_bound_home()
    assert get_provider_profile("demo-provider") is live and not runs.exists()
    refresh_bound_home()
    assert get_provider_profile("demo-provider").create_client().version == "v2" and runs.read_text() == "x"


def test_a_scan_that_meets_a_plugin_while_its_folder_is_swapped_keeps_it_serving(plugin, monkeypatch):
    """An update moves the old folder away before the new one takes its place. That is no removal."""
    import providers

    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    _write(plugin, 1)
    _receipt(plugin, 1)
    live = providers.get_provider_profile("demo-provider")
    journal, away = _journal(plugin), plugin.with_name(".previous-demo")
    listed = providers._user_plugins_dir

    def swap_starts():  # after the scan saw no install, before it lists the folders
        journal.write_text("{}")
        plugin.rename(away)
        return listed()

    with monkeypatch.context() as during:
        during.setattr(providers, "_user_plugins_dir", swap_starts)
        providers.refresh_bound_home()
    assert {profile.name: profile for profile in providers.list_providers()}["demo-provider"] is live
    away.rename(plugin)
    journal.unlink()
    providers.refresh_bound_home()
    assert providers.get_provider_profile("demo-provider").create_client().version == "v1"


def test_a_profile_whose_install_index_cannot_be_read_does_not_stop_the_watch_for_the_others(tmp_path, monkeypatch):
    from gateway.run_profile_reconcile import _watch_plugin_updates
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from providers import get_provider_profile

    homes = (tmp_path / "a", tmp_path / "b")
    monkeypatch.setenv("HERMES_HOME", str(homes[0]))
    monkeypatch.setattr("providers._PLUGIN_DIR_STAMP_TTL_SECONDS", 10**6)
    _reset_providers()

    def served(home: Path) -> str:
        token = set_hermes_home_override(str(home))
        try:
            return get_provider_profile("demo-provider").create_client().version
        finally:
            reset_hermes_home_override(token)

    try:
        for home in homes:
            _write(home / "plugins" / "demo-provider", 1)
            _receipt(home / "plugins" / "demo-provider", 1)
            assert served(home) == "v1"
        index = homes[0] / "plugins" / ".install-metadata.json"
        index.unlink()
        index.mkdir()
        _write(homes[1] / "plugins" / "demo-provider", 2)
        _receipt(homes[1] / "plugins" / "demo-provider", 2)
        _watch_plugin_updates(homes, True, False)
        assert (served(homes[0]), served(homes[1])) == ("v1", "v2")
    finally:
        _reset_providers()


def test_an_update_whose_import_hangs_does_not_block_every_lookup(plugin, monkeypatch):
    """Its code may wait for the network. Lookups give up on it once and keep the version that works."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import providers
    import hermes_cli.auth  # mirrors the profiles after a scan, which looks them up again
    from providers import get_provider_profile, plugin_reload, refresh_published_home

    events = SimpleNamespace(entered=threading.Event(), release=threading.Event())
    monkeypatch.setitem(sys.modules, "provider_test_events", events)
    monkeypatch.setattr(plugin_reload, "_IMPORT_WAIT_SECONDS", 2)
    _write(plugin, 1)
    _receipt(plugin, 1)
    assert get_provider_profile("demo-provider").create_client().version == "v1"
    _write(plugin, 2)
    with (plugin / "__init__.py").open("a") as stream:
        stream.write("from provider_test_events import entered, release\nentered.set()\nrelease.wait(60)\n")
    _receipt(plugin, 2)
    importing = threading.Thread(target=refresh_published_home, daemon=True)
    importing.start()
    assert events.entered.wait(10)
    providers._bound_home_layer()[0].stamp_checked_at = None  # the periodic check is due
    with ThreadPoolExecutor(1) as pool:
        try:
            served = pool.submit(get_provider_profile, "demo-provider").result(20)
            assert served.create_client().version == "v1"
        finally:
            events.release.set()
    importing.join(20)
    assert get_provider_profile("demo-provider").create_client().version == "v2"
