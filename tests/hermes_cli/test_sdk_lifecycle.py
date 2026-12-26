"""A native provider keeps its release until the next successful scan or disable."""

import json
import os
import shutil
from argparse import Namespace
from pathlib import Path

import pytest

import hermes_cli.auth
import hermes_cli.auth_plugin_providers
import providers
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_discovery_rebinds_an_unchanged_package_without_reimporting_it(tmp_path, monkeypatch, mode):
    from tests.hermes_cli.plugin_host_support import _home_with_plugins
    from tools.calls import handle_function_call

    source = """
from hermes_sdk import Plugin
from uuid import uuid4
plugin = Plugin()
identity = uuid4().hex
starts = []
@plugin.setup
def start(ctx): starts.append(ctx.plugin_id)
@plugin.tool
def identify(): return f'one:{identity}:{len(starts)}'
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"counter": source}, isolation=mode)
    manager = plugins.get_plugin_manager()

    def activate():
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        return handle_function_call("identify", {}).split(":")

    try:
        version, identity, starts = activate()
        assert (version, starts) == ("one", "1")
        assert activate() == ["one", identity, "2"]
        entry = home / "plugins" / "counter" / "__init__.py"
        entry.write_text(source.replace("one:", "two:"))
        version, replacement, starts = activate()
        assert (version, starts) == ("two", "1") and replacement != identity
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


_PROFILE = """
import os

class Local(ProviderProfile):
    def build_extra_body(self, **kwargs):
        return dict(window=WINDOW, pid=os.getpid())

profile = Local(name=NAME, aliases=ALIASES, display_name=str(WINDOW))
"""

_NATIVE = (
    "from providers import register_provider\nfrom providers.base import ProviderProfile\n"
    + _PROFILE
    + "register_provider(profile)\n"
)
_SDK = (
    "from hermes_sdk import Plugin\nfrom hermes_sdk.providers import ProviderProfile\n"
    + _PROFILE
    + "plugin = Plugin()\nplugin.provider(profile)\n"
)


@pytest.mark.parametrize("source", [_NATIVE, _SDK], ids=["native", "sdk"])
@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_provider_reload_and_disable(tmp_path, monkeypatch, mode, source):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    plugin = tmp_path / "plugins" / "example"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        "name: example\nkind: model-provider\nversion: 1.0.0\n"
    )
    manager = plugins.get_plugin_manager()
    lookup = providers.get_provider_profile

    def profile(name):
        found = lookup(name)
        assert found is not None, providers.plugin_load_errors()
        return found

    def scan(state="enabled"):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  isolation: {mode}\n  {state}: [example]\n"
        )
        manager.discover_and_load(force=True)

    def publish(window, aliases, name="u4-model", fault=""):
        entry = plugin / "__init__.py"
        entry.write_text(
            f"NAME = {name!r}\nWINDOW = {window}\nALIASES = {aliases!r}\n"
            + source
            + fault
        )
        # Equal-length revisions within one second also collide in timestamp-based bytecode caches.
        stamp = 1_700_000_000_000_000_000 + window * 1_000
        os.utime(entry, ns=(stamp, stamp))
        scan()

    with isolated_provider_registry():
        try:
            publish(8192, ("u4-short", "u4-old"))
            first = profile("u4-old")
            pid = first.build_extra_body()["pid"]
            assert (pid != os.getpid()) == (mode == "host")
            publish(16384, ("u4-short", "u4-v2"))
            second = profile("u4-short")
            assert second is lookup("u4-model") and second.display_name == "16384"
            assert lookup("u4-old") is None and lookup("u4-v2") is second
            assert second.build_extra_body() == {"window": 16384, "pid": pid}
            assert first.build_extra_body() == {"window": 8192, "pid": pid}

            publish(17, ("u4-bad",), fault="raise ValueError('broken release')")
            assert "broken release" in providers.plugin_load_error("example")
            assert lookup("u4-bad") is None
            assert profile("u4-short").build_extra_body() == {
                "window": 16384,
                "pid": pid,
            }
            publish(8192, ("u4-short",))
            assert (
                not providers.plugin_load_error("example") and lookup("u4-v2") is None
            )
            scan("disabled")
            assert lookup("u4-model") is lookup("u4-short") is None
            assert providers.provider_source("u4-short") is None
            assert "u4-model" not in {p.name for p in providers.list_providers()}
            scan()
            assert profile("u4-short").build_extra_body() == {
                "window": 8192,
                "pid": pid,
            }
            publish(4096, (), name="u4-replacement")
            assert lookup("u4-model") is lookup("u4-short") is None
            assert profile("u4-replacement").build_extra_body() == {
                "window": 4096,
                "pid": pid,
            }
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("source", [_NATIVE, _SDK], ids=["native", "sdk"])
@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_companion_provider_follows_its_plugin(tmp_path, monkeypatch, mode, source):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    parent = tmp_path / "plugins" / "router-kit"
    replacement = tmp_path / "plugins" / "model-providers" / "kit-route"
    staged = tmp_path / "staged-replacement"
    for folder, manifest, window, aliases in (
        (parent / "route", "name: kit-route\nkind: model-provider\n", 1, ("kit",)),
        (staged, "name: kit-replacement\nkind: model-provider\n", 2, ()),
    ):
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(manifest)
        (folder / "__init__.py").write_text(
            f"NAME = 'kit-route'\nWINDOW = {window}\nALIASES = {aliases!r}\n" + source
        )
    (parent / "plugin.yaml").write_text(
        "name: router-kit\nversion: 1.0.0\nprovides_model_providers: [route]\n"
    )
    (parent / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    # A settled directory stamp: only the plugin lists can tell the next lookup to rescan.
    settled = 1_700_000_000_000_000_000
    os.utime(tmp_path / "plugins", ns=(settled, settled))
    manager = plugins.get_plugin_manager()
    lookup = providers.get_provider_profile

    def configure(enabled):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  isolation: {mode}\n  enabled: [{enabled}]\n"
        )

    def extracted():
        cache = tmp_path / "cache" / "plugin_host" / "model-providers"
        return sorted(p.name.split("-")[0] for p in cache.glob("*.json"))

    def served(name):
        found = lookup(name)
        assert found is not None, providers.plugin_load_errors()
        return found.build_extra_body()

    with isolated_provider_registry():
        try:
            configure("router-kit")
            manager.discover_and_load(force=True)
            held = lookup("kit")
            assert held is not None and held is lookup("kit-route")
            pid = held.build_extra_body()["pid"]
            assert (pid != os.getpid()) == (mode == "host")
            assert extracted() == (["route"] if mode == "host" else [])

            configure("")
            assert lookup("kit-route") is None
            assert lookup("kit-route") is None
            resolve = providers.bound_profile_resolver()
            assert resolve("kit") == resolve("kit-route") == (None, None)
            assert "kit-route" not in {p.name for p in providers.list_providers()}
            assert extracted() == []

            configure("router-kit")  # no reload: the lookup's miss rechecks the plugin lists
            assert served("kit-route") == {"window": 1, "pid": pid}
            assert extracted() == (["route"] if mode == "host" else [])

            moved = tmp_path / "retired"
            parent.rename(moved)
            providers.refresh_bound_home()
            assert lookup("kit-route") is None and extracted() == []
            moved.rename(parent)
            providers.refresh_bound_home()
            assert served("kit") == {"window": 1, "pid": pid}

            replacement.parent.mkdir()
            staged.rename(replacement)
            manager.discover_and_load(force=True)
            assert lookup("kit") is None
            shutil.rmtree(parent)
            manager.discover_and_load(force=True)
            assert served("kit-route") == {"window": 2, "pid": pid}
            assert held.build_extra_body() == {"window": 1, "pid": pid}
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_companion_restores_shadowed_profile(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    for name in ("alpha", "zulu"):
        parent = tmp_path / "plugins" / name
        route = parent / "route"
        route.mkdir(parents=True)
        (parent / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\nprovides_model_providers: [route]\n")
        (parent / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
        (route / "plugin.yaml").write_text("name: shared-kit\nkind: model-provider\n")
        (route / "__init__.py").write_text(f"NAME='shared-kit'\nWINDOW='{name}'\nALIASES=('{name}',)\n" + _SDK)
    lookup = providers.get_provider_profile
    with isolated_provider_registry():
        for enabled, winner, gone in [("alpha", "alpha", "zulu"), ("alpha, zulu", "zulu", "alpha"),
                                      ("alpha", "alpha", "zulu")]:
            (tmp_path / "config.yaml").write_text(f"plugins:\n  isolation: {mode}\n  enabled: [{enabled}]\n")
            providers.refresh_bound_home()
            current = lookup("shared-kit")
            assert current is not None and current.display_name == winner
            assert lookup(winner) is current and lookup(gone) is None


_OWNED = """
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()

def build(services):
    class Owned(ProviderProfile):
        def build_extra_body(self, **context):
            services.data_dir.mkdir(parents=True, exist_ok=True)
            with (services.data_dir / "writers").open("a") as log:
                log.write(self.name + " ")
            return {"data": str(services.data_dir), "login": str(services.login_dir),
                    "endpoint": list(services.owner_setting("endpoint")),
                    "writers": (services.data_dir / "writers").read_text().split()}
    return Owned(name=PROFILE)

plugin.model_provider(build)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_companion_storage_belongs_to_its_plugin(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    standalone = ("other", "route", "my-prov")
    companions = {"pkg-a/route": "other", "pkg-b/route": "route", "pkg-c/route": "route"}
    for parent in ("pkg-a", "pkg-b", "pkg-c"):
        folder = tmp_path / "plugins" / parent
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(f"name: {parent}\nversion: 1.0.0\nprovides_model_providers: [route]\n")
        (folder / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    for path, name in (companions | {name: name for name in standalone}).items():
        folder = tmp_path / "plugins" / path
        folder.mkdir()
        (folder / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n")
        (folder / "__init__.py").write_text(f"PROFILE = 'p-{path.replace('/', '-')}'\n" + _OWNED)
    # pkg-c/route has no settings of its own, so it must read none.
    entries = {key: {"settings": {"endpoint": key}} for key in (*standalone, "pkg-a/route", "pkg-b/route")}
    (tmp_path / "config.yaml").write_text(json.dumps({"plugins": {
        "isolation": mode, "enabled": ["pkg-a", "pkg-b", "pkg-c", *standalone], "entries": entries}}))
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)

            def owned(path):
                name = f"p-{path.replace('/', '-')}"
                profile = providers.get_provider_profile(name)
                assert profile is not None, providers.plugin_load_errors()
                facts = profile.build_extra_body()
                assert facts["writers"] == [name]  # nobody else wrote to this directory
                return facts

            for name in standalone:
                facts = owned(name)
                assert facts["data"] == str(tmp_path / "plugin-data" / name)
                assert facts["login"] == str(tmp_path / "cli-logins" / name)
                assert facts["endpoint"] == [name]
            scoped = {path: owned(path) for path in companions}
            assert [facts["endpoint"] for facts in scoped.values()] == [["pkg-a/route"], ["pkg-b/route"], []]
            logins = {Path(facts["login"]) for facts in scoped.values()}
            assert len(logins) == 3 and {path.parent for path in logins} == {tmp_path / "cli-logins"}
            assert not {path.name for path in logins} & set(standalone)
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def _install_owned(tmp_path, monkeypatch, packages):
    """Hosted model packages, path under ``plugins`` -> manifest name. Each one's settings hold its own key."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    companions: dict[str, list[str]] = {}
    for path, name in packages.items():
        folder = tmp_path / "plugins" / path
        folder.mkdir(parents=True)
        (folder / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n")
        (folder / "__init__.py").write_text(f"PROFILE = 'p-{folder.name}'\n" + _OWNED)
        if "/" in path:
            companions.setdefault(path.split("/")[0], []).append(folder.name)
    for parent, names in companions.items():
        folder = tmp_path / "plugins" / parent
        (folder / "plugin.yaml").write_text(
            f"name: {parent}\nversion: 1.0.0\nprovides_model_providers: {json.dumps(names)}\n")
        (folder / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    keys = {path if "/" in path else name for path, name in packages.items()} | set(packages.values())
    (tmp_path / "config.yaml").write_text(json.dumps({"plugins": {
        "isolation": "host", "enabled": sorted(companions.keys() | set(packages.values())),
        "entries": {key: {"settings": {"endpoint": key}} for key in keys}}}))


def _identity(profile):
    facts = profile.build_extra_body()
    return facts["data"], facts["login"], facts["endpoint"]


def _scoped(tmp_path, key):
    from hermes_cli.plugins_state import _plugin_data_namespace

    folder = _plugin_data_namespace(key, "")
    return str(tmp_path / "plugin-data" / folder), str(tmp_path / "cli-logins" / folder), [key]


def _drop_companions(parent):
    (parent / "plugin.yaml").write_text(f"name: {parent.name}\nversion: 1.0.0\n")


@pytest.mark.parametrize("called_before", [True, False], ids=["called", "first-call"])
@pytest.mark.parametrize("change", [
    _drop_companions,
    lambda parent: (parent / "beta" / "__init__.py").unlink(),
    lambda parent: (parent / "plugin.yaml").write_text("name: [unclosed\n"),
], ids=["declaration-dropped", "sibling-broken", "parent-unparsable"])
def test_held_hosted_companion_keeps_its_identity(tmp_path, monkeypatch, change, called_before):
    _install_owned(tmp_path, monkeypatch, {"pkg-a/alpha": "other", "pkg-a/beta": "beta"})
    expected = _scoped(tmp_path, "pkg-a/alpha")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            held = providers.get_provider_profile("p-alpha")
            assert held is not None, providers.plugin_load_errors()
            if called_before:
                assert _identity(held) == expected
            change(tmp_path / "plugins" / "pkg-a")
            assert _identity(held) == expected
            manager.discover_and_load(force=True)
            assert providers.get_provider_profile("p-alpha") is None
            assert _identity(held) == expected
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_reloaded_hosted_provider_resolves_its_own_manifest(tmp_path, monkeypatch):
    _install_owned(tmp_path, monkeypatch, {"solo": "other"})
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            held = providers.get_provider_profile("p-solo")
            assert held is not None, providers.plugin_load_errors()
            assert _identity(held) == _scoped(tmp_path, "other")
            (tmp_path / "plugins" / "solo" / "plugin.yaml").write_text("name: renamed\nkind: model-provider\n")
            assert _identity(held) == _scoped(tmp_path, "other")
            config = json.loads((tmp_path / "config.yaml").read_text())
            config["plugins"]["entries"]["renamed"] = {"settings": {"endpoint": "renamed"}}
            config["plugins"]["enabled"].append("renamed")
            (tmp_path / "config.yaml").write_text(json.dumps(config))
            manager.discover_and_load(force=True)
            fresh = providers.get_provider_profile("p-solo")
            assert fresh is not None and fresh is not held, providers.plugin_load_errors()
            assert _identity(fresh) == _scoped(tmp_path, "renamed")
            assert _identity(held) == _scoped(tmp_path, "other")
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_hosted_companion_is_identified_before_its_code_is_read(tmp_path, monkeypatch):
    """The parent plugin can change while the extraction child runs; ACP environment and calls stay scoped."""
    from hermes_cli import plugin_host_profiles

    _install_owned(tmp_path, monkeypatch, {"pkg-a/route": "other"})
    with (tmp_path / "plugins" / "pkg-a" / "route" / "__init__.py").open("a") as source:
        source.write("from hermes_sdk.models import AcpOptions, ExternalProcess, ModelProvider\n"
                     "plugin.provider(ModelProvider('p-acp', ExternalProcess('sample-cli', acp=AcpOptions())))\n")
    extract = plugin_host_profiles._cached_extraction

    def changed_meanwhile(*args):
        payload = extract(*args)
        _drop_companions(tmp_path / "plugins" / "pkg-a")
        return payload

    monkeypatch.setattr(plugin_host_profiles, "_cached_extraction", changed_meanwhile)
    # The next periodic check rescans and rightly drops the provider its parent no longer ships. It is timed from
    # before the scan, so a slow extraction would make it due at the lookup: hold it off, only this load matters.
    monkeypatch.setattr(providers, "_PLUGIN_DIR_STAMP_TTL_SECONDS", float("inf"))
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            providers.refresh_bound_home()
            held, acp = (providers.get_provider_profile(name) for name in ("p-route", "p-acp"))
            assert held is not None and acp is not None, providers.plugin_load_errors()
            with pytest.raises(ValueError, match="^pkg-a/route: declare ROUTE_LABEL"):
                acp._acp_env(("ROUTE_LABEL",))
            assert _identity(held) == _scoped(tmp_path, "pkg-a/route")
        finally:
            _forget_mirror("p-acp")
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("path, name, hashed", [
    ("pkg-a/route", "pkg-a/route", True), ("pkg-a/route", "other", True), ("solo", "vendor/solo", True),
    ("solo", "other", False), ("solo", "My-Prov", False),
])
def test_login_folder_never_nests(tmp_path, monkeypatch, path, name, hashed):
    from hermes_cli.plugin_sdk.model_host import ProfileModelHost, model_manifest

    _install_owned(tmp_path, monkeypatch, {path: name})
    login = ProfileModelHost(model_manifest(tmp_path / "plugins" / path)).login_dir()
    expected = Path(_scoped(tmp_path, path if "/" in path else name)[1]) if hashed else tmp_path / "cli-logins" / name
    assert login == expected and login.parent == tmp_path / "cli-logins"


_CLI_MODEL = """
import os
from hermes_sdk import Plugin
from hermes_sdk.models import ExternalProcess, ModelProvider

plugin = Plugin()

def build(services):
    def handle(action, args):
        services.data_dir.mkdir(parents=True, exist_ok=True)
        (services.data_dir / "auth").write_text(f"{action} {os.getpid()}")
        return True

    return ModelProvider(
        "sdk-cli", ExternalProcess("fixture-cli", args=("--stdio",), auth_handler=handle),
        aliases=("sdk-cli-short",), models=("fixture-1",),
    )

plugin.model_provider(build)
"""

_POOLED_MODEL = """
import os
from hermes_sdk import Plugin
from hermes_sdk.models import ExternalProcess, ModelProvider

plugin = Plugin()

class Client:
    chat = None

    def __init__(self, **options):
        self.options = options
        self.pid = os.getpid()

    def close(self):
        pass

def build(services):
    def handle(action, args):
        provider.logins().add(args.token, label=args.label, kind="token")
        return True

    provider = ModelProvider("sdk-pool", ExternalProcess(
        "fixture-cli", login_args=("login",), login_dir_env_var="FIXTURE_CONFIG",
        auth_handler=handle, client=Client,
    ))
    return provider

plugin.model_provider(build)
"""


def _model_package(tmp_path, monkeypatch, mode, source):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", empty)
    package = tmp_path / "plugins" / "cli-model"
    package.mkdir(parents=True)
    (package / "plugin.yaml").write_text("name: cli-model\nkind: model-provider\n")
    (package / "__init__.py").write_text(source)
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  isolation: {mode}\n  enabled: [cli-model]\n"
    )


def _forget_mirror(name):
    hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None)
    hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name)


def test_hosted_provider_with_a_yaml_date_name_answers_calls(tmp_path, monkeypatch):
    """YAML reads an unquoted ``name: 2026-01-01`` as a date, which the call to the host cannot carry as is."""
    native = _NATIVE.replace("dict(window=WINDOW, pid=os.getpid())", "42")
    _model_package(tmp_path, monkeypatch, "host", "NAME, ALIASES, WINDOW = 'p-dated', (), 1\n" + native)
    (tmp_path / "plugins" / "cli-model" / "plugin.yaml").write_text("name: 2026-01-01\nkind: model-provider\n")
    with isolated_provider_registry():
        try:
            providers.refresh_bound_home()
            held = providers.get_provider_profile("p-dated")
            assert held is not None, providers.plugin_load_errors()
            assert held.build_extra_body() == 42
        finally:
            if host := plugins.get_plugin_manager()._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_sdk_external_process_is_captured_where_the_package_runs(tmp_path, monkeypatch, mode):
    from agent.acp_client import ACPClient
    from hermes_cli.auth_plugin_providers import dispatch_plugin_auth, pool_is_per_profile

    _model_package(tmp_path, monkeypatch, mode, _CLI_MODEL)
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("sdk-cli-short")
            assert profile is not None, providers.plugin_load_errors()
            assert profile is providers.get_provider_profile("sdk-cli")
            assert (profile.auth_type, profile.process_command) == ("external_process", "fixture-cli")
            assert tuple(profile.process_args) == ("--stdio",)
            assert tuple(profile.fallback_models) == ("fixture-1",)
            assert pool_is_per_profile("sdk-cli")
            assert dispatch_plugin_auth("status", Namespace(), "sdk-cli") is True
            action, pid = (tmp_path / "plugin-data" / "cli-model" / "auth").read_text().split()
            assert action == "status" and (int(pid) != os.getpid()) == (mode == "host")
            client = profile.create_client()
            assert isinstance(client, ACPClient)
            client.close()
        finally:
            _forget_mirror("sdk-cli")
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_sdk_pooled_logins_run_only_in_process(tmp_path, monkeypatch, mode):
    from hermes_sdk.models import ExternalLogins

    _model_package(tmp_path, monkeypatch, mode, _POOLED_MODEL)
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            profile = providers.get_provider_profile("sdk-pool")
            if mode == "host":
                assert profile is None
                error = providers.plugin_load_error("cli-model")
                assert "overrides create_client()" in error and "plugins.isolation: in_process" in error
                return
            assert profile is not None, providers.plugin_load_errors()
            from hermes_cli.auth_plugin_providers import dispatch_plugin_auth

            assert dispatch_plugin_auth("add", Namespace(token="tok-work", label="work"), "sdk-pool")
            assert [(x.label, x.state) for x in ExternalLogins("sdk-pool").logins()] == [("work", "active")]
            client = profile.create_client(api_key="tok-work")
            assert client is not None and (client.options["api_key"], client.pid) == ("tok-work", os.getpid())
        finally:
            _forget_mirror("sdk-pool")
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
