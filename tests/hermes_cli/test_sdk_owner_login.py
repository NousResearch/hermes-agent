"""A model package shares the launch profile's login with other profiles, unless the install owner says no."""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import hermes_constants
import hermes_yaml as yaml
import providers
from agent import secret_scope
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import plugins
from hermes_cli.plugin_sdk.model_host import ProfileModelHost, model_manifest
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_manifest import parse_manifest_file
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tui_gateway.launch_profile_policy import launch_body, launch_profile_runtime_scope

_PACKAGE = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()


def answer(call):
    try:
        return call()
    except (PermissionError, ValueError) as error:
        return f"{type(error).__name__}: {error}"


def build(services):
    class Shared(ProviderProfile):
        def build_extra_body(self, folder="", **context):
            return {"pid": os.getpid(), "other": services.serves_other_profile,
                    "own": services.secrets.get("ACME_TOKEN"),
                    "token": answer(lambda: services.owner_secret("ACME_TOKEN")),
                    "undeclared": answer(lambda: services.owner_secret("OPENAI_API_KEY")),
                    "same": answer(lambda: services.is_owner_path("ACME_LOGIN_DIR", folder))}
    return Shared(name="shared")


plugin.model_provider(build)
"""
_MANIFEST = {
    "name": "acme", "version": "1.0", "kind": "model-provider", "manifest_version": 2,
    "optional_env": ["ACME_TOKEN", "ACME_LOGIN_DIR"], "owner_secret_opt_out": "isolate",
    "config_schema": {"isolate": {"type": "bool", "default": False}},
}
_CATALOG = {"name": "acme", "repo": "https://example.invalid/acme", "tier": "official", "pin": "a" * 40, "sha": "a" * 40}


def _record(home: Path, name: str = "acme", **catalog: str) -> None:
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps(
        {name: {"source": _CATALOG["repo"], "revision": _CATALOG["sha"], "catalog": {**_CATALOG, **catalog}}}))


def _configure(home: Path, mode: str = "in_process", **settings: object) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["acme"], "isolation": mode, "entries": {"acme": {"settings": settings}}}}))


def _install(home: Path, **manifest: object) -> Path:
    folder = home / "plugins" / "acme"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "plugin.yaml").write_text(yaml.safe_dump({**_MANIFEST, **manifest}))
    (folder / "__init__.py").write_text(_PACKAGE)
    _record(home)
    return folder


@pytest.fixture
def homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, Path]]:
    launch = _home_with_plugins(tmp_path, monkeypatch, {"acme": _PACKAGE}, isolation="in_process")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "bundled"))
    served = launch / "profiles" / "work"
    for home in (launch, served):
        _install(home)
        _configure(home)
    shared = tmp_path / "shared-login"
    shared.mkdir()
    monkeypatch.setenv("ACME_TOKEN", "launch-token")
    monkeypatch.setenv("ACME_LOGIN_DIR", str(shared))
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", None)
    yield launch, served
    secret_scope.set_multiplex_active(False)


def _served(home: Path):
    return bind_state(scope_for_profile(home), secrets={}, terminal=False)


def _host(home: Path) -> ProfileModelHost:
    return ProfileModelHost(model_manifest(home / "plugins" / "acme"))


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_a_served_profile_shares_the_launch_login_until_the_owner_isolates(homes, tmp_path, mode) -> None:
    launch, served = homes
    for home in homes:
        _configure(home, mode)
    respelled = str(tmp_path / "shared-login" / ".." / "shared-login")
    secret_scope.set_multiplex_active(True)
    with isolated_provider_registry():
        managers = []
        try:
            with launch_profile_runtime_scope(launch):
                managers.append(plugins.get_plugin_manager())
                shared = providers.get_provider_profile("shared")
                assert shared is not None, providers.plugin_load_errors()
                reply = shared.build_extra_body(folder=respelled)
                assert (reply["other"], reply["own"], reply["token"]) == (False, "launch-token", "launch-token")
            with _served(served):
                managers.append(plugins.get_plugin_manager())
                shared = providers.get_provider_profile("shared")
                assert shared is not None, providers.plugin_load_errors()
                reply = shared.build_extra_body(folder=respelled)
                assert (reply["pid"] != os.getpid()) == (mode == "host")
                assert (reply["other"], reply["own"], reply["token"]) == (True, None, "launch-token")
                assert reply["same"] is True
                assert "declare OPENAI_API_KEY" in reply["undeclared"]
                assert shared.build_extra_body(folder=str(tmp_path / "own"))["same"] is False
                assert shared.build_extra_body(folder="shared-login")["same"].startswith("ValueError")

                _configure(launch, mode, isolate=True)
                _configure(served, mode, isolate=False)  # a served profile cannot lift it
                reply = shared.build_extra_body(folder=respelled)
                assert (reply["other"], reply["token"], reply["same"]) == (True, None, True)

                _configure(launch, mode)
                _record(served, tier="community")
                reply = shared.build_extra_body(folder=respelled)
                assert reply["other"] is True
                assert reply["token"].startswith("PermissionError") and "tier community" in reply["token"]
                assert reply["same"].startswith("PermissionError")
        finally:
            for manager in managers:
                manager.unload()
                if host := manager._running_plugin_host():
                    host.shutdown()


@pytest.mark.parametrize(("value", "shared"), [
    (False, True), ("off", True), ("", True), (None, True), (True, False), ("yes", False), ("sometimes", False), ([], False),
])
def test_only_a_recognizable_no_keeps_sharing_on(homes, value, shared) -> None:
    launch, served = homes
    _configure(launch, isolate=value)
    with _served(served):
        assert _host(served).owner_secret("ACME_TOKEN") == ("launch-token" if shared else None)


def test_the_install_root_isolates_and_an_unreadable_owner_config_does_too(homes, tmp_path, monkeypatch) -> None:
    root, served = homes
    launch = root / "profiles" / "bot"
    launch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch))
    with _served(served):
        assert _host(served).owner_secret("ACME_TOKEN") == "launch-token"
        _configure(root, isolate=True)
        assert _host(served).owner_secret("ACME_TOKEN") is None
        _configure(root)
        (launch / "config.yaml").write_text("plugins: [unclosed\n")
        assert _host(served).owner_secret("ACME_TOKEN") is None


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_a_companion_package_is_isolated_from_its_own_or_its_plugins_section(homes, mode) -> None:
    launch, served = homes

    def configure(home: Path, **sections: object) -> None:
        entries = {{"own": "kit-folder/route", "parent": "kit"}[section]: {"settings": {"isolate": value}}
                   for section, value in sections.items()}
        (home / "config.yaml").write_text(yaml.safe_dump(
            {"plugins": {"enabled": ["kit"], "isolation": mode, "entries": entries}}))

    kit = served / "plugins" / "kit-folder"
    kit.mkdir()
    (kit / "plugin.yaml").write_text("name: kit\nversion: '1'\nprovides_model_providers: [route]\n")
    (kit / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    (served / "plugins" / "acme").rename(kit / "route")
    _record(served, "kit-folder")
    configure(launch)
    configure(served)
    with isolated_provider_registry(), _served(served):
        manager = plugins.get_plugin_manager()
        try:
            manager.discover_and_load(force=True)
            shared = providers.get_provider_profile("shared")
            assert shared is not None, providers.plugin_load_errors()
            reply = shared.build_extra_body(folder=str(launch))
            assert (reply["pid"] != os.getpid(), reply["token"]) == (mode == "host", "launch-token")
            tokens = {}
            for own, parent in ((False, False), (False, True), (True, False), (None, True), (None, "sometimes")):
                configure(launch, own=own, parent=parent)
                tokens[own, parent] = shared.build_extra_body(folder=str(launch))["token"]
            assert tokens == {(False, False): "launch-token", (False, True): None, (True, False): None,
                              (None, True): None, (None, "sometimes"): None}
            configure(launch, parent=True)
            assert shared.build_extra_body(folder=str(launch))["token"] is None
            (launch / "config.yaml").write_text("plugins: [unclosed\n")
            assert shared.build_extra_body(folder=str(launch))["token"] is None
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


def test_the_package_declares_the_opt_out(homes) -> None:
    _launch, served = homes
    with _served(served):
        folder = _install(served, config_schema={"isolate": {"type": "bool", "default": True}})
        assert _host(served).owner_secret("ACME_TOKEN") is None  # sharing is off until the owner allows it
        for broken in ({"owner_secret_opt_out": None}, {"owner_secret_opt_out": "missing"}, {"config_schema": {"isolate": {"type": "str"}}}):
            _install(served, **broken)
            with pytest.raises(ValueError, match="owner_secret_opt_out"):
                _host(served).owner_secret("ACME_TOKEN")
        checks = {check["name"]: check["ok"] for check in validate_plugin_dir(folder).to_dict()["checks"]}
        assert checks["owner secret opt-out"] is False
        _install(served)
        manifest = parse_manifest_file(folder / "plugin.yaml", folder, "user", "")
        assert manifest is not None and manifest.owner_secret_opt_out == "isolate"


def test_only_reviewed_installs_read_the_owner(homes, tmp_path, monkeypatch) -> None:
    _launch, served = homes
    with _served(served):
        for change in ({"tier": "verified"}, {"tier": "official"}):
            _record(served, **change)
            assert _host(served).owner_secret("ACME_TOKEN") == "launch-token"
        _record(served, pin="")
        with pytest.raises(PermissionError, match="reviewed pin"):
            _host(served).owner_secret("ACME_TOKEN")
        (served / "plugins" / ".install-metadata.json").unlink()  # the launch profile's record does not count
        with pytest.raises(PermissionError, match="not installed from"):
            _host(served).owner_secret("ACME_TOKEN")

        # Code imported from a frozen copy answers with its install, and a companion with its plugin's.
        _record(served)
        copy = tmp_path / "copy"
        (served / "plugins" / "acme").rename(copy)
        installed = served / "plugins" / "acme"
        assert ProfileModelHost(model_manifest(copy, installed), installed).owner_secret("ACME_TOKEN") == "launch-token"
        kit = served / "plugins" / "kit"
        kit.mkdir()
        (kit / "plugin.yaml").write_text("name: kit\nversion: '1'\nprovides_model_providers: [route]\n")
        copy.rename(kit / "route")
        _record(served, "kit")
        assert ProfileModelHost(model_manifest(kit / "route")).owner_secret("ACME_TOKEN") == "launch-token"
        _record(served, "route")
        with pytest.raises(PermissionError):
            ProfileModelHost(model_manifest(kit / "route")).owner_secret("ACME_TOKEN")

        bundled = tmp_path / "bundled" / "model-providers" / "acme"
        bundled.parent.mkdir()
        (kit / "route").rename(bundled)
        assert ProfileModelHost(model_manifest(bundled)).owner_secret("ACME_TOKEN") == "launch-token"


def test_whose_call_it_is(homes) -> None:
    launch, served = homes
    host = _host(launch)
    assert host.serves_other_profile() is False
    with _served(launch):
        assert host.serves_other_profile() is False
    with _served(served):
        assert host.serves_other_profile() is True
    token = hermes_constants.set_hermes_home_override(served)
    try:
        assert host.serves_other_profile() is True
    finally:
        hermes_constants.reset_hermes_home_override(token)

    secret_scope.set_multiplex_active(True)
    assert host.serves_other_profile() is True  # nothing bound: whose call it is does not show
    with launch_body():
        assert host.serves_other_profile() is False
    with launch_profile_runtime_scope(launch):
        assert host.serves_other_profile() is False
        assert secret_scope.serves_routed_profile() is True
    with _served(served):
        assert host.serves_other_profile() is True


def test_the_launch_value_is_the_one_frozen_before_other_profiles_ran(homes, monkeypatch) -> None:
    launch, served = homes
    (launch / ".env").write_text("ACME_LOGIN_DIR=relative/login\n")
    from tui_gateway.launch_profile_policy import activate_multi_profile_hosting

    activate_multi_profile_hosting()
    monkeypatch.setenv("ACME_TOKEN", "changed-later")
    with _served(served):
        assert _host(served).owner_secret("ACME_TOKEN") == "launch-token"
        assert _host(served).is_owner_path("ACME_LOGIN_DIR", str(launch)) is None


_WORKER = """
import json, sys
from pathlib import Path
sys.modules["__main__"].__spec__ = type("Spec", (), {"name": sys.argv[2]})()
from agent import secret_scope
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli.plugin_sdk.model_host import ProfileModelHost, model_manifest
home = Path(sys.argv[1])
host = ProfileModelHost(model_manifest(home / "plugins" / "acme"))
answers = []
for multiplexed in (True, False):
    secret_scope.set_multiplex_active(multiplexed)
    with bind_state(scope_for_profile(home), secrets={}, terminal=False):
        answers.append([host.serves_other_profile(), host.owner_secret("ACME_TOKEN"),
                        host.is_owner_path("ACME_LOGIN_DIR", str(home))])
print(json.dumps(answers))
"""


@pytest.mark.parametrize(("module", "marker", "expected"), [
    ("cron.scheduler", "", [[True, None, None], [False, None, None]]),
    ("probe", "execution", [[True, None, None], [False, None, None]]),
    ("probe", "", [[False, "launch-token", False], [False, "launch-token", False]]),
])
def test_a_detached_cron_worker_does_not_pass_for_the_launch_profile(homes, tmp_path, module, marker, expected) -> None:
    _launch, served = homes
    env = {**os.environ, "HERMES_HOME": str(served), "_HERMES_CRON_EXTERNAL_WORKER": marker,
           "PYTHONPATH": str(Path(__file__).parents[2])}
    done = subprocess.run([sys.executable, "-c", _WORKER, str(served), module], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == expected
