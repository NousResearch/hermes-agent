"""Model packages read host facts and start CLIs with Hermes' scrubbed environment, in both loaders."""

import os
import shutil
from pathlib import Path
from typing import Unpack

import pytest

import hermes_yaml as yaml
import providers
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_FACTS = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()


def refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    return "accepted"


def build(services):
    class Facts(ProviderProfile):
        def build_extra_body(self, owner_only=False, **kwargs):
            if owner_only:
                return {"owner": list(services.owner_setting("isolate"))}
            env = services.process_env(("ANTHROPIC_BASE_URL",))
            assert "PRIVATE_LABEL" not in env
            assert refusal(lambda: services.process_env(("PRIVATE_LABEL",))) != "accepted"
            return {"pid": os.getpid(), "login_dir": str(services.login_dir), "cli": services.cli_prefix,
                    "owner": list(services.owner_setting("isolate")),
                    "env": {name: env.get(name) for name in ("ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "GITHUB_TOKEN")},
                    "undeclared": refusal(lambda: services.process_env(("OPENAI_API_KEY",))),
                    "sealed": refusal(lambda: services.process_env(("GITHUB_TOKEN",)))}
    return Facts(name="facts")


plugin.model_provider(build)
"""

_CLIS = """
from hermes_sdk import Plugin
from hermes_sdk.models import ExternalProcess, ModelProvider


class Client:
    def __init__(self, **options):
        self.env = options["env"]

    def close(self):
        pass


plugin = Plugin()
plugin.provider(ModelProvider("cli", ExternalProcess("sample-cli", client=Client, keep_env=("ANTHROPIC_BASE_URL",))))
plugin.provider(ModelProvider("cli-undeclared", ExternalProcess("sample-cli", client=Client, keep_env=("OPENAI_API_KEY",))))
"""


def _isolate(home: Path, value: bool) -> None:
    path = home / "config.yaml"
    config = yaml.safe_load(path.read_text()) if path.exists() else {}
    config.setdefault("plugins", {})["entries"] = {"sample-facts": {"settings": {"isolate": value}}}
    path.write_text(yaml.safe_dump(config))


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_model_package_reads_owner_facts_and_starts_clis_without_hermes_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"sample-facts": _FACTS, "sample-clis": _CLIS}, isolation=mode)
    for name in ("sample-facts", "sample-clis"):
        (home / "plugins" / name / "plugin.yaml").write_text(
            f"name: {name}\nkind: model-provider\noptional_env: [ANTHROPIC_BASE_URL]\n"
        )
    _isolate(home, True)
    served = home / "profiles" / "work"
    served.mkdir(parents=True)
    _isolate(served, False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://launch.invalid")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-launch")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_launch")
    monkeypatch.setenv("PRIVATE_LABEL", "not for the subprocess")
    own = {"ANTHROPIC_BASE_URL": "https://own.invalid"}
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            facts = providers.get_provider_profile("facts")
            assert facts is not None, providers.plugin_load_errors()
            with bind_state(scope_for_profile(home), secrets=own, terminal=False):
                reply = facts.build_extra_body()
            assert (reply["pid"] != os.getpid()) == (mode == "host")
            assert Path(reply["login_dir"]) == home / "cli-logins" / "sample-facts"
            assert reply["cli"] == "hermes"
            assert reply["owner"] == [True]
            assert reply["env"] == {"ANTHROPIC_BASE_URL": "https://own.invalid", "OPENAI_API_KEY": None, "GITHUB_TOKEN": None}
            assert "declare OPENAI_API_KEY" in reply["undeclared"]
            assert "never passes GITHUB_TOKEN" in reply["sealed"]

            cli = providers.get_provider_profile("cli")
            if mode == "in_process":
                assert cli is not None
                with bind_state(scope_for_profile(home), secrets=own, terminal=False):
                    env = vars(cli.create_client())["env"]
                    assert (env["ANTHROPIC_BASE_URL"], env["HERMES_HOME"]) == ("https://own.invalid", str(home))
                    assert not {"OPENAI_API_KEY", "GITHUB_TOKEN"} & env.keys()
                    undeclared = providers.get_provider_profile("cli-undeclared")
                    assert undeclared is not None
                    with pytest.raises(ValueError, match="declare OPENAI_API_KEY"):
                        undeclared.create_client()
                with bind_state(scope_for_profile(served), secrets={}, terminal=False):
                    other = facts.build_extra_body()
                assert Path(other["login_dir"]) == served / "cli-logins" / "sample-facts"
                assert other["cli"] == "hermes -p work"
                assert other["owner"] == [True]
                assert other["env"]["ANTHROPIC_BASE_URL"] is None
            else:
                assert cli is None

            (home / "active_profile").write_text("work")
            with bind_state(scope_for_profile(home), secrets=own, terminal=False):
                assert facts.build_extra_body()["cli"] == "hermes -p default"

            (home / "config.yaml").write_text("plugins: [unclosed\n")
            with bind_state(scope_for_profile(home), secrets=own, terminal=False):
                with pytest.raises(PermissionError, match="install owner"):
                    facts.build_extra_body(owner_only=True)
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()


_SETTINGS = """
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()


def build(services):
    class Settings(ProviderProfile):
        def build_extra_body(self, key="mode", **kwargs):
            return {"value": services.plugin_setting(key, "unset")}
    try:
        services.plugin_setting("mode")
    except RuntimeError:
        return Settings(name=PROFILE)


plugin.model_provider(build)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_model_package_reads_its_plugins_settings_in_the_serving_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"solo": "PROFILE = 'solo'\n" + _SETTINGS}, isolation=mode)
    served = home / "profiles" / "work"
    (home / "plugins" / "solo" / "plugin.yaml").write_text("name: solo\nkind: model-provider\n")
    kit = home / "plugins" / "kit-folder"
    (kit / "route").mkdir(parents=True)
    (kit / "plugin.yaml").write_text("name: kit\nprovides_model_providers: [route]\n")
    (kit / "__init__.py").write_text("from hermes_sdk import Plugin\nplugin = Plugin()\n")
    (kit / "route" / "plugin.yaml").write_text("name: kit-route\nkind: model-provider\n")
    (kit / "route" / "__init__.py").write_text("PROFILE = 'kit-route'\n" + _SETTINGS)
    shutil.copytree(home / "plugins", served / "plugins")

    def configure(where: Path, value: str) -> None:
        (where / "config.yaml").write_text(
            f"plugins:\n  isolation: {mode}\n  enabled: [solo, kit]\n  entries:\n"
            f"    solo: {{settings: {{mode: {value}, until: 2026-01-02T03:04:05, days: {{1: [2026-01-02]}}, blank: null}}}}\n"
            f"    kit: {{settings: {{mode: kit-{value}}}}}\n    kit-folder/route: {{settings: {{mode: companion}}}}\n")

    configure(home, "launch")
    configure(served, "work")

    def read(where: Path, name: str, key: str) -> object:
        with bind_state(scope_for_profile(where), secrets={}, terminal=False):
            profile = providers.get_provider_profile(name)
            assert profile is not None, providers.plugin_load_errors()
            return profile.build_extra_body(key=key)["value"]

    managers = []
    with isolated_provider_registry():
        try:
            for where in (home, served):
                with bind_state(scope_for_profile(where), secrets={}, terminal=False):
                    managers.append(plugins.get_plugin_manager())
                    managers[-1].discover_and_load(force=True)
            assert [read(where, "solo", "mode") for where in (home, served)] == ["launch", "work"]
            assert [read(where, "kit-route", "mode") for where in (home, served)] == ["kit-launch", "kit-work"]
            assert read(served, "solo", "until") == "2026-01-02T03:04:05"
            assert read(served, "solo", "days") == {"1": ["2026-01-02"]}
            assert read(served, "solo", "days.missing") == "unset"
            assert read(served, "solo", "blank") is None
            with pytest.raises(Exception, match="plugin-relative config key"):
                read(served, "solo", "model.default")
            configure(served, "changed")
            assert read(served, "solo", "mode") == "changed"
        finally:
            for where, manager in zip((home, served), managers):
                with bind_state(scope_for_profile(where), secrets={}, terminal=False):
                    manager.unload()
                    if host := manager._running_plugin_host():
                        host.shutdown()


def test_native_registration_keeps_no_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_sdk.models import ClientOptions, ExternalProcess, ModelProvider, ProcessClient

    def client(**options: Unpack[ClientOptions]) -> ProcessClient:
        raise AssertionError(f"started with {sorted(options.get('env', {}))}")

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://launch.invalid")
    profile = ModelProvider("native", ExternalProcess("sample-cli", client=client, keep_env=("ANTHROPIC_BASE_URL",))).profile()
    with pytest.raises(ValueError, match="Declare ANTHROPIC_BASE_URL"):
        profile.create_client()
