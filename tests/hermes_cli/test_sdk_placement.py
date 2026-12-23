"""A placement plugin written only against `hermes_sdk`: its provider, worker endpoint and forwarded secrets."""

import json
import logging
import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent import placement_provider, placement_registry
from agent.delegation_context import delegated_child_context
from agent.redact_vault_values import clear_vault_redaction_values
from agent.secret_scope import set_multiplex_active
from hermes_cli import plugin_worker_ws, plugins
from hermes_cli.plugin_isolation_audit import audit_plugin_dir
from hermes_cli.plugin_sdk.admission import sdk_issues
from hermes_cli.plugins_cmd import plugins_command
from hermes_cli.plugins_manifest import PluginManifest
from hermes_constants import hermes_home_key
from hermes_sdk import Plugin, platform, providers
from hermes_sdk.testing import FakeServices, FakeSession, TestHost
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call

PROTOCOL = "hermes-worker.fleet.v1"

_PROVIDER = """
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.platform import WorkerPrincipal, WorkerUpgrade
from hermes_sdk.providers import PlacementError, PlacementHandle, PlacementPlan, PlacementProvider

plugin = Plugin()


class Fleet(PlacementProvider):
    name = "Fleet"

    def __init__(self, services):
        self.services = services

    def plan_task(self, task, config):
        policy = self.services.policy
        return PlacementPlan(reason=f"{policy.session_surface()}:{policy.in_delegated_child()}")

    def acquire(self, plan, child_task_id, session_id):
        raise PlacementError("no worker")


plugin.provider(Fleet)
"""

_FLEET = _PROVIDER + """

def authorize(services, upgrade: WorkerUpgrade):
    if upgrade.headers.get("x-fleet") != services.settings.get("token", "letmein"):
        return None
    return WorkerPrincipal(device_id="w1", plugin_id="fleet")


@plugin.worker_ws("hermes-worker.fleet.v1", authorize=authorize, auth_header="X-Fleet")
async def serve(services, ws, principal: WorkerPrincipal):
    ws.append((services.policy.version(), principal.device_id))
"""

_FACTS = """
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()

@plugin.tool
def sdk_facts(ctx: ToolCall, value: str):
    services = ctx.services
    services.redaction.register_value(value)
    refused = {}
    for call in (services.placement_secrets.names, lambda: services.placement_secrets.get("NPM_TOKEN")):
        try:
            call()
        except Exception as exc:
            refused[len(refused)] = type(exc).__name__
    return {"text": services.redaction.redact_registered(f"<{value}>"), "refused": list(refused.values()),
            "surface": services.policy.session_surface(), "child": services.policy.in_delegated_child()}
"""


@pytest.fixture(autouse=True)
def _clean():
    clear_vault_redaction_values()
    yield
    clear_vault_redaction_values()


def _load(home: Path):
    manager = plugins.PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    manager.discover_and_load(force=True)
    return manager


def _upgrade(token: str) -> platform.WorkerUpgrade:
    return platform.WorkerUpgrade(PROTOCOL, "/api/ws", {"x-fleet": token}, {}, None, "")


def test_exports_are_the_host_types() -> None:
    for name in ("PlacementError", "PlacementHandle", "PlacementPlan", "PlacementProvider", "list_sanitized_ssh_machines"):
        assert name in providers.__all__ and getattr(providers, name) is getattr(placement_provider, name)
    for name in ("WorkerPrincipal", "WorkerUpgrade"):
        assert name in platform.__all__ and getattr(platform, name) is getattr(plugin_worker_ws, name)


@pytest.mark.asyncio
async def test_provider_and_endpoint_follow_the_activation(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"fleet": _FLEET}, isolation="in_process")
    manager = _load(home)
    try:
        assert not manager.failed_loads()
        provider = placement_registry.get_active_provider()
        assert isinstance(provider, placement_provider.PlacementProvider)
        assert provider.plan_task({}, {}).reason == ":False"
        with delegated_child_context("child"):
            assert provider.plan_task({}, {}).reason == ":True"

        entry = manager._worker_ws_handlers[PROTOCOL]
        assert entry.auth_header == "x-fleet"
        assert await plugin_worker_ws.invoke_worker_authorize(entry, _upgrade("wrong")) is None
        principal = await plugin_worker_ws.invoke_worker_authorize(entry, _upgrade("letmein"))
        assert principal is not None and principal.device_id == "w1"
        seen: list = []
        await entry.handler(seen, principal)
        assert seen == [(provider.services.policy.version(), "w1")]
    finally:
        manager.unload()
    assert placement_registry.get_active_provider() is None
    assert not manager._worker_ws_handlers
    with pytest.raises(RuntimeError):
        provider.services.placement_secrets.names()


def test_another_profile_loads_the_plugin_without_the_endpoint(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"fleet": _FLEET}, isolation="in_process")
    monkeypatch.setattr(plugins, "get_process_hermes_home", lambda: tmp_path / "launch")
    manager = _load(home)
    try:
        assert not manager.failed_loads()
        assert not manager._worker_ws_handlers
        assert placement_registry.get_active_provider() is not None
    finally:
        manager.unload()


@pytest.mark.parametrize("body", [_PROVIDER, _FLEET], ids=["provider", "endpoint-first"])
def test_plugin_host_refuses_placement(tmp_path, monkeypatch, body) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"fleet": body}, isolation="host")
    manager = _load(home)
    try:
        assert "fleet" in str(manager.failed_loads())
        assert not manager._worker_ws_handlers
        assert placement_registry.get_active_provider() is None
    finally:
        manager.unload()


def test_isolation_audit_reports_sdk_placement_as_in_process(tmp_path, monkeypatch) -> None:
    aliased = _PROVIDER.replace("PlacementPlan, PlacementProvider", "PlacementPlan, PlacementProvider as Base")
    endpoint = 'from hermes_sdk import Plugin\nplugin = Plugin()\n\n\n@plugin.worker_ws("p.v1", authorize=print)\n' \
        "async def serve(services, ws, principal): ...\n"
    bodies = {"provider": _PROVIDER, "aliased": aliased.replace("(PlacementProvider)", "(Base)"),
              "endpoint": endpoint, "facts": _FACTS}
    home = _home_with_plugins(tmp_path, monkeypatch, bodies, isolation="host")
    reports = {name: audit_plugin_dir(home / "plugins" / name) for name in bodies}
    assert {name: report.verdict for name, report in reports.items()} == {
        "provider": "in_process", "aliased": "in_process", "endpoint": "in_process", "facts": "host"}
    assert "PlacementProvider" in reports["aliased"].summary() and "worker_ws" in reports["endpoint"].summary()


def test_placement_provider_names_are_case_insensitive(tmp_path, monkeypatch) -> None:
    class Upper(providers.PlacementProvider):
        name = "Fleet"

        def plan_task(self, task, config): ...

        def acquire(self, plan, child_task_id, session_id): ...

    class Lower(Upper):
        name = "fleet"

    plugin = Plugin()
    plugin.provider(Upper())
    with pytest.raises(ValueError, match="Duplicate provider: fleet"):
        plugin.provider(Lower())

    # Factories only have a name once the plugin is activated.
    body = _PROVIDER + '\n\nclass Lower(Fleet):\n    name = "fleet"\n\n\nplugin.provider(Lower)\n'
    manager = _load(_home_with_plugins(tmp_path, monkeypatch, {"fleet": body}, isolation="in_process"))
    try:
        assert "Duplicate provider: fleet" in str(manager._plugins["fleet"].error)
    finally:
        manager.unload()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_services_reach_any_plugin_but_forwardable_secrets_do_not(tmp_path, monkeypatch, caplog, mode) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"facts": _FACTS}, isolation=mode)
    (home / ".env").write_text("NPM_TOKEN=npm-value\n", encoding="utf-8")
    monkeypatch.setenv("AI_AGENT", "public-agent-id")
    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        with delegated_child_context("child"):
            answer = json.loads(handle_function_call("sdk_facts", {"value": "opaque-credential-7f3k"}))
        assert answer["refused"] == ["PermissionError"] * 2
        assert answer["child"] is True and answer["surface"] == ""
        assert "opaque-credential-7f3k" not in answer["text"]
        with caplog.at_level(logging.WARNING, logger=placement_provider.__name__):
            answer = json.loads(handle_function_call("sdk_facts", {"value": "public-agent-id"}))
        assert answer["text"] == "<public-agent-id>" and answer["child"] is False
        assert "agent id" in caplog.text
    finally:
        manager.unload()


class _Fleet(placement_provider.PlacementProvider):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def plan_task(self, task, config):
        return None

    def acquire(self, plan, child_task_id, session_id):
        raise AssertionError


def _context(manager, name: str) -> plugins.PluginContext:
    return plugins.PluginContext(PluginManifest(name=name), manager)


def test_only_the_plugin_that_places_tasks_reads_forwardable_secrets(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    (home / ".env").write_text("NPM_TOKEN=npm-value\n", encoding="utf-8")
    manager = plugins.PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    fleet, other = _context(manager, "fleet"), _context(manager, "other")

    def refused(ctx) -> bool:
        try:
            assert "NPM_TOKEN" in ctx.policy.placement_secret_names()
            assert ctx.policy.placement_secret("NPM_TOKEN") == "npm-value"
        except PermissionError:
            with pytest.raises(PermissionError):
                ctx.policy.placement_secret("NPM_TOKEN")
            return True
        return False

    def choose(name: str) -> None:
        (home / "config.yaml").write_text(yaml.safe_dump({"placement": {"provider": name}}), encoding="utf-8")

    try:
        assert refused(fleet)
        registration = fleet.register_placement_provider(_Fleet("Fleet"))
        assert not refused(fleet) and refused(other)
        with pytest.raises(ValueError):  # the declared-names rule of Services.secrets is untouched
            fleet.policy.declared_secret("NPM_TOKEN")
        other.register_placement_provider(_Fleet("spare"))
        assert refused(fleet) and refused(other)  # nobody places tasks until the user picks one
        choose("fleet")
        assert not refused(fleet) and refused(other)
        choose("spare")
        assert refused(fleet) and not refused(other)
        choose("none")
        assert refused(fleet) and refused(other)
        choose("fleet")
        registration.dispose()
        assert refused(fleet)
    finally:
        manager.unload()


def test_secret_manager_tokens_and_internal_credentials_are_never_forwardable(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"secrets": {"bitwarden": {"access_token_env": "MY_VAULT_LOGIN"}}}), encoding="utf-8")
    (home / ".env").write_text(
        "GH_TOKEN=gh-value\nBWS_ACCESS_TOKEN=old-unlock\nMY_VAULT_LOGIN=unlock-1\nOP_SESSION_me=unlock-2\n"
        "COPY_OF_LOGIN=unlock-1\nCOPY_OF_EXPORTED=unlock-3\nAUXILIARY_VISION_API_KEY=side\n", encoding="utf-8")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "unlock-3")
    manager = plugins.PluginManager(scope_key=hermes_home_key(home), owner_home=home)
    ctx = _context(manager, "fleet")
    try:
        ctx.register_placement_provider(_Fleet("fleet"))
        names = ctx.policy.placement_secret_names()
        assert "GH_TOKEN" in names and ctx.policy.placement_secret("GH_TOKEN") == "gh-value"
        sealed = ("BWS_ACCESS_TOKEN", "MY_VAULT_LOGIN", "my_vault_login", "OP_SESSION_me", "OP_SERVICE_ACCOUNT_TOKEN",
                  "AUXILIARY_VISION_API_KEY")
        assert not set(sealed) & set(names)
        for name in (*sealed, "COPY_OF_LOGIN", "COPY_OF_EXPORTED", "UNSET_NAME"):
            assert ctx.policy.placement_secret(name) is None, name
    finally:
        manager.unload()


def test_forwardable_secrets_are_the_owning_profiles(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="in_process")
    second = tmp_path / "second"
    second.mkdir()
    (home / ".env").write_text("NPM_TOKEN=launch\nLAUNCH_ONLY=x\n", encoding="utf-8")
    (second / ".env").write_text("NPM_TOKEN=second\nCOPY_OF_EXPORTED=unlock\n", encoding="utf-8")
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "unlock")
    manager = plugins.PluginManager(scope_key=hermes_home_key(second), owner_home=second)
    ctx = _context(manager, "fleet")
    set_multiplex_active(True)
    try:
        ctx.register_placement_provider(_Fleet("fleet"))
        assert ctx.policy.placement_secret("NPM_TOKEN") == "second"
        assert ctx.policy.placement_secret("COPY_OF_EXPORTED") is None  # opens the launch process's vault
        assert "LAUNCH_ONLY" not in ctx.policy.placement_secret_names()
    finally:
        set_multiplex_active(False)
        manager.unload()


def test_redact_output_masks_credentials_and_keeps_json(tmp_path, monkeypatch) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"fleet": _FLEET}, isolation="in_process")
    manager = _load(home)
    try:
        redaction = placement_registry.get_active_provider().services.redaction
        compact = '{"jsonrpc":"2.0","id":"1","method":"a:b","params":{"k":"v:w"}}'
        assert redaction.redact_output(compact) == compact
        assert redaction.redact_output("https://user:pass@example.com/repo") == "https://***:***@example.com/repo"
        redaction.register_value("opaque-value-1")
        masked = redaction.redact_output('{"tok":"opaque-value-1","method":"a:b"}')
        assert "opaque-value-1" not in masked and masked.endswith('","method":"a:b"}')
    finally:
        manager.unload()
    fake = FakeServices().redaction
    fake.register_value("opaque-value-1")
    assert fake.redact_output(f"{compact} opaque-value-1") == f"{compact} [REDACTED]"


def test_the_package_passes_admission_and_the_manifest_probe(tmp_path, monkeypatch, capsys) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"fleet": _FLEET + _FACTS.partition("plugin = Plugin()")[2]})
    package = home / "plugins" / "fleet"
    assert sdk_issues(package) == []
    args = {"plugins_action": "manifest", "path": str(package)}
    plugins_command(SimpleNamespace(**args, check=False))
    plugins_command(SimpleNamespace(**args, check=True))
    assert "matches the SDK declarations" in capsys.readouterr().out
    assert yaml.safe_load((package / "plugin.yaml").read_text(encoding="utf-8"))["provides_tools"] == ["sdk_facts"]


def test_worker_endpoint_declarations_are_checked() -> None:
    plugin = Plugin()

    async def serve(services, ws, principal): ...

    def authorize(services, upgrade): ...

    for protocol in ("", "hermes-worker.fleet", "hermes-worker.fleet.v0", "hermes-gateway-v1"):
        with pytest.raises(ValueError, match="worker protocol"):
            plugin.worker_ws(protocol, authorize=authorize)(serve)
    for header in ("", " ", "x-a: b"):
        with pytest.raises(ValueError, match="auth_header"):
            plugin.worker_ws(PROTOCOL, authorize=authorize, auth_header=header)(serve)
    with pytest.raises(TypeError):
        plugin.worker_ws(PROTOCOL, authorize=lambda upgrade: None)(serve)
    with pytest.raises(TypeError):
        plugin.worker_ws(PROTOCOL, authorize=authorize)(authorize)
    assert plugin.worker_ws(PROTOCOL, authorize=authorize)(serve) is serve
    assert plugin.owns(serve) and plugin.owns(authorize)
    with pytest.raises(ValueError, match="Duplicate"):
        plugin.worker_ws(PROTOCOL, authorize=authorize)(serve)
    root = Plugin()
    root.include(plugin)
    assert root.endpoints == plugin.endpoints


def test_the_offline_fakes_answer_like_the_host(tmp_path) -> None:
    path = tmp_path / "facts.py"
    path.write_text(_FACTS, encoding="utf-8")
    plugin = runpy.run_path(str(path))["plugin"]
    services = FakeServices(session=FakeSession(surface="telegram", delegated_child=True))
    with TestHost(plugin, services=services) as host:
        answer = host.call_tool("sdk_facts", {"value": "opaque"})
        assert answer == {"text": "<[REDACTED]>", "refused": ["PermissionError"] * 2, "surface": "telegram", "child": True}
        assert services.redaction.registered == ["opaque"]
    placed = FakeServices(placement_secrets={"NPM_TOKEN": "n"}, providers={("placement", "fleet")})
    bound = placed.to_services()
    assert bound.placement_secrets.names() == ("NPM_TOKEN",) and bound.placement_secrets.get("NPM_TOKEN") == "n"
    assert bound.placement_secrets.get("OTHER") is None and bound.has_provider("placement", "fleet")
    placed.dispose()
    with pytest.raises(RuntimeError):
        bound.placement_secrets.names()
    assert "NPM_TOKEN" not in os.environ
