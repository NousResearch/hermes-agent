"""``services.models.offer``: a plugin's own model becomes the main one, and Hermes undoes it once the plugin is off."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
from agent.subagent_lifecycle import bind_subagent_parent
from hermes_cli import plugins, plugins_cmd
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_store import ConfigStore
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.plugin_sdk.model_offer import _withdraw, rename_offer
from hermes_cli.plugins_cmd_toggle import _persist_plugin_selection
from plugins.config_backends import remote as remote_backend
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli import test_dashboard_plugin_services as dashboard_services
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.plugins.config_backends.stub_plane import StubPlane, remote_env
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tui_gateway import server

daemon, served = dashboard_services.daemon, dashboard_services.served  # fixtures

URL = "http://127.0.0.1:4999/v1"
_ROUTER = """
import json, os
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()

def attempt(services, args):
    options = json.loads(args)
    try:
        route = services.models.offer(options.pop("model", "kit/auto"), **{"provider": "kit-route", **options})
        return json.dumps([os.getpid(), route.provider, route.model, route.base_url])
    except (PermissionError, ValueError) as error:
        return json.dumps([os.getpid(), type(error).__name__, str(error)])

@plugin.command("offer")
def offer(ctx, args):
    return attempt(ctx.services, args)

@plugin.tool
def offer_tool(ctx: ToolCall, args: str) -> str:
    return attempt(ctx.services, args)
"""
_ROUTE = """
from providers import register_provider
from providers.base import ProviderProfile

class Route(ProviderProfile):
    def fetch_models(self, *, api_key=None, base_url=None, timeout=8.0):
        return ["kit/auto", "kit/fast"]

register_provider(Route(name="kit-route", aliases=("kit",), env_vars=("KIT_ROUTE_KEY",),
                        base_url="http://127.0.0.1:4110/v1", fallback_models=("kit/auto",)))
register_provider(Route(name="kit-other", env_vars=("KIT_ROUTE_KEY",),
                        base_url="http://127.0.0.1:4111/v1", fallback_models=("kit/auto",)))
"""
_API = """
import json, os, threading, time
from pathlib import Path
from fastapi import APIRouter

class Backend:
    def build_router(self, dashboard):
        routes = APIRouter()

        @routes.get("/setup")
        def setup(out: str):
            services = dashboard.services
            def work():
                while not Path(out + ".go").exists():
                    time.sleep(0.02)
                try:
                    answer = services.models.offer("kit/auto", provider="kit-route").model
                except Exception as error:
                    answer = repr(error)
                Path(out + ".tmp").write_text(answer)
                os.replace(out + ".tmp", out)
            threading.Thread(target=work, daemon=True).start()
            return {"started": True}

        return routes

dashboard_backend = Backend()
"""
MINE = {"provider": "custom", "default": "mine", "base_url": "https://mine.example/v1", "api_key": "k-mine",
        "openai_runtime": "auto"}


def _config(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text())


def _edit(home: Path, **sections) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump({**_config(home), **sections}))


def _companion(root: Path, tier: str = "verified", pin: bool = True) -> None:
    manifest = yaml.safe_load((root / "plugin.yaml").read_text())
    (root / "plugin.yaml").write_text(yaml.safe_dump({**manifest, "provides_model_providers": ["route"]}))
    (root / "route").mkdir()
    (root / "route/plugin.yaml").write_text("name: kit-route-package\nkind: model-provider\n")
    (root / "route/__init__.py").write_text(_ROUTE)
    _record(root, tier, pin)


def _record(root: Path, tier: str, pin: bool = True) -> None:
    (root.parent / ".install-metadata.json").write_text(json.dumps({root.name: {
        "source": "https://example.com/kit.git", "catalog": {"name": root.name, "tier": tier, "pin": pin, "sha": "a" * 40}}}))


def _publish(*_args, plugins=None, **_kwargs) -> None:
    """The real selection writer, without resolving a Python environment."""
    from hermes_cli.runtime_state import finish_publication
    from pm import paths
    from pm.publication import PluginSelection

    PluginSelection(dict(plugins.data)).publish(paths.repo_root())
    finish_publication(paths.repo_root())


@pytest.fixture(params=["in_process", "host"])
def kit(request, tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"kit": _ROUTER}, isolation=request.param)
    _companion(home / "plugins/kit")
    _edit(home, model=dict(MINE))
    monkeypatch.setenv("KIT_ROUTE_KEY", "kit-route-local-token")
    monkeypatch.setattr("pm.client.sync_venv", _publish)
    manager = plugins.get_plugin_manager()

    def offer(tool: bool = False, **options) -> list:
        text = json.dumps(options)
        answer = handle_function_call("offer_tool", {"args": text}) if tool else invoke_plugin_command(
            plugins.get_plugin_command_handler("offer"), text, session_id="s", session_key="k", platform="cli", source="cli")
        pid, *rest = json.loads(answer)
        assert (pid == os.getpid()) == (request.param == "in_process")
        return rest

    with isolated_provider_registry():
        manager.discover_and_load(force=True)
        try:
            assert not manager.failed_loads()
            yield SimpleNamespace(home=home, offer=offer, manager=manager)
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()


in_process = pytest.mark.parametrize("kit", ["in_process"], indirect=True)


def _rpc(**params) -> None:
    reply = server.handle_request({"id": "1", "method": "plugins.manage", "params": params})
    assert reply["result"]["ok"], reply


def _picker(kit) -> None:
    _persist_plugin_selection(["kit"], set(), set(), {0})


def _hand_edit(kit) -> None:
    _edit(kit.home, plugins={**_config(kit.home)["plugins"], "enabled": [], "disabled": ["kit"]})
    kit.manager.discover_and_load(force=True)  # what the gateway's reload and the next start run


def _folder_gone(kit) -> None:
    import shutil

    shutil.rmtree(kit.home / "plugins/kit")
    plugins_cmd.cmd_remove("kit")


WAYS_OFF = {
    "cli disable": lambda kit: plugins_cmd.cmd_disable("kit"),
    "cli remove": lambda kit: plugins_cmd.cmd_remove("kit"),
    "gateway disable": lambda kit: _rpc(action="toggle", name="kit", enable=False),
    "gateway remove": lambda kit: _rpc(action="remove", name="kit"),
    "picker": _picker,
    "hand edit": _hand_edit,
    "folder gone": _folder_gone,
}


def test_an_offer_selects_the_model_and_a_disable_restores_the_first_route(kit) -> None:
    assert kit.offer(base_url=URL) == ["kit-route", "kit/auto", URL]
    model = _config(kit.home)["model"]
    assert (model["provider"], model["default"], model["base_url"]) == ("kit-route", "kit/auto", URL)
    assert "api_key" not in model and model["openai_runtime"] == "auto"
    assert kit.offer(model="kit/fast") == ["kit-route", "kit/fast", URL]  # the address in use stays
    plugins_cmd.cmd_disable("kit")
    config = _config(kit.home)
    assert config["model"] == MINE and "model_offers" not in config["plugins"]


@in_process
@pytest.mark.parametrize("way", WAYS_OFF)
def test_every_way_off_restores_the_replaced_route(kit, way) -> None:
    assert kit.offer()[0] == "kit-route"
    WAYS_OFF[way](kit)
    config = _config(kit.home)
    assert config["model"] == MINE and "model_offers" not in config["plugins"]


@in_process
@pytest.mark.parametrize("way", [way for way in WAYS_OFF if way not in ("hand edit", "folder gone")])
def test_without_a_record_the_route_and_its_auxiliary_pins_are_cleared(kit, way) -> None:
    _edit(kit.home, model={"provider": "kit-route", "default": "kit/auto", "base_url": URL},
          auxiliary={"approval": {"provider": "kit", "model": "kit/fast", "base_url": URL, "timeout": 9},
                     "vision": {"provider": "openrouter", "model": "v"}})
    WAYS_OFF[way](kit)
    config = _config(kit.home)
    assert not {"provider", "default", "base_url"} & set(config.get("model") or {})
    assert config["auxiliary"]["approval"] == {"provider": "auto", "model": "", "timeout": 9}
    assert config["auxiliary"]["vision"] == {"provider": "openrouter", "model": "v"}


@in_process
def test_a_model_picked_since_and_a_provider_that_stays_are_left_alone(kit) -> None:
    kit.offer()
    picked = {"provider": "openrouter", "default": "a/b"}
    _edit(kit.home, model=dict(picked))
    plugins_cmd.cmd_disable("kit")
    assert _config(kit.home)["model"] == picked and "model_offers" not in _config(kit.home)["plugins"]
    # The user's own endpoint of that name serves the route without the plugin.
    plugins_cmd.dashboard_set_agent_plugin_enabled("kit", enabled=True)
    own = {"provider": "kit-route", "default": "x"}
    _edit(kit.home, model=dict(own), providers={"kit-route": {"base_url": "http://10.0.0.5/v1"}})
    plugins_cmd.cmd_disable("kit")
    assert _config(kit.home)["model"] == own


@in_process
def test_a_later_plugins_record_never_brings_back_a_provider_that_is_gone(kit) -> None:
    kit.offer()
    config = _config(kit.home)
    config["plugins"]["model_offers"]["later"] = {"provider": "later-route", "replaced": {"provider": "kit-route"}}
    later = {"provider": "later-route", "default": "l"}
    _edit(kit.home, plugins=config["plugins"], model=dict(later))
    plugins_cmd.cmd_disable("kit")
    config = _config(kit.home)
    route = {key: value for key, value in MINE.items() if key != "openai_runtime"}
    assert config["model"] == later
    assert config["plugins"]["model_offers"] == {"later": {"provider": "later-route", "replaced": route}}
    rename_offer("later", "renamed")
    assert list(_config(kit.home)["plugins"]["model_offers"]) == ["renamed"]


@in_process
def test_a_second_provider_of_the_plugin_keeps_the_first_replaced_route(kit) -> None:
    kit.offer()
    assert kit.offer(provider="kit-other")[0] == "kit-other"
    record = _config(kit.home)["plugins"]["model_offers"]["kit"]
    assert (record["provider"], record["replaced"]["default"]) == ("kit-other", "mine")
    # Picked in Hermes' own model menu: still a route of the plugin's.
    _edit(kit.home, model={"provider": "kit-route", "default": "kit/fast"})
    kit.offer(provider="kit-other")
    plugins_cmd.cmd_disable("kit")
    assert {**_config(kit.home)["model"], "openai_runtime": "auto"} == MINE


@in_process
@pytest.mark.parametrize("under", ["kit-route", "kit-other"])
def test_offers_stacked_both_ways_leave_no_cycle(kit, under) -> None:
    kit.offer()
    config = _config(kit.home)
    later = {"provider": "later-route", "default": "l"}
    config["plugins"]["model_offers"]["later"] = {"provider": "later-route", "replaced": {"provider": under}}
    _edit(kit.home, plugins=config["plugins"], model=dict(later))
    kit.offer(provider="kit-other")
    offers = _config(kit.home)["plugins"]["model_offers"]
    assert offers["kit"]["replaced"] == later and offers["later"]["replaced"]["default"] == "mine"
    plugins_cmd.cmd_disable("kit")
    config = _config(kit.home)
    assert config["model"] == later and config["plugins"]["model_offers"]["later"]["replaced"]["default"] == "mine"


@in_process
@pytest.mark.parametrize("change", [{"default": "x"}, {"base_url": "http://127.0.0.1:7777/v1"}, {}])
def test_a_provider_still_served_is_restored_only_while_the_offer_is_selected(kit, change) -> None:
    kit.offer(base_url=URL)
    chosen = {**_config(kit.home)["model"], **change}
    _edit(kit.home, model=dict(chosen), providers={"kit-route": {"base_url": chosen["base_url"], "models": ["x"]}})
    plugins_cmd.cmd_disable("kit")
    config = _config(kit.home)
    assert config["model"] == (chosen if change else MINE) and "model_offers" not in config["plugins"]


@in_process
def test_an_endpoint_the_user_named_like_a_companion_is_restored(kit) -> None:
    own = {"provider": "kit-other", "default": "x"}
    _edit(kit.home, model=dict(own), providers={"kit-other": {"base_url": "http://10.0.0.5/v1", "models": ["x"]}})
    kit.offer()
    plugins_cmd.cmd_disable("kit")
    assert _config(kit.home)["model"] == own


@in_process
@pytest.mark.parametrize("names", [None, "kit", 3, ["kit", 3, None]])
def test_a_disable_seen_by_discovery_clears_pins_to_every_recorded_name(kit, names) -> None:
    kit.offer()
    plugins_config = _config(kit.home)["plugins"]
    record = plugins_config["model_offers"]["kit"]
    assert record["names"] == ["kit", "kit-other", "kit-route"]
    if names is not None:  # a hand-edited value must not keep the route from being restored
        record["names"] = names
    _edit(kit.home, plugins=plugins_config, auxiliary={"vision": {"provider": "kit", "model": "kit/fast"}})
    _hand_edit(kit)
    config = _config(kit.home)
    assert config["model"] == MINE
    assert config["auxiliary"]["vision"]["provider"] == ("auto" if names is None or isinstance(names, list) else "kit")


def test_refused_offers_change_nothing(kit, tmp_path, monkeypatch) -> None:
    before = _config(kit.home)

    def refused(kind: str, **options) -> None:
        assert kit.offer(**options)[0] == kind
        assert _config(kit.home) == before

    refused("ValueError", provider="openrouter")
    for url in ("https://kit.example/v1", "http://10.0.0.5/v1", "http://u:p@127.0.0.1/v1", "http://127.0.0.1.example/v1",
                "ftp://127.0.0.1/v1", "http://127.0.0.1:port/v1"):
        refused("ValueError", base_url=url)
    refused("PermissionError", tool=True)
    turn = SimpleNamespace()
    with bind_subagent_parent(turn):
        refused("PermissionError")
    root = kit.home / "plugins/kit"
    for record in (("community", True), ("verified", False)):
        _record(root, *record)
        refused("PermissionError")
    _record(root, "official")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("model: {provider: openrouter}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    refused("PermissionError")


@pytest.mark.parametrize("beta", [False, True])
def test_dashboard_setup_may_offer_from_a_thread_after_the_reply(served, tmp_path, beta) -> None:
    """The second profile's routes run in its plugin host, where such a thread has no caller."""
    home = served.beta if beta else served.launch
    root = home / "plugins/panel"
    (root / "dashboard").mkdir(parents=True)
    (root / "dashboard/manifest.json").write_text(json.dumps({"name": "panel", "api": "plugin_api.py"}))
    (root / "dashboard/plugin_api.py").write_text(_API)
    (root / "plugin.yaml").write_text("name: panel\nversion: '1.0'\n")
    (root / "__init__.py").write_text("def register(ctx):\n    pass\n")
    _companion(root)
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["panel"]}, "model": MINE}))
    (home / ".env").write_text("KIT_ROUTE_KEY=kit-route-local-token\n")
    out = tmp_path / "answer"
    with isolated_provider_registry():
        assert served.get("setup", beta=beta, out=str(out)) == {"started": True}
        Path(f"{out}.go").touch()
        wait_until(out.exists, timeout=60, what="the setup thread's answer")
        assert out.read_text() == "kit/auto"
    config = _config(home)
    assert config["model"]["provider"] == "kit-route"
    assert config["plugins"]["model_offers"]["panel"]["replaced"]["default"] == "mine"


def _down(*_args, **_kwargs):
    raise ConfigBackendUnavailable("backend down")


def _unread(*_args, **_kwargs):
    raise OSError("config.yaml is busy")


@in_process
@pytest.mark.parametrize("read, error", [
    ("hermes_cli.config.load_config", _unread), ("hermes_cli.config.load_config_readonly", _down),
    ("hermes_cli.config_store.ConfigStore.read", _unread), ("hermes_cli.config_store.ConfigStore.read", _down)])
def test_an_unreadable_config_never_counts_as_a_disabled_plugin(kit, monkeypatch, caplog, read, error) -> None:
    kit.offer()
    before = _config(kit.home)
    with monkeypatch.context() as patch:
        patch.setattr(read, error)
        kit.manager._restore_offered_models()
        if read.endswith("ConfigStore.read"):
            assert "Could not read" in caplog.text
    assert _config(kit.home) == before
    _hand_edit(kit)  # the record is still there for a real disable
    assert _config(kit.home)["model"] == MINE


@in_process
def test_a_failed_read_never_takes_the_users_endpoint_for_the_plugins(kit, monkeypatch, caplog) -> None:
    own = {"provider": "kit-route", "default": "x"}
    _edit(kit.home, model=dict(own), providers={"kit-route": {"base_url": "http://10.0.0.5/v1", "models": ["x"]}})
    before = _config(kit.home)
    for error in (_unread, _down):
        with monkeypatch.context() as patch:
            patch.setattr(ConfigStore, "read", error)
            _withdraw("kit", frozenset({"kit-route"}))
        assert _config(kit.home) == before and "Could not read" in caplog.text
        caplog.clear()
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", _unread)  # the lookup by name swallows this one
    plugins_cmd.cmd_disable("kit")
    assert _config(kit.home)["model"] == own


@in_process
@pytest.mark.parametrize("offered", [False, True])
def test_a_builtin_alias_the_plugin_also_claims_keeps_its_route(kit, offered) -> None:
    route = kit.home / "plugins/kit/route/__init__.py"
    route.write_text(_ROUTE.replace('aliases=("kit",)', 'aliases=("kit", "chatgpt")'))
    kit.manager.discover_and_load(force=True)
    mine = {"provider": "chatgpt", "default": "gpt-5.5"}  # Hermes' own name for openai-codex
    _edit(kit.home, model=dict(mine), auxiliary={"vision": {"provider": "chatgpt", "model": "gpt-5.5"}})
    if offered:
        kit.offer()
        assert "chatgpt" in _config(kit.home)["plugins"]["model_offers"]["kit"]["names"]
    plugins_cmd.cmd_disable("kit")
    config = _config(kit.home)
    assert config["model"] == mine and config["auxiliary"]["vision"]["provider"] == "chatgpt"


@in_process
@pytest.mark.parametrize("query", ["", "?tenant=a"])
def test_a_model_is_checked_at_the_address_being_offered(kit, query) -> None:
    class Models(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps({"object": "list", "data": [{"id": "only-here", "object": "model"}]}).encode()
            self.send_response(200 if self.path == f"/v1/models{query}" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Models) as listing:
        threading.Thread(target=listing.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{listing.server_port}/v1{query}"
        before = _config(kit.home)
        assert kit.offer(model="served-nowhere", base_url=url)[0] == "ModelAssignmentRejected" and _config(kit.home) == before
        assert kit.offer(model="only-here", base_url=url) == ["kit-route", "only-here", url]
        listing.shutdown()
    assert _config(kit.home)["model"]["base_url"] == url


@in_process
@pytest.mark.parametrize("url, same", [(URL, True), ("http://127.0.0.1:4998/v1", False)])
def test_an_offer_made_again_with_its_address_keeps_the_saved_api_mode(kit, monkeypatch, url, same) -> None:
    from hermes_cli import model_assignment

    checked, validate = [], model_assignment.validated_main_model_selection
    monkeypatch.setattr(model_assignment, "validated_main_model_selection",
                        lambda config, *args: checked.append(dict(config["model"])) or validate(config, *args))
    kit.offer(base_url=URL)
    _edit(kit.home, model={**_config(kit.home)["model"], "api_mode": "anthropic_messages", "key_env": "KIT_ROUTE_KEY"})
    assert kit.offer(model="kit/fast", base_url=url) == ["kit-route", "kit/fast", url]
    model = _config(kit.home)["model"]
    assert (model["default"], model["api_mode"], model["base_url"]) == ("kit/fast", "anthropic_messages", url)
    # A key saved for the old address is neither kept for another one nor used to check it.
    assert ("key_env" in model, "key_env" in checked[-1]) == (same, same)


@pytest.fixture
def plane(kit, monkeypatch):
    """Remote Config serving *kit*'s config from here on."""
    with StubPlane() as remote:
        remote.profile("default")["values"] = {**_config(kit.home), "model": {**MINE, "api_key": "${MINE_KEY}"}}
        for name, value in remote_env(remote).items():
            monkeypatch.setenv(name, value)
        remote_backend._reset_for_tests()
        yield remote
        remote_backend._reset_for_tests()


@in_process
@pytest.mark.parametrize("locked", ["plugins", "plugins.model_offers", "model", "model.provider", "model.default"])
def test_an_offer_with_a_locked_route_or_record_changes_nothing(kit, plane, locked) -> None:
    plane.upper_locks = [{"path": locked, "level": "tenant"}]
    refused = kit.offer()
    assert refused[0] == "PermissionError" and "locked" in refused[1]
    assert plane.patches() == [] and plane.profile("default")["values"]["model"]["default"] == "mine"


@in_process
def test_a_withdrawal_with_a_locked_section_saves_no_part_of_it(kit, plane, monkeypatch, caplog) -> None:
    assert kit.offer()[0] == "kit-route"
    values = plane.profile("default")["values"]
    values["auxiliary"] = {"vision": {"provider": "kit", "model": "kit/fast"}}
    monkeypatch.setattr("hermes_cli.plugin_sdk.model_offer._served", lambda *_args: False)  # as once the plugin is gone
    sent = len(plane.patches())
    for locked in ("auxiliary", "plugins", "model", ""):
        plane.upper_locks = [{"path": locked, "level": "tenant"}] if locked else []
        remote_backend._reset_for_tests()
        _withdraw("kit", frozenset({"kit", "kit-route"}))
        assert (len(plane.patches()) == sent and "Could not restore" in caplog.text) == bool(locked)
        caplog.clear()
    values = plane.profile("default")["values"]
    assert values["model"]["default"] == "mine" and values["auxiliary"]["vision"]["provider"] == "auto"
    assert "kit" not in values["plugins"].get("model_offers", {})
