"""MCP calls, skills, host settings, language packs and idle tasks of an SDK plugin, in both loaders."""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.i18n import t
from hermes_cli import plugins
from hermes_cli.plugins_idle_tasks import iter_state_files, run_plugin_idle_tasks
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.calls import handle_function_call
from tools.mcp.manager import discover_mcp_tools

_CATALOG = """
import os
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.services import IdleTaskRun, Services

plugin = Plugin()
plugin.locale_dir("locales")


@plugin.idle_task("tidy", interval_hours=1, min_idle_hours=0, first_run="immediate")
def tidy(services: Services, run: IdleTaskRun) -> str:
    return ":".join(map(str, (type(run).__name__, run.name, run.run_count,
                              services.host_settings.get("display.language"), os.getpid())))


def refused(call):
    try:
        call()
    except (PermissionError, ValueError) as error:
        return type(error).__name__
    return "accepted"


@plugin.tool
def catalog_probe(ctx: ToolCall) -> dict:
    services = ctx.services
    echo = services.mcp.call("local", "echo", {"text": "hi"})
    shaped = services.mcp.call("local", "structured", {"key": "k", "count": 2})
    large = services.mcp.call("local", "large_text", {"length": 150000})
    missing = services.mcp.call("local", "absent")
    return {
        "pid": os.getpid(),
        "echo": [echo.ok, echo.result, echo.error, echo.truncated],
        "structured": shaped.structured,
        "large": large.truncated,
        "missing": [missing.ok, bool(missing.error)],
        "outside": refused(lambda: services.mcp.call("other", "echo", {"text": "x"})),
        "skills": sorted([s.name, s.description, s.category, s.enabled, s.path.parent.name]
                         for s in services.skills() if s.name in ("notes", "drafts")),
        "settings": [services.host_settings.get("display.language"), services.host_settings.get("terminal.backend")],
        "unlisted": refused(lambda: services.host_settings.get("model.api_key")),
    }
"""


def _skill(home: Path, folder: str, name: str, description: str) -> None:
    path = home / "skills" / folder / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nBody\n", encoding="utf-8")


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_catalog_services_and_declarations_reach_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"catalog": _CATALOG}, isolation=mode)
    locales = home / "plugins" / "catalog" / "locales"
    locales.mkdir()
    (locales / "pl.yaml").write_text("catalog_probe:\n  hello: Cześć\n", encoding="utf-8")
    _skill(home, "notes", "notes", "Take notes")
    _skill(home, "writing/drafts", "drafts", "Draft posts")
    config = yaml.safe_load((home / "config.yaml").read_text())
    config["plugins"]["entries"] = {"catalog": {"mcp_allowlist": ["local"]}}
    config["mcp_servers"] = {"local": stdio_server_config(env={"FAKE_MCP_ENV_ECHO": "alpha"}, extra={"trust": "full"})}
    config["display"] = {"language": "pl"}
    config["skills"] = {"disabled": ["drafts"]}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    with reset_mcp_state():
        discover_mcp_tools()
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        try:
            assert not manager.failed_loads()
            reply = json.loads(handle_function_call("catalog_probe", {}))
            assert (reply["pid"] != os.getpid()) == (mode == "host")
            assert reply["echo"] == [True, "alpha:hi", None, False]
            from hermes_cli.plugins_loader import _plugin_home_scope

            foreign = tmp_path / "other-profile"
            foreign.mkdir()
            with _plugin_home_scope(foreign):
                owner = plugins.PluginContext(manager._plugins["catalog"].manifest, manager)
                assert owner.call_mcp("local", "echo", {"text": "bound"})["result"] == "alpha:bound"
            assert reply["structured"] == {"key": "k", "count": 2, "status": "ok"}
            assert reply["large"] is True
            assert reply["missing"] == [False, True]
            assert reply["outside"] == "PermissionError"
            assert reply["skills"] == [["drafts", "Draft posts", "writing", False, "drafts"],
                                       ["notes", "Take notes", None, True, "notes"]]
            assert reply["settings"] == ["pl", "local"]
            assert reply["unlisted"] == "ValueError"
            assert t("catalog_probe.hello", lang="pl") == "Cześć"

            for hours in (0, 2):
                polled = run_plugin_idle_tasks(idle_for_seconds=60.0, now=datetime.now(UTC) + timedelta(hours=hours))
                for worker in polled.values():
                    worker.join(timeout=30)
                [(_path, state)] = list(iter_state_files("catalog"))
                kind, name, count, language, pid = state["last_summary"].split(":")
                assert (kind, name, int(count), language) == ("IdleTaskRun", "tidy", hours // 2, "pl")
                assert (int(pid) != os.getpid()) == (mode == "host")
        finally:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()
    assert t("catalog_probe.hello", lang="pl") == "catalog_probe.hello"
