from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import web_server
import hermes_cli.config as _cfg_mod
import hermes_cli.web_routers.dashboard_ui as _rt_dashboard_ui
import hermes_cli.web_server_dashboard as _web_server_dashboard
import hermes_cli.web_server_memory as _web_server_memory
from hermes_cli import plugins_cmd
from hermes_cli import plugin_catalog
from hermes_cli import plugins_cmd_catalog
from tools import registry as tools_registry


_PLUGIN_ROW = [("demo", "1.0.0", "demo plugin", "user", "/tmp/demo-plugin", "demo")]


def _patch_minimal_hub_dependencies(monkeypatch, *, check_fn, discover_all_plugins=None):
    monkeypatch.setattr(web_server, "_get_dashboard_plugins", lambda force_rescan=False: [])
    monkeypatch.setattr(_web_server_memory, "_discover_memory_provider_statuses", list)
    monkeypatch.setattr(_cfg_mod, "get_hermes_home", lambda: Path("/tmp/hermes-home"))
    monkeypatch.setattr(_cfg_mod, "load_config", lambda: {"dashboard": {"hidden_plugins": []}})

    monkeypatch.setattr(
        plugins_cmd,
        "_discover_all_plugins",
        discover_all_plugins or (lambda: list(_PLUGIN_ROW)),
    )
    monkeypatch.setattr(plugins_cmd, "_get_current_context_engine", lambda: "compressor")
    monkeypatch.setattr(plugins_cmd, "_get_current_memory_provider", lambda: "")
    monkeypatch.setattr(plugins_cmd, "_discover_context_engines", list)
    monkeypatch.setattr(plugins_cmd, "_get_disabled_set", lambda: set())
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"demo"})
    monkeypatch.setattr(plugins_cmd, "_read_manifest", lambda _path: {"provides_tools": ["demo_tool"]})

    monkeypatch.setattr(
        tools_registry.registry,
        "get_entry",
        lambda _name: SimpleNamespace(check_fn=check_fn),
    )



def test_plugins_hub_does_not_probe_cold_check_fns(monkeypatch):
    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()

    calls = {"count": 0, "threads": set()}

    def check_fn():
        calls["count"] += 1
        calls["threads"].add(threading.current_thread())
        return False

    _patch_minimal_hub_dependencies(monkeypatch, check_fn=check_fn)

    payload = _web_server_dashboard._merged_plugins_hub(force_refresh=True)

    # The request path itself must never execute the probe: the cold verdict
    # is unknown, so the payload reports no auth requirement. Any probing
    # happens on a background warmer thread, never inline.
    assert payload["plugins"][0]["auth_required"] is False
    assert payload["plugins"][0]["auth_command"] == ""
    assert threading.current_thread() not in calls["threads"]


def test_plugins_hub_cold_cache_schedules_background_probe(monkeypatch):
    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()

    probe_ran = threading.Event()

    def check_fn():
        probe_ran.set()
        return False

    _patch_minimal_hub_dependencies(monkeypatch, check_fn=check_fn)

    scheduled: list = []
    real_schedule = _web_server_dashboard._schedule_check_fn_probe

    def tracking_schedule(fn):
        thread = real_schedule(fn)
        scheduled.append(thread)
        return thread

    monkeypatch.setattr(_web_server_dashboard, "_schedule_check_fn_probe", tracking_schedule)

    # Cold cache → the fetch schedules a background probe and reports the
    # verdict as unknown (auth_required stays False for now).
    payload = _web_server_dashboard._merged_plugins_hub(force_refresh=True)
    assert payload["plugins"][0]["auth_required"] is False
    assert scheduled and scheduled[0] is not None

    scheduled[0].join(timeout=5)
    assert probe_ran.wait(timeout=5)

    # Once the TTL cache refreshes, the probed False verdict surfaces as an
    # auth requirement.
    refreshed = _web_server_dashboard._merged_plugins_hub(force_refresh=True)
    assert refreshed["plugins"][0]["auth_required"] is True
    assert refreshed["plugins"][0]["auth_command"] == "hermes auth demo"



def test_plugins_hub_uses_cached_failed_check_fn_verdict(monkeypatch):
    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()

    def check_fn():
        return False

    assert tools_registry._check_fn_cached(check_fn) is False
    _patch_minimal_hub_dependencies(monkeypatch, check_fn=check_fn)

    payload = _web_server_dashboard._merged_plugins_hub(force_refresh=True)

    assert payload["plugins"][0]["auth_required"] is True
    assert payload["plugins"][0]["auth_command"] == "hermes auth demo"





def test_plugins_hub_route_builds_catalog_annotations_off_event_loop(monkeypatch):
    """The synchronous catalog lookup must run in the route's worker thread."""
    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()
    event_loop_thread = threading.current_thread()
    annotation_threads: list[threading.Thread] = []

    _patch_minimal_hub_dependencies(monkeypatch, check_fn=lambda: True)
    monkeypatch.setattr(web_server, "_require_token", lambda _request: None)

    def removed_annotation(name, _dir_path, _removed_entries):
        annotation_threads.append(threading.current_thread())
        return "withdrawn by catalog" if name == "demo" else None

    monkeypatch.setattr(plugins_cmd_catalog, "removed_annotation", removed_annotation)
    monkeypatch.setattr(plugin_catalog, "resolved_removed_entries", list)

    payload = asyncio.run(_rt_dashboard_ui.get_plugins_hub(object()))

    assert payload["plugins"][0]["removed_reason"] == "withdrawn by catalog"
    assert annotation_threads == [annotation_threads[0]]
    assert annotation_threads[0] is not event_loop_thread


def test_plugin_install_endpoint_invalidates_hub_cache(monkeypatch):
    import asyncio

    from hermes_cli.web_models import _AgentPluginInstallBody

    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()

    calls = {"discover": 0}

    def discover_all_plugins():
        calls["discover"] += 1
        return list(_PLUGIN_ROW)

    _patch_minimal_hub_dependencies(
        monkeypatch,
        check_fn=lambda: True,
        discover_all_plugins=discover_all_plugins,
    )

    # Prime the TTL cache; a plain fetch must be served from it.
    _web_server_dashboard._merged_plugins_hub(force_refresh=True)
    _web_server_dashboard._merged_plugins_hub()
    assert calls["discover"] == 1

    # Simulate a successful install through the endpoint; its invalidation
    # hook must drop the memoized payload so the next fetch rebuilds.
    monkeypatch.setattr(web_server, "_require_token", lambda _request: None)
    monkeypatch.setattr(
        plugins_cmd, "dashboard_install_plugin", lambda *a, **k: {"ok": True}
    )

    asyncio.run(
        _rt_dashboard_ui.post_agent_plugin_install(
            object(), _AgentPluginInstallBody(identifier="demo")
        )
    )

    _web_server_dashboard._merged_plugins_hub()
    assert calls["discover"] == 2


@pytest.mark.platforms("windows")
def test_plugins_hub_skips_filesystem_probes_for_entrypoint_plugins(monkeypatch, tmp_path):
    """Entry-point plugins store ``module:attr`` rather than a path; on Windows
    passing that colon-bearing value to manifest or Path probes raises WinError 123 (#170767)."""
    tools_registry.invalidate_check_fn_cache()
    _web_server_dashboard._invalidate_plugins_hub_cache()

    real_reader = plugins_cmd._read_manifest
    user_plugin_dir = tmp_path / "plugins" / "fs-demo"
    user_plugin_dir.mkdir(parents=True)
    (user_plugin_dir / "plugin.yaml").write_text(
        "name: fs-demo\nversion: 1.0.0\ndescription: fs plugin\nprovides_tools:\n  - fs_tool\n",
        encoding="utf-8",
    )

    rows = [
        ("ep-enabled", "1.0", "enabled entrypoint", "entrypoint", "demo_plugin:register", "ep-enabled"),
        ("ep-inactive", "1.0", "inactive entrypoint", "entrypoint", "other_pkg.mod:setup", "ep-inactive"),
        ("fs-demo", "1.0.0", "fs plugin", "user", str(user_plugin_dir), "fs-demo"),
    ]
    _patch_minimal_hub_dependencies(
        monkeypatch,
        check_fn=lambda: True,
        discover_all_plugins=lambda: rows,
    )
    monkeypatch.setattr(_cfg_mod, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(plugins_cmd, "_get_enabled_set", lambda: {"ep-enabled", "fs-demo"})
    monkeypatch.setattr(plugins_cmd, "_read_manifest", real_reader)

    payload = _web_server_dashboard._merged_plugins_hub(force_refresh=True)
    by_name = {p["name"]: p for p in payload["plugins"]}

    assert by_name["ep-enabled"]["source"] == "entrypoint"
    assert by_name["ep-enabled"]["path"] == "demo_plugin:register"
    assert by_name["ep-enabled"]["runtime_status"] == "enabled"
    assert by_name["ep-enabled"]["can_remove"] is False
    assert by_name["ep-enabled"]["can_update_git"] is False
    assert by_name["ep-enabled"]["has_dashboard_manifest"] is False

    assert by_name["ep-inactive"]["source"] == "entrypoint"
    assert by_name["ep-inactive"]["runtime_status"] == "inactive"

    # Directory-backed plugin retains normal filesystem/manifest inspection (including Windows drive paths).
    assert by_name["fs-demo"]["source"] == "user"
    assert by_name["fs-demo"]["can_remove"] is True
    assert by_name["fs-demo"]["runtime_status"] == "enabled"
