"""A user copy that overrides a bundled plugin (#125437 R).

Overriding a bundled plugin with a same-named copy stays allowed. A copy that fails to load is simply off, as
before, and Hermes never switches copies on its own; nothing is stored. The failure is made visible: ONE
warning where the load fails names the copy's path as discovered and what to do, and `hermes doctor` lists
every override that discovery accepts for the active profile (a linked checkout and a plugins dir shared by
profiles included), with the same failure line for an agent plugin that fails to load.
main's own failure warning is never suppressed; the remedy line is added beside it on every attempt path.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from pathlib import Path
import shutil

import pytest

_STALE = "from hermes_cli.module_removed_long_ago import thing\n"  # what an older install left behind
_HEALTHY = "def register(ctx):\n    pass\n"
_REMEDY = "Delete or rename that folder to use the built-in copy"


def _config(home: Path, **plugins) -> None:
    (home / "config.yaml").write_text(json.dumps({"plugins": {"isolation": "in_process", **plugins}}), encoding="utf-8")


def _agent_files(folder: Path, key: str, body: str) -> None:
    folder.mkdir(parents=True)
    extra = "kind: backend\n" if "/" in key else ""
    name = "web-firecrawl" if key == "web/firecrawl" else key
    (folder / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n{extra}", encoding="utf-8")
    (folder / "__init__.py").write_text(body, encoding="utf-8")


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:  # Windows without the symlink privilege
        pytest.skip(f"cannot create a directory link here: {exc}")


def _agent_copy(home: Path, key: str, body: str, *, linked: bool = False) -> Path:
    copy = home / "plugins" / key
    if linked:  # the user's own checkout elsewhere, linked into plugins/
        _agent_files(home.parent / "checkouts" / key, key, body)
        _link(copy, home.parent / "checkouts" / key)
    else:
        _agent_files(copy, key, body)
    return copy


def _kanban_copy(home: Path) -> Path:
    from hermes_cli.plugins import get_bundled_plugins_dir

    bundled = get_bundled_plugins_dir() / "kanban" / "dashboard"
    stale = home / "plugins" / "kanban" / "dashboard"
    (stale / "dist").mkdir(parents=True)
    shutil.copy(bundled / "manifest.json", stale / "manifest.json")
    (stale / "plugin_api.py").write_text(_STALE, encoding="utf-8")
    (stale / "dist" / "index.js").write_text("// the stale user copy\n", encoding="utf-8")
    return stale.parent


def _load(kind: str, key: str):
    """What a start does: agent plugins discovered and loaded, dashboard plugins discovered and mounted."""
    from fastapi import FastAPI

    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set

    if kind == "agent":
        manager = PluginManager()
        manager.discover_and_load(force=True)
        plugin = manager._plugins.get(key)
        return None if plugin is None else (plugin.manifest.source, plugin.enabled)
    plugin = next(p for p in dashboard._discover_dashboard_plugins() if p["name"] == key)
    app = FastAPI()
    with dashboard._plugin_api_mount_lock:
        dashboard._mount_one_plugin_api(app, plugin, _get_enabled_set(), _get_disabled_set())
    return plugin["source"], dashboard._plugin_api_mounted(app, key)


def _names(copy: Path):
    tail = str(Path("plugins", *copy.parts[copy.parts.index("plugins") + 1:])).lower()  # 8.3-safe on Windows
    return lambda text: tail in text.lower()


def _doctor(home: Path) -> tuple[list, str]:
    from hermes_cli import doctor, plugins
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    saved = (plugins._plugin_manager, dict(plugins._plugin_managers_by_home))
    plugins._plugin_manager = None  # doctor is its own process: no manager loaded before it
    plugins._plugin_managers_by_home.clear()
    token = set_hermes_home_override(home)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            issues = [i for _t, check in doctor.DOCTOR_CHECKS if "shadowed" in check.__name__
                      for i in check(False).manual_issues]
    finally:
        reset_hermes_home_override(token)
        plugins._plugin_manager = saved[0]
        plugins._plugin_managers_by_home.clear()
        plugins._plugin_managers_by_home.update(saved[1])
    return issues, out.getvalue()


_EMPTY = "def register(ctx):\n    raise RuntimeError()\n"  # a failure whose message is empty


def _generic(key: str, kind: str, case: str = ""):
    """main's own warning for that attempt, left exactly as it is."""
    needle = {"noreg-skipped": "has no register() function", "gate-skipped": f"Plugin '{key}' skipped: "}.get(
        case, f"Failed to load plugin {key} API routes" if kind == "dashboard" else "Failed to load plugin '")
    return lambda text: needle in text


def _bundled_failing_firecrawl(home: Path, monkeypatch) -> Path:
    """A bundled tree whose web/firecrawl fails to load (HERMES_BUNDLED_PLUGINS points discovery at it)."""
    bundled = home.parent / "bundled"
    _agent_files(bundled / "web" / "firecrawl", "web/firecrawl", 'raise RuntimeError("BUNDLED-FAILURE")\n')
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(bundled))
    return bundled


def _host_restart_reload(home: Path, copy: Path) -> None:
    """reload.py host: a healthy override in the plugin host, then a broken edit and a host crash; the host
    restart reloads the override directly, without a discovery sweep."""
    from hermes_cli.plugins import PluginManager
    from tests.waiting import wait_until

    manager = PluginManager()
    manager.discover_and_load(force=True)
    assert manager._plugins["disk-cleanup"].enabled
    host = manager._plugin_host()
    try:
        (copy / "__init__.py").write_text('raise RuntimeError("HOST-RELOAD-FAILURE")\n', encoding="utf-8")
        host._proc.terminate()
        wait_until(lambda: getattr(manager._plugins.get("disk-cleanup"), "load_failed", False), timeout=30)
    finally:
        host.shutdown()


@pytest.mark.parametrize("case", ["agent-stale", "dashboard-stale", "category-stale", "linked-stale", "empty-stale",
                                  "host-reload-stale", "noreg-skipped", "gate-skipped", "bundled-after-removal",
                                  "excluded-user-only", "healthy", "disabled"])
def test_a_failing_override_keeps_mains_warning_and_adds_one_line_naming_its_path(case, caplog, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    kind = "dashboard" if case == "dashboard-stale" else "agent"
    key = {"dashboard-stale": "kanban", "category-stale": "web/firecrawl", "bundled-after-removal": "web/firecrawl",
           "excluded-user-only": "cron_providers/chronos"}.get(case, "disk-cleanup")
    isolation = "host" if case == "host-reload-stale" else "in_process"
    plugins = {"disabled": [key]} if case == "disabled" else {"enabled": [key]}
    (home / "config.yaml").write_text(json.dumps({"plugins": {"isolation": isolation, **plugins}}), encoding="utf-8")
    body = {"healthy": _HEALTHY, "empty-stale": _EMPTY, "host-reload-stale": _HEALTHY,
            "bundled-after-removal": _HEALTHY}.get(case, _STALE)
    if case == "bundled-after-removal":
        _bundled_failing_firecrawl(home, monkeypatch)
    copy = _kanban_copy(home) if kind == "dashboard" else _agent_copy(home, key, body, linked=case == "linked-stale")
    if case == "noreg-skipped":  # noreg.py: imports fine, has no register()
        (copy / "__init__.py").write_text("pass\n", encoding="utf-8")
    if case == "gate-skipped":  # gate.py: needs a newer Hermes
        monkeypatch.setattr("hermes_cli.plugins_manifest.running_hermes_version", lambda: "1.0.0")  # a parseable one
        (copy / "plugin.yaml").write_text('name: disk-cleanup\nversion: 1.0.0\nrequires_hermes: ">=9999.0.0"\n',
                                         encoding="utf-8")
    if case == "excluded-user-only":
        # excluded.py: a user-only plugin under a category name the agent scanner excludes for bundled plugins
        # (cron_providers is BUNDLED_OWN_DISCOVERY): bundled files exist there, but no bundled agent plugin.
        (copy / "plugin.yaml").write_text("name: my-local-plugin\nversion: 1.0.0\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        if case == "host-reload-stale":
            _host_restart_reload(home, copy)
        elif case == "bundled-after-removal":  # reload.py bundled: the override goes, the bundled copy fails
            from hermes_cli.plugins import PluginManager

            manager = PluginManager()  # one manager across both sweeps, as in a running process
            manager.discover_and_load(force=True)
            assert (manager._plugins[key].manifest.source, manager._plugins[key].enabled) == ("user", True)
            caplog.clear()
            copy.rename(home / "retired-firecrawl")
            manager.discover_and_load(force=True)
            assert (manager._plugins[key].manifest.source, manager._plugins[key].enabled) == ("bundled", False)
        else:
            state = _load(kind, key)
            if case == "healthy":
                assert state == ("user", True)  # a working override wins, as always
            elif case == "disabled":
                assert not (state or (None, False))[1]
            else:
                assert state == ("user", False), state  # off, as on main: never switched to the bundled copy
    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    generic = [m for m in messages if _generic(key, kind, case)(m)]
    remedy = [m for m in messages if m.startswith("Your copy of ")]
    if case in ("healthy", "disabled"):
        assert not generic and not remedy, messages
        return
    assert generic, messages  # main's own warning is never suppressed
    if case == "bundled-after-removal":
        assert "BUNDLED-FAILURE" in " ".join(generic) and not remedy, messages  # no user copy is involved
        return
    if case == "excluded-user-only":
        assert not remedy, messages  # no bundled plugin it could be overriding: never told to delete itself
        return
    assert len(remedy) == 1, messages  # one extra line, at the failed attempt
    assert remedy[0].startswith(f"Your copy of '{key}' at ") and _names(copy)(remedy[0]) and _REMEDY in remedy[0]
    assert "checkouts" not in remedy[0], "the path as discovered: the link, not where it points"
    if case == "empty-stale":
        assert any("RuntimeError" in m for m in generic), generic  # an empty message still names the failure


@pytest.mark.parametrize("case", ["agent-failed", "empty-error", "noreg-skipped", "dashboard", "linked",
                                  "shared-plugins-dir", "healthy"])
def test_doctor_lists_every_accepted_override_of_the_active_profile(case):
    home = Path(os.environ["HERMES_HOME"])
    if case == "dashboard":
        _config(home, enabled=["kanban"])
        copy = _kanban_copy(home)
        issues, shown = _doctor(home)
        assert _names(copy)(shown) and "overrides the built-in copy" in shown and "dashboard log" in shown, shown
        assert not issues, issues  # neutral: its load errors are the dashboard process's to report
        return
    if case == "shared-plugins-dir":
        # Two profiles share one plugins dir: red uses the copy (it fails), off has it disabled.
        red, off = home / "profiles" / "red", home / "profiles" / "off"
        red.mkdir(parents=True)
        _config(red, enabled=["disk-cleanup"])
        copy = _agent_copy(red, "disk-cleanup", _STALE)
        off.mkdir(parents=True)
        _link(off / "plugins", red / "plugins")
        _config(off, disabled=["disk-cleanup"])
        issues, _shown = _doctor(red)
        assert [i for i in issues if _names(copy)(i) and _REMEDY in i], issues
        issues, shown = _doctor(off)  # after red's failure, in the same process
        assert _names(off / "plugins" / "disk-cleanup")(shown) and "profiles" in shown, shown  # off's own path
        assert not issues, "a profile that does not load the copy is not told it failed"
        return
    _config(home, enabled=["disk-cleanup"])
    body = {"healthy": _HEALTHY, "empty-error": _EMPTY, "noreg-skipped": "pass\n"}.get(case, _STALE)
    copy = _agent_copy(home, "disk-cleanup", body, linked=case == "linked")
    issues, shown = _doctor(home)
    assert _names(copy)(shown), "doctor lists the accepted override"
    failed = [i for i in issues if _names(copy)(i) and _REMEDY in i and "failed to load" in i]
    assert bool(failed) == (case not in ("healthy", "noreg-skipped")), issues  # skipped is not failed
    assert not [i for i in failed if "checkouts" in i], "the link's path, not its target"
    if case == "empty-error":  # decided from the attempt's load_failed, not from a truthy error string
        assert "RuntimeError" in failed[0], failed
