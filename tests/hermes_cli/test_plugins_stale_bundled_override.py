"""A user copy that overrides a bundled plugin (#125437 R).

Overriding a bundled plugin with a same-named copy stays allowed. A copy that fails to load is simply off, as
before, and Hermes never switches to the built-in copy on its own. The failure is made visible instead (a
WARNING, `hermes doctor`, the dashboard Plugins page), naming the copy's exact path and what to do: delete or
rename that folder. Only copies discovery accepted as overrides, in the requested profile, are reported.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil

import pytest

_STALE = "from hermes_cli.module_removed_long_ago import thing\n"  # what an older install left behind
_HEALTHY = "def register(ctx):\n    pass\n"


@pytest.fixture(autouse=True)
def _fresh_process_state():
    """Each test is one process start: this process's failure notices start empty."""
    import importlib

    try:
        plugins_overrides = importlib.import_module("hermes_cli.plugins_overrides")
    except ImportError:  # a revision without in-memory notices has nothing to reset
        return
    with plugins_overrides._LOCK:
        plugins_overrides._FAILED.clear()


def _config(home: Path, **plugins) -> None:
    (home / "config.yaml").write_text(json.dumps({"plugins": {"isolation": "in_process", **plugins}}), encoding="utf-8")


def _agent_copy(home: Path, key: str, body: str, yaml_name: str | None = None) -> Path:
    copy = home / "plugins" / key
    copy.mkdir(parents=True)
    extra = "kind: backend\n" if "/" in key else ""
    (copy / "plugin.yaml").write_text(f"name: {yaml_name or key}\nversion: 1.0.0\n{extra}", encoding="utf-8")
    (copy / "__init__.py").write_text(body, encoding="utf-8")
    return copy


def _kanban_copy(home: Path, directory: str = "kanban") -> Path:
    from hermes_cli.plugins import get_bundled_plugins_dir

    bundled = get_bundled_plugins_dir() / "kanban" / "dashboard"
    stale = home / "plugins" / directory / "dashboard"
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


def _hub_notices() -> list:
    from hermes_cli import web_server
    from hermes_cli.web_server_dashboard import _merged_plugins_hub

    web_server._dashboard_plugins_cache = None
    return _merged_plugins_hub(force_refresh=True).get("override_notices", [])


def _doctor() -> tuple[list, str]:
    import contextlib
    import io

    from hermes_cli import doctor

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        issues = [i for _t, check in doctor.DOCTOR_CHECKS if "shadowed" in check.__name__
                  for i in check(False).manual_issues]
    return issues, out.getvalue()


_REMEDY = "Delete or rename that folder to use the built-in copy"


@pytest.mark.parametrize("case", ["agent-stale", "dashboard-stale", "category-stale", "healthy", "disabled"])
def test_a_failing_override_is_off_and_names_its_path_everywhere(case, caplog):
    home = Path(os.environ["HERMES_HOME"])
    kind = "dashboard" if case == "dashboard-stale" else "agent"
    key = {"dashboard-stale": "kanban", "category-stale": "web/firecrawl"}.get(case, "disk-cleanup")
    _config(home, **({"disabled": [key]} if case == "disabled" else {"enabled": [key]}))
    if kind == "dashboard":
        copy = _kanban_copy(home)
    else:
        copy = _agent_copy(home, key, _HEALTHY if case == "healthy" else _STALE,
                           yaml_name="web-firecrawl" if "/" in key else None)

    with caplog.at_level(logging.WARNING):
        state = _load(kind, key)
    failed = case.endswith("-stale")
    if case == "healthy":
        assert state == ("user", True)  # a working override wins, as always
    elif case == "disabled":
        assert not (state or (None, False))[1]
    else:
        assert state == ("user", False), state  # off, as on main: never switched to the bundled copy
    names = _names(copy)

    def said(text: str) -> bool:
        return names(text) and _REMEDY in text and "failed to load" in text
    assert bool([r.getMessage() for r in caplog.records if said(r.getMessage())]) == failed
    assert bool([n for n in _hub_notices() if said(n)]) == failed
    issues, shown = _doctor()
    assert names(shown), "doctor lists the accepted override in every case"
    assert bool([i for i in issues if said(i)]) == failed, issues


@pytest.mark.parametrize("case", ["unrelated", "other-profile", "renamed"])
def test_only_current_accepted_overrides_in_the_requested_profile_are_reported(case):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = Path(os.environ["HERMES_HOME"])
    if case == "unrelated":
        # my-board is its own plugin whose tab claims the bundled Kanban's name: discovery refuses the tab,
        # so it is not an override of Kanban and must never be reported as one.
        _config(home, enabled=["my-board"])
        board = _kanban_copy(home, "my-board")
        (board / "plugin.yaml").write_text("name: my-board\nversion: 1.0.0\n", encoding="utf-8")
        (board / "__init__.py").write_text(_HEALTHY, encoding="utf-8")
        _load("dashboard", "kanban")
        issues, shown = _doctor()
        assert not _names(board)(shown) and not issues, shown
        assert not [n for n in _hub_notices() if _names(board)(n)]
        return
    _config(home, enabled=["disk-cleanup"])
    copy = _agent_copy(home, "disk-cleanup", _STALE)
    assert _load("agent", "disk-cleanup") == ("user", False)
    assert [n for n in _hub_notices() if _names(copy)(n)], "control: the launch profile sees its failed copy"
    if case == "renamed":  # the user followed the advice: the notice retires
        copy.rename(copy.with_name("disk-cleanup.old"))
        assert not [n for n in _hub_notices() if "disk-cleanup" in n]
        return
    other = home / "profiles" / "b"
    (other / "plugins").mkdir(parents=True)
    _config(other, enabled=["disk-cleanup"])
    token = set_hermes_home_override(other)
    try:  # a request scoped to profile b: its own plugins, none of them failed
        assert not [n for n in _hub_notices() if _names(copy)(n)]
        issues, shown = _doctor()
        assert not _names(copy)(shown) and not issues, shown
    finally:
        reset_hermes_home_override(token)
