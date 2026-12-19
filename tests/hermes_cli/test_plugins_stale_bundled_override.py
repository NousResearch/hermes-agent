"""A user copy that overrides a bundled plugin (#125437 R).

Overriding a bundled plugin with a same-named copy stays allowed. A copy that fails to load is simply off, as
before, and Hermes never switches copies on its own; nothing is stored. The failure is made visible: ONE
warning where the load fails names the copy's path as discovered and what to do, and `hermes doctor` lists
every override that discovery accepts for the active profile (a linked checkout and a plugins dir shared by
profiles included), with the same failure line for an agent plugin that fails to load.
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


@pytest.mark.parametrize("case", ["agent-stale", "dashboard-stale", "category-stale", "linked-stale",
                                  "healthy", "disabled"])
def test_a_failing_override_is_off_with_one_warning_naming_its_path(case, caplog):
    home = Path(os.environ["HERMES_HOME"])
    kind = "dashboard" if case == "dashboard-stale" else "agent"
    key = {"dashboard-stale": "kanban", "category-stale": "web/firecrawl"}.get(case, "disk-cleanup")
    _config(home, **({"disabled": [key]} if case == "disabled" else {"enabled": [key]}))
    copy = _kanban_copy(home) if kind == "dashboard" else _agent_copy(
        home, key, _HEALTHY if case == "healthy" else _STALE, linked=case == "linked-stale")

    with caplog.at_level(logging.WARNING):
        state = _load(kind, key)
    failed = case.endswith("-stale")
    if case == "healthy":
        assert state == ("user", True)  # a working override wins, as always
    elif case == "disabled":
        assert not (state or (None, False))[1]
    else:
        assert state == ("user", False), state  # off, as on main: never switched to the bundled copy
    about = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and f"'{key}'" in r.getMessage()]
    if not failed:
        assert not about, about
        return
    assert len(about) == 1, about  # ONE warning, at the place the load failed
    assert about[0].startswith(f"Your copy of '{key}' at ") and _names(copy)(about[0]) and _REMEDY in about[0]
    assert "checkouts" not in about[0], "the path as discovered: the link, not where it points"


@pytest.mark.parametrize("case", ["agent-failed", "dashboard", "linked", "shared-plugins-dir", "healthy"])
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
    copy = _agent_copy(home, "disk-cleanup", _HEALTHY if case == "healthy" else _STALE, linked=case == "linked")
    issues, shown = _doctor(home)
    assert _names(copy)(shown), "doctor lists the accepted override"
    failed = [i for i in issues if _names(copy)(i) and _REMEDY in i and "failed to load" in i]
    assert bool(failed) == (case != "healthy"), issues
    assert not [i for i in failed if "checkouts" in i], "the link's path, not its target"
