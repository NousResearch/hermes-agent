"""A user copy that overrides a bundled plugin (#125437 R).

Overriding a bundled plugin with a same-named copy stays allowed. A copy that fails to load is simply off, as
before, and Hermes never switches to the built-in copy on its own. The failure is made visible instead (a
WARNING, `hermes doctor`, the dashboard Plugins page), together with the one explicit remedy:
`hermes plugins reset <name>`, which moves the copy aside so the built-in copy is used from the next start.
"""
from __future__ import annotations

from argparse import Namespace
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


def _agent_copy(home: Path, name: str, body: str) -> Path:
    copy = home / "plugins" / name
    copy.mkdir(parents=True)
    (copy / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
    (copy / "__init__.py").write_text(body, encoding="utf-8")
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


def _load(kind: str):
    """What a start does: agent plugins discovered and loaded, dashboard plugins discovered and mounted."""
    from fastapi import FastAPI

    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set

    if kind == "agent":
        manager = PluginManager()
        manager.discover_and_load(force=True)
        plugin = manager._plugins.get("disk-cleanup")
        return None if plugin is None else (plugin.manifest.source, plugin.enabled)
    plugin = next(p for p in dashboard._discover_dashboard_plugins() if p["name"] == "kanban")
    app = FastAPI()
    with dashboard._plugin_api_mount_lock:
        dashboard._mount_one_plugin_api(app, plugin, _get_enabled_set(), _get_disabled_set())
    return plugin["source"], dashboard._plugin_api_mounted(app, "kanban")


@pytest.mark.parametrize("case", ["agent-stale", "dashboard-stale", "healthy", "disabled"])
def test_a_failing_override_is_off_and_says_so_everywhere_with_the_reset_remedy(case, caplog, capsys):
    from hermes_cli import doctor
    from hermes_cli.web_server_dashboard import _merged_plugins_hub

    home = Path(os.environ["HERMES_HOME"])
    name = "kanban" if case == "dashboard-stale" else "disk-cleanup"
    _config(home, **({"disabled": [name]} if case == "disabled" else {"enabled": [name]}))
    copy = _kanban_copy(home) if case == "dashboard-stale" else _agent_copy(
        home, name, _HEALTHY if case == "healthy" else _STALE)

    with caplog.at_level(logging.WARNING):
        state = _load("dashboard" if case == "dashboard-stale" else "agent")
    failed = case.endswith("-stale")
    if case == "healthy":
        assert state == ("user", True)  # a working override wins, as always
    elif case == "disabled":
        assert not (state or (None, False))[1]
    else:
        assert state == ("user", False), state  # off, as on main: never switched to the bundled copy
    reset_hint = f"hermes plugins reset {name}"
    where = os.path.join("plugins", copy.name).lower()  # the copy, however the temp root is spelled (8.3 on Windows)

    def names_copy(text: str) -> bool:
        return where in text.lower()
    warned = [r.getMessage() for r in caplog.records if names_copy(r.getMessage()) and reset_hint in r.getMessage()]
    assert bool(warned) == failed, warned
    notices = [n for n in _merged_plugins_hub(force_refresh=True).get("override_notices", []) if names_copy(n)]
    assert bool(notices) == failed and all(reset_hint in n and "failed to load" in n for n in notices), notices

    capsys.readouterr()
    issues = [i for _title, check in doctor.DOCTOR_CHECKS if "shadowed" in check.__name__
              for i in check(False).manual_issues]
    shown = capsys.readouterr().out
    assert names_copy(shown), "doctor lists the override in every case"
    # A copy that failed in this process says it failed and what to run.
    assert bool([i for i in issues if names_copy(i) and reset_hint in i and "failed" in i]) == failed, issues


@pytest.mark.parametrize("kind", ["agent", "dashboard", "no-twin"])
def test_reset_moves_the_copy_aside_and_the_built_in_copy_is_used_next_start(kind, capsys):
    from hermes_cli.plugins_cmd import plugins_command

    home = Path(os.environ["HERMES_HOME"])
    name = {"agent": "disk-cleanup", "dashboard": "kanban", "no-twin": "my-own-tool"}[kind]
    _config(home, enabled=[name])
    copy = _kanban_copy(home) if kind == "dashboard" else _agent_copy(home, name, _STALE)

    if kind == "no-twin":
        with pytest.raises(SystemExit):
            plugins_command(Namespace(plugins_action="reset", name=name))
        assert "no built-in copy" in capsys.readouterr().out.replace("\n", " ")
        assert (copy / "plugin.yaml").is_file(), "refused: the copy is untouched"
        return
    plugins_command(Namespace(plugins_action="reset", name=name))
    printed = capsys.readouterr().out.replace("\n", " ")
    aside = [p for p in (home / "plugins.disabled").iterdir() if p.name.startswith(f"{name}.disabled-")]
    assert len(aside) == 1 and not copy.exists() and any(aside[0].rglob("*.py")), "kept aside, not deleted"
    assert str(aside[0]) in printed and "next start" in printed
    assert _load(kind) == ("bundled", True)  # the next start uses the built-in copy
