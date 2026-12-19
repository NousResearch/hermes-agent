"""A stale same-named user copy of a bundled plugin (#125437 R).

Overriding a bundled plugin with a same-named copy stays allowed. A copy that fails to load is off in that
process, as before, and the failure is recorded. From the next start, while the copy is unchanged, the one
selector (``plugins_effective``) puts the bundled copy in effect for every consumer, and doctor and the
dashboard say so. Each "process" below is a real interpreter started over the same home.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

_REPO = Path(__file__).resolve().parents[2]

_DASHBOARD = r"""
import json, sys
from starlette.testclient import TestClient
from hermes_cli import web_server
from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache, _mount_plugin_api_routes

_mount_plugin_api_routes()
client = TestClient(web_server.app)
owner = {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}

def state():
    _invalidate_plugins_hub_cache()
    mod = sys.modules.get("hermes_dashboard_plugin_kanban")
    listed = {p["name"]: p for p in client.get("/api/dashboard/plugins", headers=owner).json()}
    return {"routes": sorted(r.path for r in web_server.app.router.routes
                             if getattr(r, "path", "").startswith("/api/plugins/kanban/")),
            "api_file": getattr(mod, "__file__", None),
            "source": listed.get("kanban", {}).get("source"),
            "asset": client.get("/dashboard-plugins/kanban/dist/index.js").text,
            "notices": client.get("/api/dashboard/plugins/hub", headers=owner).json().get("override_notices", [])}

started = state()
rescan = client.get("/api/dashboard/plugins/rescan", headers=owner).status_code
print(json.dumps({"start": started, "rescan": rescan, "after_rescan": state()}))
"""

_AGENT = r"""
import json
from hermes_cli import doctor
from hermes_cli.plugins import PluginManager

def state(manager):
    plugin = manager._plugins.get("disk-cleanup")
    return None if plugin is None else {"source": plugin.manifest.source, "enabled": plugin.enabled}

manager = PluginManager()
manager.discover_and_load(force=True)
started = state(manager)
manager.discover_and_load(force=True)  # a rescan asks the same selector
issues = [i for _t, check in doctor.DOCTOR_CHECKS if "plugin" in check.__name__ for i in check(False).manual_issues]
print(json.dumps({"start": started, "rescan": state(manager), "doctor": issues}))
"""


def _process(script: str) -> dict:
    """One Hermes process start over this test's home."""
    done = subprocess.run([sys.executable, "-c", script], cwd=_REPO, env=dict(os.environ), capture_output=True,
                          text=True, timeout=240, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _config(home: Path, **plugins) -> None:
    (home / "config.yaml").write_text(json.dumps({"plugins": {"isolation": "in_process", **plugins}}), encoding="utf-8")


_STALE = "from hermes_cli.module_removed_long_ago import thing\n"  # what an older install left behind


def test_a_stale_kanban_dashboard_copy_is_off_then_the_bundled_one_serves_routes_and_assets_after_restart():
    from hermes_cli.plugins import get_bundled_plugins_dir

    home = Path(os.environ["HERMES_HOME"])
    _config(home, enabled=["kanban"])
    bundled = get_bundled_plugins_dir() / "kanban" / "dashboard"
    stale = home / "plugins" / "kanban" / "dashboard"
    (stale / "dist").mkdir(parents=True)
    shutil.copy(bundled / "manifest.json", stale / "manifest.json")
    (stale / "plugin_api.py").write_text(_STALE, encoding="utf-8")
    (stale / "dist" / "index.js").write_text("// the stale user copy\n", encoding="utf-8")
    bundled_js = (bundled / "dist" / "index.js").read_text(encoding="utf-8")

    first = _process(_DASHBOARD)
    assert first["start"]["routes"] == [] and first["start"]["source"] == "user", first["start"]  # off, as on main
    assert any(str(stale.parent) in n and "from the next start" in n for n in first["start"]["notices"]), first

    second = _process(_DASHBOARD)
    for state in (second["start"], second["after_rescan"]):
        assert state["routes"] and Path(state["api_file"]).parent == bundled, state
        assert state["source"] == "bundled" and state["asset"] == bundled_js
    assert second["rescan"] == 200


@pytest.mark.parametrize("case", ["stale", "healthy", "disabled", "edited"])
def test_the_bundled_copy_takes_over_only_from_an_unchanged_failed_override(case):
    home = Path(os.environ["HERMES_HOME"])
    _config(home, enabled=["disk-cleanup"])
    copy = home / "plugins" / "disk-cleanup"
    copy.mkdir(parents=True)
    (copy / "plugin.yaml").write_text("name: disk-cleanup\nversion: 1.0.0\n", encoding="utf-8")
    healthy = "def register(ctx):\n    pass\n"
    (copy / "__init__.py").write_text(healthy if case == "healthy" else _STALE, encoding="utf-8")

    first = _process(_AGENT)
    want_first = {"source": "user", "enabled": case == "healthy"}
    assert first["start"] == want_first == first["rescan"], first  # never swapped inside the process
    if case == "disabled":
        _config(home, enabled=[], disabled=["disk-cleanup"])
    if case == "edited":  # the user fixes their copy: it is tried again
        (copy / "__init__.py").write_text(healthy, encoding="utf-8")

    second = _process(_AGENT)
    want = {"stale": {"source": "bundled", "enabled": True}, "healthy": {"source": "user", "enabled": True},
            "edited": {"source": "user", "enabled": True}}.get(case)
    if case == "disabled":
        assert not (second["start"] or {}).get("enabled") and not (second["rescan"] or {}).get("enabled"), second
    else:
        assert second["start"] == want == second["rescan"], second
    failed = [i for i in second["doctor"] if "failed to load" in i]
    assert bool(failed) == (case in ("stale", "disabled")), second["doctor"]
    assert any(f"your copy at {copy}" in i for i in second["doctor"]), "doctor names the override"
