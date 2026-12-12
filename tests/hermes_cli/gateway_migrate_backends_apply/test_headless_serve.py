"""Headless ``hermes serve`` migrations skip the Webapp bundle build and HTML verification.

On a headless VPS running ``hermes serve``, Node/pnpm and ``dist-webapp`` may not exist. Migrating
a ``serve`` backend must neither call ``host.build_bundle()`` nor fail verification on
``host.webapp_page_problem()``, while still verifying API readiness (``/api/status``, gateway PID
ownership, and auth-provider parity). ``hermes dashboard`` migrations keep building and verifying
the Webapp bundle unchanged.
"""
from __future__ import annotations

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_plan as plan_mod
from hermes_cli.gateway_migrate_backends import BackendItem
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost, _BACKEND_PID


class _HeadlessHost(FakeHost):
    """FakeHost representing a headless machine with no ``dist-webapp`` bundle and no pnpm."""

    def __init__(self, home, *, mode: str = "serve", host: str = "127.0.0.1", port: int = 9119,
                 argv: list[str] | None = None, supervisor: str = "systemd", scope: str = "user"):
        super().__init__(home, host=host, supervisor=supervisor, scope=scope)
        self.argv = list(argv) if argv is not None else [
            "/venv/bin/python", "-m", "hermes_cli.main", mode, "--host", host, "--port", str(port),
        ]
        self.bundle_present = False
        self.build_calls = 0
        self.page_problem_calls = 0
        self.page_problem_message: str | None = "the Webapp bundle cannot be served: index.html is missing"

    def bundle_missing(self):
        return None if self.bundle_present else "The Webapp is not built (dist-webapp/index.html is missing)."

    def build_bundle(self):
        self.build_calls += 1
        self._change("build_bundle")
        self.bundle_present = True
        self.page_problem_message = None

    def webapp_page_problem(self, host: str, port: int):
        self.page_problem_calls += 1
        return self.page_problem_message


def test_serve_plan_and_apply_skip_bundle_build_and_html_verification(home):
    host = _HeadlessHost(home, mode="serve", host="127.0.0.1", port=9119)
    host.fail_at["build_bundle"] = AssertionError("build_bundle must not be called for headless serve")

    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert plan.rec["mode"] == "serve"
    assert plan.bundle_missing is None
    assert "skip Webapp bundle" in next(s["title"] for s in plan.step_titles() if s["name"] == "webapp_bundle")
    assert "Webapp page served" not in next(s["title"] for s in plan.step_titles() if s["name"] == "verify")

    code = engine.apply(host, plan)
    assert code == engine.EXIT_OK
    assert host.build_calls == 0
    assert host.page_problem_calls == 0
    manifest = engine.read_manifest(home)
    assert manifest is not None and manifest["state"] == "done"


def test_serve_apply_still_verifies_api_status_and_rolls_back_when_unready(home, monkeypatch):
    monkeypatch.setattr(engine, "VERIFY_SECONDS", 0.01)
    host = _HeadlessHost(home, mode="serve", host="127.0.0.1", port=9119)
    host.gateway_lies = True  # gateway_status returns None -> API not ready

    plan = plan_mod.build_plan(host)
    assert plan.blockers == []

    code = engine.apply(host, plan)
    assert code == engine.EXIT_ROLLED_BACK
    assert host.build_calls == 0
    assert host.page_problem_calls == 0


def test_serve_inline_bootstrap_argv_preserves_serve_mode_despite_redaction(home):
    inline_argv = [
        "/usr/bin/python3", "-I", "-c",
        "import sys, runpy; sys.path.insert(0, '/root'); "
        "sys.argv = ['main.py', 'serve', '--host', '127.0.0.1', '--port', '9119']; "
        "sys._hermes_relaunched = True; runpy.run_module('hermes_cli.main', run_name='__main__', alter_sys=True)",
    ]
    host = _HeadlessHost(home, mode="serve", host="127.0.0.1", port=9119, argv=inline_argv)

    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert plan.rec["mode"] == "serve"
    assert "<inline launcher source>" in plan.rec["argv"]
    assert plan.bundle_missing is None

    assert engine.apply(host, plan) == engine.EXIT_OK
    assert host.build_calls == 0
    assert host.page_problem_calls == 0


def test_serve_system_unit_manual_steps_omit_webapp_build(home):
    host = _HeadlessHost(home, mode="serve", host="127.0.0.1", port=9119, supervisor="systemd", scope="system")
    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert len(plan.unsupported) == 1
    _item, _why, steps = plan.unsupported[0]
    assert not any("--build-only" in step for step in steps), steps


def test_dashboard_control_still_builds_and_verifies_webapp_bundle(home):
    host = _HeadlessHost(home, mode="dashboard", host="127.0.0.1", port=9119)

    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert plan.rec["mode"] == "dashboard"
    assert plan.bundle_missing is not None

    code = engine.apply(host, plan)
    assert code == engine.EXIT_OK
    assert host.build_calls == 1
    assert host.page_problem_calls == 1


def test_dashboard_control_rolls_back_when_webapp_page_check_fails(home, monkeypatch):
    monkeypatch.setattr(engine, "VERIFY_SECONDS", 0.01)
    host = _HeadlessHost(home, mode="dashboard", host="127.0.0.1", port=9119)
    host.bundle_present = True
    host.page_problem_message = "GET http://127.0.0.1:9119/ is not the Webapp page"

    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert engine.apply(host, plan) == engine.EXIT_ROLLED_BACK
    assert host.page_problem_calls >= 1


@pytest.mark.parametrize(("pick_port", "expect_mode", "expect_build_calls"), [
    (9119, "serve", 0),
    (9120, "dashboard", 1),
])
def test_multiple_backends_preserve_selected_mode(home, pick_port, expect_mode, expect_build_calls):
    class _TwoBackendsHost(_HeadlessHost):
        def _webapp_on_9119(self):
            return self.gw["active"] and self.webapp_settings().enabled and self.webapp_settings().port == pick_port

        def backends(self):
            return [
                BackendItem(
                    supervisor="systemd", running=True, pid=_BACKEND_PID,
                    argv=["/venv/bin/python", "-m", "hermes_cli.main", "serve", "--host", "127.0.0.1", "--port", "9119"],
                    unit="hermes-serve.service", scope="user",
                    unit_path="/home/u/.config/systemd/user/hermes-serve.service",
                    state="enabled", hermes_home=str(self.home), this_home=True,
                ),
                BackendItem(
                    supervisor="systemd", running=True, pid=_BACKEND_PID + 1,
                    argv=["/venv/bin/python", "-m", "hermes_cli.main", "dashboard", "--host", "127.0.0.1", "--port", "9120"],
                    unit="hermes-dashboard.service", scope="user",
                    unit_path="/home/u/.config/systemd/user/hermes-dashboard.service",
                    state="enabled", hermes_home=str(self.home), this_home=True,
                ),
            ]

    host = _TwoBackendsHost(home)
    plan = plan_mod.build_plan(host, address=("127.0.0.1", pick_port))
    assert plan.blockers == []
    assert plan.rec["mode"] == expect_mode
    assert (plan.bundle_missing is None) is (expect_mode == "serve")
    assert engine.apply(host, plan) == engine.EXIT_OK
    assert host.build_calls == expect_build_calls
