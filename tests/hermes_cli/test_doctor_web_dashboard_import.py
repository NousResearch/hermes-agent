"""``hermes doctor`` reports a dashboard web surface that dies at import (#124214).

The optional ``web`` extra pins fastapi/starlette in lockstep, but the standalone starlette
security pin ships in several other extras — so a venv can end up with starlette 1.x beside an
older fastapi. ``hermes dashboard`` then dies constructing ``FastAPI(...)`` with a TypeError
(not an ImportError), so the module's own lazy-install fallback never fires, and the process
exits before printing anything. The doctor probe imports the web surface in a subprocess so the
crash lands in the report instead of the user's terminal.
"""

from __future__ import annotations

import sys

from hermes_cli import doctor_platform as dp


class _FakeCompleted:
    def __init__(self, returncode: int, stderr: str = ""):
        self.returncode = returncode
        self.stderr = stderr


def _run_check(monkeypatch, completed, recorded):
    def fake_run(*args, **kwargs):
        recorded.append((args, kwargs))
        return completed

    monkeypatch.setattr(dp.subprocess, "run", fake_run)
    monkeypatch.setattr(dp, "_PACKAGES", ())
    finding = dp._check_package_imports(False)
    return finding


def test_drifted_pair_is_a_reported_issue(capsys, monkeypatch):
    stderr = (
        'File ".../fastapi/routing.py", line 835, in __init__\n'
        "TypeError: Router.__init__() got an unexpected keyword argument 'on_startup'\n"
    )
    recorded: list = []
    finding = _run_check(monkeypatch, _FakeCompleted(1, stderr), recorded)

    out = capsys.readouterr().out
    assert "Dashboard web surface" in out and "✗" in out
    assert "Router.__init__() got an unexpected keyword argument 'on_startup'" in out
    assert any("hermes pm repair" in i for i in finding.issues)


def test_probe_runs_without_lazy_installs(capsys, monkeypatch):
    recorded: list = []
    _run_check(monkeypatch, _FakeCompleted(0, ""), recorded)

    (args, kwargs) = recorded[0]
    assert args[0][:2] == [sys.executable, "-c"]
    assert args[0][2] == "import hermes_cli.web_server"
    env = kwargs["env"]
    assert env["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
    assert kwargs["timeout"] >= 60


def test_dashboard_and_package_imports_overlap_but_report_in_order(monkeypatch, capsys):
    from threading import Event
    from hermes_cli import doctor

    started = Event()
    package_checked = Event()

    def probe(*args, **kwargs):
        started.set()
        assert package_checked.wait(5)
        return _FakeCompleted(1, "dashboard failed")

    def packages():
        assert started.wait(5)
        yield "sys", "package checked", False
        package_checked.set()

    monkeypatch.setattr(dp.subprocess, "run", probe)
    monkeypatch.setattr(dp, "_PACKAGES", packages())
    check = dict(doctor.DOCTOR_CHECKS)["Required Packages"]
    finding = check(False)
    output = capsys.readouterr().out
    assert output.index("package checked") < output.index("dashboard failed")
    assert len(finding.issues) == 1
