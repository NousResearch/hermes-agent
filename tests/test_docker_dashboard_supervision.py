"""Dashboard supervision contracts for the s6 finish script.

Regression for #49567: a providerless non-loopback dashboard bind is a
permanent configuration refusal, so the supervisor parks the slot instead of
restart-looping; a refusal a restart may clear stays restartable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FINISH = REPO / "docker" / "s6-rc.d" / "dashboard" / "finish"


def _run_sh(script: Path, *args: str, env: dict) -> int:
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("requires a POSIX sh to exercise the shipped s6 script")
    assert sh is not None  # for type checkers after the skip above
    result = subprocess.run(
        [sh, str(script), *args],
        env={**os.environ, **env},
        capture_output=True, text=True, timeout=10, check=False,
    )
    return result.returncode


def test_finish_parks_the_auth_gate_refusal_instead_of_restarting():
    """EX_CONFIG (78) from the auth gate must map to s6's permanent-failure
    marker (125) so s6-supervise stops the restart loop (#49567)."""
    assert _run_sh(FINISH, "78", "0", env={"HERMES_DASHBOARD": "1"}) == 125


def test_finish_still_restarts_real_crashes_when_enabled():
    """Non-78 exits of an enabled dashboard stay restartable (exit 0) and the
    disabled-slot path keeps its permanent-failure marker."""
    assert _run_sh(FINISH, "1", "0", env={"HERMES_DASHBOARD": "1"}) == 0
    assert _run_sh(FINISH, "256", "15", env={"HERMES_DASHBOARD": "yes"}) == 0
    assert _run_sh(FINISH, "0", "0", env={"HERMES_DASHBOARD": ""}) == 125


@pytest.mark.parametrize(
    ("gaps", "status", "finish_rc"),
    [([], 78, 125), (["sso failed to load: boom"], 1, 0)],
    ids=["configuration-refusal-parks", "retryable-refusal-restarts"],
)
def test_standalone_dashboard_refusal_exit_reaches_the_s6_slot(monkeypatch, capsys, gaps, status, finish_rc):
    """`hermes dashboard`'s auth-gate refusal leaves with EX_CONFIG (78) when the configuration
    decided it, so the shipped finish script parks the slot; a refusal a restart may clear keeps 1
    and stays restartable. A plain SystemExit(<message>) exited 1 either way (#49567)."""
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth import clear_providers
    from hermes_cli.main_dashboard import _start_dashboard_server

    clear_providers()
    monkeypatch.setattr(web_server, "_sign_in_plugin_load_gaps", lambda: list(gaps))
    for name in ("auth_required", "bound_host", "trusted_public_hosts"):
        monkeypatch.setattr(web_server.app.state, name, getattr(web_server.app.state, name, None), raising=False)

    with pytest.raises(SystemExit) as exit_info:
        _start_dashboard_server(
            web_server.start_server, host="0.0.0.0", port=9119, open_browser=False, allow_public=False,
        )

    assert exit_info.value.code == status
    assert "no auth providers" in capsys.readouterr().err
    assert _run_sh(FINISH, str(exit_info.value.code), "0", env={"HERMES_DASHBOARD": "1"}) == finish_rc
