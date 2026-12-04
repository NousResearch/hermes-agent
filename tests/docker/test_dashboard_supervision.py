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

REPO = Path(__file__).resolve().parents[2]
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


_SERVING = "⚠ install out of sync (pnpm: not installed or outdated)\nServing at http://127.0.0.1:9119"


def _slot_run(tmp_path, status_rc: int, status_text: str = _SERVING, answers: bool | int = True,
              port_free_on: int = 0, env: dict | None = None) -> tuple[int, int, list[str], str]:
    """The shipped run/finish scripts with the slot already decided ``webapp``, a stand-in ``hermes``
    (``webapp --status`` prints *status_text* and exits *status_rc*), non-root, no s6, and a stand-in
    Python whose helper says the address *answers* HTTP (an int: from that check on) and that the port
    is free from check *port_free_on* on (0: never); every other helper step fails. Each stand-in call
    is one line of the returned trace (``py ...`` for the helper)."""
    if shutil.which("sh") is None:
        pytest.skip("requires a POSIX sh to exercise the shipped s6 script")
    mark, trace = tmp_path / "serve", tmp_path / "trace"
    mark.write_text("webapp\n")
    bins = tmp_path / "bin"
    bins.mkdir()
    serves_on = answers if type(answers) is int else (1 if answers else 0)
    nth = 'n=$(($(cat "$TRACE.$1" 2>/dev/null || echo 0) + 1)); echo "$n" > "$TRACE.$1"; [ "$2" -gt 0 ] && [ "$n" -ge "$2" ]'
    for name, body in {"id": "echo 10000", "sleep": ":",
                       "hermes": f'echo "$*" >> "$TRACE"; case "$1" in dashboard) exit 0;; esac; '
                                 f'printf "%s\\n" "$STATUS_TEXT"; exit {status_rc}',
                       "py": f'echo "py $*" >> "$TRACE"; nth() {{ {nth}; }}; case " $* " in '
                             f'*" serving "*) nth serving {serves_on}; exit $?;; '
                             f'*" port-free "*) nth port-free {port_free_on}; exit $?;; esac; exit 1'}.items():
        (bins / name).write_text("#!/bin/sh\n" + body + "\n")
        (bins / name).chmod(0o755)
    env = {"PATH": f"{bins}:/usr/bin:/bin", "TRACE": str(trace), "HOME": str(tmp_path),
           "HERMES_DASHBOARD": "1", "STATUS_TEXT": status_text, **(env or {})}

    def run(name, *args):
        text = (FINISH.parent / name).read_text().replace("/opt/data", str(tmp_path)).replace(
            "/run/hermes-dashboard/serve", str(mark)).replace("/opt/hermes/.venv/bin/python", str(bins / "py"))
        return subprocess.run(["sh", "-c", text, name, *args], env=env, capture_output=True, text=True,
                              timeout=30, check=False)
    ran = run("run")
    finished = run("finish", str(ran.returncode))
    return ran.returncode, finished.returncode, trace.read_text().splitlines(), ran.stderr


def test_slot_never_records_the_operators_gateway_start(tmp_path):
    """`hermes gateway start` records desired_state=running, which outlives HERMES_DASHBOARD."""
    rc, finish_rc, calls, _err = _slot_run(tmp_path, status_rc=0)
    assert (rc, finish_rc) == (0, 125)
    assert "gateway start" not in calls


def test_slot_falls_back_to_the_dashboard_when_the_webapp_never_serves(tmp_path):
    """The address is never left dark: no Webapp within the wait -> the old dashboard, and a crash of
    it keeps restarting (finish 0), with the reason on stderr."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=1)
    assert any(c.startswith("dashboard ") for c in calls), calls
    assert (rc, finish_rc) == (0, 0)
    assert "starting `hermes dashboard` as before" in err
    assert (tmp_path / "serve").read_text() == "dashboard\n"


@pytest.mark.parametrize(
    ("status_text", "answers"),
    [("Unavailable: could not store the Webapp's browser credential in /opt/data/webapp/session-token "
      "(Permission denied)", True),
     (_SERVING, False)],
    ids=["status-unavailable-exits-0", "serving-but-nothing-answers"],
)
def test_slot_parks_only_when_the_webapp_serves_the_address(tmp_path, status_text, answers):
    """`hermes webapp --status` exits 0 for every state it reports; the slot must not take that as
    serving. An unavailable Webapp, or a status that says serving while nothing answers at the
    address, ends in the old dashboard like a gateway that never serves."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=0, status_text=status_text, answers=answers)
    assert any(c.startswith("dashboard ") for c in calls), calls
    assert (rc, finish_rc) == (0, 0)
    assert "starting `hermes dashboard` as before" in err
    assert (tmp_path / "serve").read_text() == "dashboard\n"


@pytest.mark.parametrize(("serves_on", "parks"), [(30, True), (31, False)],
                         ids=["serves-on-the-last-check", "would-serve-one-check-later"])
def test_slot_runs_30_status_checks_and_keeps_a_success_on_the_last(tmp_path, serves_on, parks):
    """The wait is 30 checks, as the log says. A Webapp that serves on the 30th is kept (the slot
    parks); no 31st check runs whose success would be read as a timeout and tear a working Webapp down."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=0, answers=serves_on)
    assert calls.count("webapp --status") == 30
    assert (rc, finish_rc) == ((0, 125) if parks else (0, 0))
    assert any(c.startswith("dashboard ") for c in calls) is not parks
    assert ("after 30 status checks" in err) is not parks
    assert (tmp_path / "serve").read_text() == ("webapp\n" if parks else "dashboard\n")


@pytest.mark.parametrize(("free_on", "warns"), [(15, False), (0, True)],
                         ids=["free-on-the-last-check", "never-free"])
def test_fallback_runs_15_port_checks_and_keeps_a_success_on_the_last(tmp_path, free_on, warns):
    """The fallback's wait for the address is 15 checks; a port that is free on the 15th is not
    reported as still in use."""
    _rc, _finish_rc, calls, err = _slot_run(tmp_path, status_rc=1, port_free_on=free_on)
    assert sum(c.startswith("py ") and " port-free " in c for c in calls) == 15
    assert ("is still in use" in err) is warns
    assert any(c.startswith("dashboard ") for c in calls)
