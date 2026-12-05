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


def test_a_run_killed_before_the_handoff_is_restarted(tmp_path):
    """./finish parks the slot once ./run has seen the Webapp serve (exit 0), not on the boot plan alone:
    a run stopped during its wait (a signal, `s6-svc -r`; also the wait on a foreground gateway, which
    never ends by itself) is started again and waits again."""
    if shutil.which("sh") is None:
        pytest.skip("requires a POSIX sh to exercise the shipped s6 script")
    mark = tmp_path / "serve"
    mark.write_text("webapp\n")
    text = FINISH.read_text().replace("/run/hermes-dashboard/serve", str(mark))

    def finish(*args):
        return subprocess.run(["sh", "-c", text, "finish", *args], env={**os.environ, "HERMES_DASHBOARD": "1"},
                              capture_output=True, text=True, timeout=10, check=False).returncode
    assert (finish("0", "0"), finish("256", "15"), finish("1", "0")) == (125, 0, 0)


_SERVING = "⚠ install out of sync (pnpm: not installed or outdated)\nServing at http://127.0.0.1:9119"


def _slot_run(tmp_path, status_rc: int, status_text: str = _SERVING, answers: bool | int = True,
              port_free_on: int = 0, env: dict | None = None,
              foreground: bool = False) -> tuple[int, int, list[str], str]:
    """The shipped run/finish scripts with the slot already decided ``webapp``, a stand-in ``hermes``
    (``webapp --status`` prints *status_text* and exits *status_rc*), non-root, no s6, and a stand-in
    Python whose helper says the address *answers* HTTP (an int: from that check on) and that the port
    is free from check *port_free_on* on (0: never); every other helper step fails. *foreground* is
    the answer to "does the container's command run the gateway outside s6". Each stand-in call is one
    line of the returned trace (``py ...`` for the helper, ``s6-svstat``/``s6-svc`` for the s6 tools)."""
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
                             f'*" port-free "*) nth port-free {port_free_on}; exit $?;; '
                             f'*container_boot*) exit {0 if foreground else 1};; esac; exit 1',
                       "s6-svstat": 'echo "s6-svstat $*" >> "$TRACE"; echo true',
                       "s6-svc": 'echo "s6-svc $*" >> "$TRACE"'}.items():
        (bins / name).write_text("#!/bin/sh\n" + body + "\n")
        (bins / name).chmod(0o755)
    env = {"PATH": f"{bins}:/usr/bin:/bin", "TRACE": str(trace), "HOME": str(tmp_path),
           "HERMES_DASHBOARD": "1", "STATUS_TEXT": status_text, **(env or {})}

    def run(name, *args):
        text = (FINISH.parent / name).read_text().replace("/opt/data", str(tmp_path)).replace(
            "/run/hermes-dashboard/serve", str(mark)).replace("/opt/hermes/.venv/bin/python", str(bins / "py")).replace(
            "/command/", f"{bins}/")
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


@pytest.mark.parametrize("custom", [False, True], ids=["default-home", "HERMES_HOME"])
def test_slot_marks_the_gateway_start_in_the_home_the_container_uses(tmp_path, custom):
    """Container start plans, reconciles and forgets the slot's marker in ``HERMES_HOME``; the slot
    must leave the marker in that same home, or a gateway it started comes back without
    HERMES_DASHBOARD. Its reading of the container's command uses that home too."""
    home = tmp_path / "elsewhere" if custom else tmp_path  # _slot_run maps /opt/data to tmp_path
    _rc, _finish_rc, calls, _err = _slot_run(tmp_path, status_rc=0, env={"HERMES_HOME": str(home)} if custom else None)
    assert [c.split(" start-gateway ")[1].split()[0] for c in calls if " start-gateway " in c] == [str(home)]
    assert [c.split()[-1] for c in calls if "container_boot" in c] == [str(home)]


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


def _helper_calls(calls, step):
    return [c for c in calls if c.startswith("py ") and f" {step} " in c + " "]


def _s6_calls(calls):
    return [c for c in calls if c.startswith(("s6-svstat ", "s6-svc "))]


def test_supervised_fallback_still_restarts_the_gateway_slot(tmp_path):
    """The slot the dashboard slot may restart: after the wait it drops the overlay, restarts
    ``gateway-default`` so the gateway lets go of the address, and waits for the port."""
    _rc, _finish_rc, calls, _err = _slot_run(tmp_path, status_rc=1, port_free_on=1)
    assert len(_helper_calls(calls, "start-gateway")) == 1 and len(_helper_calls(calls, "remove")) == 1
    assert [c.split()[:2] for c in _s6_calls(calls)] == [["s6-svstat", "-o"], ["s6-svc", "-r"]]
    assert any(c.startswith("dashboard ") for c in calls)


def test_foreground_gateway_that_serves_parks_the_slot_without_a_slot_start(tmp_path):
    """`gateway run --no-supervise` is the container's command, outside s6: it reads the overlay
    like a supervised gateway and serves the Webapp, and the slot starts no gateway slot beside it
    (so it leaves no slot-started marker either)."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=0, foreground=True)
    assert (rc, finish_rc) == (0, 125)
    assert not _helper_calls(calls, "start-gateway") and not _s6_calls(calls)
    assert not any(c.startswith("dashboard ") for c in calls)
    assert "[dashboard] Serving at " in err


def test_foreground_gateway_that_never_binds_falls_back_without_a_restart(tmp_path):
    """Not serving after the wait and nothing holds the address (the Webapp is unavailable in that
    gateway): the old dashboard takes it. There is no slot to restart and no port to wait for."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=1, foreground=True, port_free_on=1)
    assert (rc, finish_rc) == (0, 0)
    assert any(c.startswith("dashboard ") for c in calls)
    assert not _s6_calls(calls) and not _helper_calls(calls, "start-gateway")
    assert len(_helper_calls(calls, "port-free")) == 1 and len(_helper_calls(calls, "remove")) == 1
    assert calls.count("webapp --status") == 30
    assert "starting `hermes dashboard` as before" in err
    assert (tmp_path / "serve").read_text() == "dashboard\n"


def test_foreground_gateway_that_holds_the_address_is_waited_for(tmp_path):
    """The foreground gateway bound the address and still answers 503 after the wait (a slow
    start): `hermes dashboard` could not bind it and the slot cannot restart the container's
    command, so it starts nothing, keeps the overlay, says so once per wait, and parks when the
    Webapp serves."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=0, foreground=True, answers=75, port_free_on=0)
    assert (rc, finish_rc) == (0, 125)
    assert not any(c.startswith("dashboard ") for c in calls)
    assert not _helper_calls(calls, "remove") and not _s6_calls(calls)
    assert (tmp_path / "serve").read_text() == "webapp\n"
    assert calls.count("webapp --status") == 75 and len(_helper_calls(calls, "port-free")) == 2
    assert err.count("still waiting") == 2  # one line per 30-check wait, not per check
    assert "the container's command" in err and "[dashboard] Serving at " in err


def test_foreground_gateway_that_lets_go_of_the_address_falls_back(tmp_path):
    """Held after the first wait, free after the second (the Webapp listener went away): the old
    dashboard starts then, as when nothing ever held the address."""
    rc, finish_rc, calls, err = _slot_run(tmp_path, status_rc=0, foreground=True, answers=False, port_free_on=2)
    assert (rc, finish_rc) == (0, 0)
    assert any(c.startswith("dashboard ") for c in calls)
    assert calls.count("webapp --status") == 60 and len(_helper_calls(calls, "port-free")) == 2
    assert err.count("still waiting") == 1 and "starting `hermes dashboard` as before" in err
    assert len(_helper_calls(calls, "remove")) == 1 and not _s6_calls(calls)
    assert (tmp_path / "serve").read_text() == "dashboard\n"


@pytest.mark.parametrize("apply_rc", [0, 1], ids=["recorded", "decision-not-recorded"])
def test_setup_takes_the_overlay_back_when_apply_fails(tmp_path, apply_rc):
    """Container start (dashboard-webapp-setup.sh) with a stand-in helper: when ``apply`` fails, the
    slot will find no ``webapp`` decision and start `hermes dashboard`, so setup removes the overlay
    the gateway would otherwise read for the same address, and says so."""
    if shutil.which("sh") is None:
        pytest.skip("requires a POSIX sh to exercise the shipped setup script")
    bins, trace = tmp_path / "bin", tmp_path / "trace"
    bins.mkdir()
    for name, body in {"id": "echo 10000",
                       "py": 'for step; do case "$step" in forget|remove|plan|apply) break;; esac; done; '
                             'echo "$step" >> "$TRACE"; [ "$step" != apply ] || exit "$APPLY_RC"'}.items():
        (bins / name).write_text("#!/bin/sh\n" + body + "\n")
        (bins / name).chmod(0o755)
    text = (REPO / "docker" / "dashboard-webapp-setup.sh").read_text().replace(
        "/opt/hermes/.venv/bin/python", str(bins / "py")).replace(
        "/run/hermes-dashboard/serve", str(tmp_path / "serve")).replace("cd /opt/hermes &&", f"cd {tmp_path} &&")
    ran = subprocess.run(["sh", "-c", text], capture_output=True, text=True, timeout=30, check=False, env={
        "PATH": f"{bins}:/usr/bin:/bin", "TRACE": str(trace), "HERMES_DASHBOARD": "1", "APPLY_RC": str(apply_rc)})
    assert ran.returncode == 0, ran.stderr
    steps = trace.read_text().split()
    assert steps[:4] == ["forget", "remove", "plan", "apply"]
    assert steps[4:] == (["remove"] if apply_rc else [])
    assert ("starting `hermes dashboard` as before" in ran.stderr) is bool(apply_rc)


def _setup_run(tmp_path, env: dict, overlay_text: str | None = None):
    """dashboard-webapp-setup.sh with a stand-in helper that records each step it is asked for and, on
    ``remove``, deletes the stand-in overlay. Returns (result, steps, overlay path, decision path)."""
    if shutil.which("sh") is None:
        pytest.skip("requires a POSIX sh to exercise the shipped setup script")
    bins, trace = tmp_path / "bin", tmp_path / "trace"
    overlay, decision = tmp_path / "etc-hermes" / "config.yaml", tmp_path / "serve"
    bins.mkdir()
    overlay.parent.mkdir()
    if overlay_text is not None:
        overlay.write_text(overlay_text)
    decision.write_text("left-by-someone\n")
    for name, body in {"id": "echo 10000",
                       "py": 'for step; do case "$step" in forget|remove|plan|apply) break;; esac; done; '
                             'echo "$step" >> "$TRACE"; [ "$step" != remove ] || rm -f "$OVERLAY_FILE"'}.items():
        (bins / name).write_text("#!/bin/sh\n" + body + "\n")
        (bins / name).chmod(0o755)
    text = (REPO / "docker" / "dashboard-webapp-setup.sh").read_text().replace(
        "/opt/hermes/.venv/bin/python", str(bins / "py")).replace(
        "/run/hermes-dashboard/serve", str(decision)).replace("cd /opt/hermes &&", f"cd {tmp_path} &&")
    ran = subprocess.run(["sh", "-c", text], capture_output=True, text=True, timeout=30, check=False, env={
        "PATH": f"{bins}:/usr/bin:/bin", "TRACE": str(trace), "OVERLAY_FILE": str(overlay), **env})
    return ran, (trace.read_text().split() if trace.exists() else []), overlay, decision


@pytest.mark.parametrize("stamp", ["nous_cloud", " NOUS_CLOUD ", "Nous_Cloud\t"], ids=["exact", "spaced-upper", "mixed"])
@pytest.mark.parametrize("dashboard", ["1", ""], ids=["dashboard-on", "dashboard-off"])
def test_setup_leaves_an_agent_run_by_hermes_cloud_as_it_is(tmp_path, stamp, dashboard):
    """The Cloud Portal stamps the agents it runs with HERMES_HOSTING=nous_cloud and talks to the
    `hermes dashboard` process in each. For those, container start does what the image did before the
    Webapp took the dashboard's address: no helper step runs, no decision is recorded or removed, and a
    managed configuration in /etc/hermes (the Portal's own, or anyone's) is not touched."""
    foreign = "model:\n  default: from-the-portal\n"
    ran, steps, overlay, decision = _setup_run(
        tmp_path, {"HERMES_HOSTING": stamp, "HERMES_DASHBOARD": dashboard}, overlay_text=foreign)
    assert (ran.returncode, steps) == (0, [])
    assert overlay.read_text() == foreign and decision.read_text() == "left-by-someone\n"
    said = "HERMES_HOSTING=nous_cloud: this agent is run by Hermes Cloud, so `hermes dashboard` starts as before."
    assert ran.stderr == (f"[dashboard] {said}\n" if dashboard else "")
    assert ran.stdout == ""


@pytest.mark.parametrize("hosting", [None, "", "self_hosted", "nous_cloud_2", "nous cloud"],
                         ids=["unset", "empty", "self-hosted", "longer", "inner-space"])
def test_setup_plans_the_webapp_for_every_other_hosting(tmp_path, hosting):
    """Only the exact stamp (trimmed, any case) is Hermes Cloud; everything else plans as before."""
    env = {"HERMES_DASHBOARD": "1", **({} if hosting is None else {"HERMES_HOSTING": hosting})}
    ran, steps, _overlay, decision = _setup_run(tmp_path, env)
    assert (ran.returncode, steps) == (0, ["forget", "remove", "plan", "apply"])
    assert "Hermes Cloud" not in ran.stderr and not decision.exists()  # the stand-in apply records nothing


def test_slot_of_an_agent_run_by_hermes_cloud_starts_the_dashboard(tmp_path):
    """With no decision recorded, the slot goes straight to `hermes dashboard` (no helper step, no s6
    call), and a dashboard that exits is restarted, whatever its exit code but 78."""
    (tmp_path / "bin").mkdir()
    for name, body in {"id": "echo 10000", "py": 'echo "py $*" >> "$TRACE"',
                       "hermes": 'echo "$*" >> "$TRACE"'}.items():
        (tmp_path / "bin" / name).write_text("#!/bin/sh\n" + body + "\n")
        (tmp_path / "bin" / name).chmod(0o755)
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "TRACE": str(tmp_path / "trace"), "HOME": str(tmp_path),
           "HERMES_DASHBOARD": "1", "HERMES_HOSTING": "nous_cloud"}

    def run(name, *args):
        text = (FINISH.parent / name).read_text().replace("/opt/data", str(tmp_path)).replace(
            "/run/hermes-dashboard/serve", str(tmp_path / "serve")).replace(
            "/opt/hermes/.venv/bin/python", str(tmp_path / "bin" / "py"))
        return subprocess.run(["sh", "-c", text, name, *args], env=env, capture_output=True, text=True,
                              timeout=30, check=False)
    ran = run("run")
    assert (ran.returncode, ran.stderr) == (0, "")
    assert (tmp_path / "trace").read_text().splitlines() == [
        "dashboard --host 0.0.0.0 --port 9119 --no-open --external-supervisor"]
    assert [run("finish", code, "0").returncode for code in ("0", "1", "256", "78")] == [0, 0, 0, 125]
