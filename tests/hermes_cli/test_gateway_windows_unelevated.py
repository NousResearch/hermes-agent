"""An elevated detached Windows gateway moves to the desktop's normal token (#159572)."""

from __future__ import annotations

import json
import os
import sys

import pytest

from hermes_cli.gateway_windows_unelevated import (
    KEEP_ELEVATION_FLAG, ShellProcess, chose_elevation, combined_choice, elevation_choice, must_refuse_elevated_run,
    should_hand_to_shell)
from tests.waiting import wait_until


_KEPT = ["python", "-m", "hermes_cli.main", "gateway", "run", KEEP_ELEVATION_FLAG]
_PLAIN = ["python", "-m", "hermes_cli.main", "gateway", "run"]
_DETACHED = {"Hermes_Gateway_Detached": "1"}  # Windows environment names are case-insensitive


@pytest.mark.parametrize(("elevated", "argv", "environ", "expected"), [
    (True, _PLAIN, {}, True),            # foreground run (by hand or custom task, any stdin)
    (True, _KEPT, _DETACHED, True),      # detached replacement of a gateway that chose elevation
    (True, _PLAIN, _DETACHED, False),    # logon task / install / Desktop start: moves to normal
    (False, _KEPT, {}, False),           # a normal gateway is never promoted, flag or not
    (None, _PLAIN, {}, False),           # unreadable token
    (True, None, {}, False),             # not readable as a gateway command line
    (True, _PLAIN, None, False),         # unreadable environment: foreground unproven
    (True, _KEPT, None, True),           # ...unless the command line already carries the choice
])
def test_only_an_elevated_gateway_whose_starter_chose_it_keeps_elevation(elevated, argv, environ, expected):
    assert chose_elevation(elevated=elevated, argv=argv, environ=environ) is expected


@pytest.mark.parametrize(("requested", "shell", "refused"), [
    (False, None, True),                                # known normal, no desktop to move to: never promote
    (False, ShellProcess(10, 1, True, None), True),     # unreadable desktop token
    (False, ShellProcess(10, 1, False, True), True),    # another account's elevated desktop proves nothing
    (False, ShellProcess(10, 1, True, True), False),    # this user's desktop is elevated: every window is
    (None, None, False),                                # no restart decided: the gateway's own rule
    (True, None, False),                                # the replaced gateway chose elevation
])
def test_a_restart_decided_normal_never_runs_elevated(requested, shell, refused):
    assert must_refuse_elevated_run(requested, shell) is refused


@pytest.mark.parametrize(("elevated", "argv", "environ", "choice"), [
    (True, _PLAIN, {}, True),            # chose elevation: keep it
    (False, _PLAIN, _DETACHED, False),   # known standard: its replacement must not run elevated
    (False, _KEPT, {}, False),           # a flag on a standard token is no choice
    (True, _PLAIN, _DETACHED, None),     # elevated without choosing (logon, install, nothing filtered):
    (None, _PLAIN, {}, None),            # ...or unreadable: a fresh start's own rule, never "standard"
    (True, None, {}, None),
])
def test_a_live_gateways_elevation_choice_has_three_states(elevated, argv, environ, choice):
    assert elevation_choice(elevated=elevated, argv=argv, environ=environ) is choice


@pytest.mark.parametrize(("choices", "combined"), [
    ([True, True], True),        # every live gateway chose elevation
    ([True, False], False),      # a standard sibling is never promoted, whichever PID comes first
    ([False, True], False),
    ([True, None], None),        # one unknown: a fresh start's own rule
    ([None, False], False),
    ([], None),
])
def test_replacing_several_live_gateways_never_follows_whichever_pid_comes_first(choices, combined):
    assert combined_choice(choices) is combined


def test_a_standard_gateways_replacement_never_runs_elevated_when_it_cannot_hand_off(monkeypatch):
    """The detached replacement of a standard gateway (``STANDARD_ONLY_ENV``), spawned by an
    elevated restart or update, refuses to run when no desktop token can take it, and the marker
    never outlives its boot. A fresh detached start in the same spot still runs as it is."""
    import contextlib
    import io
    from types import SimpleNamespace

    import gateway.runtime_bootstrap_windows as bootstrap
    import hermes_dir_acl
    from hermes_cli import gateway_windows_unelevated as unelevated

    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(unelevated, "sys", SimpleNamespace(platform="win32", orig_argv=["python", *_PLAIN[1:]],
                                                           executable="python", stderr=io.StringIO(), exit=leave))
    monkeypatch.setattr(hermes_dir_acl, "process_elevation", lambda pid=None: True)
    monkeypatch.setattr(bootstrap, "_session_of", lambda pid: 1, raising=False)
    monkeypatch.setattr(unelevated, "desktop_shell", lambda: contextlib.nullcontext(None))  # no Explorer to move to
    diag = []
    monkeypatch.setenv("HERMES_GATEWAY_DETACHED", "1")
    monkeypatch.setenv(unelevated.STANDARD_ONLY_ENV, "1")
    with pytest.raises(SystemExit) as refused:
        unelevated.exit_if_handed_to_shell(lambda *a, **k: diag.append(k["outcome"]))
    assert refused.value.code == 1 and diag[-1].startswith("refused")
    assert unelevated.STANDARD_ONLY_ENV not in os.environ  # popped at boot: never inherited

    unelevated.exit_if_handed_to_shell(lambda *a, **k: diag.append(k["outcome"]))  # a fresh start
    assert diag[-1] == "runs elevated: no filtered desktop shell"

    def refuse_spawn(*args, **kwargs):
        raise OSError(5, "access denied")

    desktop = ShellProcess(10, 1, True, False, handle=7)  # a filtered desktop the relaunch cannot reach
    monkeypatch.setattr(unelevated, "desktop_shell", lambda: contextlib.nullcontext(desktop))
    monkeypatch.setattr(unelevated, "spawn_as_child_of", refuse_spawn)
    monkeypatch.setattr(unelevated, "_stdio_log", lambda: "gateway-stdio.log")
    monkeypatch.setenv(unelevated.STANDARD_ONLY_ENV, "1")
    with pytest.raises(SystemExit) as refused:
        unelevated.exit_if_handed_to_shell(lambda *a, **k: diag.append(k["outcome"]))
    assert refused.value.code == 1 and "relaunch failed" in diag[-1]


def test_an_update_hands_each_paused_gateways_choice_to_the_child_that_relaunches_it(monkeypatch):
    """The pause reads each gateway's choice while it runs; the completion child (a fresh process:
    an empty record) adopts the parent's stdin handoff; the relaunch and its readiness check then
    follow that choice for exactly those paused identities, once the gateways are gone: keep (the
    flag), standard only (the child's environment marker) or unspecified (neither). A recycled
    PID, another pause, or no resume in progress falls back to the live read."""
    from types import SimpleNamespace

    import hermes_dir_acl
    from hermes_cli import gateway_windows_unelevated as unelevated

    monkeypatch.setattr(unelevated, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(hermes_dir_acl, "process_elevation", lambda pid=None: True)  # an elevated updater
    monkeypatch.setattr(unelevated, "_choice_by_pause", {})
    pause = {"pause_id": "p1", "identities": {"101": "ct:1.000", "202": "ct:2.000", "303": "ct:3.000",
                                               "bad": None}}  # a malformed merged entry is skipped
    live = {101: True, 202: False, 303: None}  # read live, at pause time
    monkeypatch.setattr(unelevated, "target_elevation_choice", lambda pid: live.get(int(pid)))
    unelevated.remember_paused_elevation(pause)
    handoff = unelevated.paused_elevation_handoff(pause)

    monkeypatch.setattr(unelevated, "_choice_by_pause", {})  # the completion child starts empty...
    live.clear()  # ...and the gateways are gone
    unelevated.adopt_paused_elevation(handoff)
    run = ["python.exe", "-m", "hermes_cli.main", "gateway", "run"]
    marker = {unelevated.STANDARD_ONLY_ENV: "1"}
    with unelevated.resuming_paused_elevation(pause):
        assert (unelevated.replacement_argv(101, run), unelevated.replacement_env(101)) == ([*run, KEEP_ELEVATION_FLAG], {})
        assert (unelevated.replacement_argv(202, [*run, KEEP_ELEVATION_FLAG]), unelevated.replacement_env(202)) == (run, marker)
        assert (unelevated.replacement_argv(303, run), unelevated.replacement_env(303)) == (run, {})
    for other in ({"pause_id": "p1", "identities": {"101": "ct:9.000", "202": "ct:9.000"}},  # same PIDs, other processes
                  {"pause_id": "p2", "identities": pause["identities"]}):                  # another pause
        with unelevated.resuming_paused_elevation(other):
            assert [unelevated.replacement_argv(p, run) for p in (101, 202)] == [run, run]
            assert unelevated.replacement_env(202) == {}
    assert (unelevated.replacement_argv(101, run), unelevated.replacement_env(202)) == (run, {})  # no resume: live
    unelevated.adopt_paused_elevation("not json")  # a malformed handoff adds nothing
    assert unelevated.paused_elevation_handoff({"pause_id": "p2"}) == ""

    # A CLI restart's choice reaches its detached spawn the same way, and only inside the command.
    for choice, args, env in ((True, [KEEP_ELEVATION_FLAG], {}), (False, [], marker), (None, [], {})):
        with unelevated.keeping_elevation(choice):
            assert (unelevated.keep_elevation_args(), unelevated.standard_only_env()) == (args, env)
    assert (unelevated.keep_elevation_args(), unelevated.standard_only_env()) == ([], {})


def test_the_keep_flag_reaches_the_restart_and_the_respawned_run():
    """``/restart`` runs ``gateway restart --keep-elevation`` and the replacement runs ``gateway run
    --keep-elevation``: a parser that refused either would leave the gateway down after the stop."""
    import argparse

    from hermes_cli.subcommands import gateway as gateway_subcommands

    parser = argparse.ArgumentParser()
    gateway_subcommands.build_gateway_parser(parser.add_subparsers(dest="command"), cmd_gateway=lambda *_: None,
                                             cmd_proxy=lambda *_: None, cmd_gateway_enroll=lambda *_: None)
    for verb in ("restart", "run"):
        assert parser.parse_args(["gateway", verb, KEEP_ELEVATION_FLAG]).keep_elevation is True
        assert parser.parse_args(["gateway", verb]).keep_elevation is False


@pytest.mark.parametrize(("own_elevated", "shell", "expected"), [
    (True, ShellProcess(10, 1, True, False), True),     # filtered desktop of this user: move there
    (False, ShellProcess(10, 1, True, False), False),   # already unelevated
    (True, ShellProcess(10, 1, True, True), False),     # elevated desktop: every window attaches as is
    (True, ShellProcess(10, 1, True, None), False),     # unreadable shell token
    (True, ShellProcess(10, 1, False, False), False),   # another account's desktop: never its token
    (True, ShellProcess(10, 2, True, False), False),    # another session's desktop
    (True, ShellProcess(10, None, True, False), False),
    (True, None, False),                                # no desktop shell (session 0, before logon)
])
def test_only_this_users_filtered_desktop_in_this_session_takes_the_gateway(own_elevated, shell, expected):
    assert should_hand_to_shell(own_elevated=own_elevated, own_session=1, shell=shell) is expected


# The child reports atomically, then waits for the test to read its parent before it exits.
_REPORT = """
import json, os, sys
from hermes_dir_acl import process_elevation
from tests.waiting import wait_until
out, done = sys.argv[1], sys.argv[2]
print("stdout-159572", flush=True)
with open(out + ".tmp", "w", encoding="utf-8") as f:
    json.dump({"elevated": process_elevation(), "env": os.environ.get("PROBE_159572")}, f)
os.replace(out + ".tmp", out)
wait_until(lambda: os.path.exists(done), timeout=60, what="the test's release")
"""


@pytest.mark.platforms("windows")
def test_a_child_started_under_a_filtered_parent_runs_on_its_normal_token(tmp_path):
    """From this elevated process, a child of a filtered-token parent gets the parent's token, not
    ours, keeps the environment it was given (non-BMP text included) and writes to the stdio log."""
    import ctypes
    from ctypes import wintypes

    import psutil

    from hermes_cli.gateway_windows_unelevated import spawn_as_child_of
    from hermes_dir_acl import process_elevation
    from tests.e2e.core.windows_update._tokens import StandardUserProcess, hand_to_user

    if not process_elevation():
        pytest.skip("needs an elevated session (the Windows runner's)")
    hand_to_user(tmp_path)  # the filtered child writes its report here
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    parent = StandardUserProcess([sys.executable, "-c", "import threading; threading.Event().wait(120)"], cwd=tmp_path, env=env,
                                 log=tmp_path / "parent.log")
    out, done, log = tmp_path / "child.json", tmp_path / "done", tmp_path / "gateway-stdio.log"
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        process = kernel32.OpenProcess(0x1000 | 0x0080 | 0x0040, False, parent.pid)  # query, create, dup
        assert process, "harness: cannot open the filtered parent"
        pid = spawn_as_child_of(process, [sys.executable, "-c", _REPORT, str(out), str(done)], cwd=str(tmp_path),
                                env={**env, "PROBE_159572": "kept \U0001f41b"}, stdio_log=str(log))
        kernel32.CloseHandle(process)
        child = psutil.Process(pid)
        wait_until(out.exists, timeout=60, what="the child's report")
        assert child.ppid() == parent.pid
        assert json.loads(out.read_text(encoding="utf-8-sig")) == {"elevated": False, "env": "kept \U0001f41b"}
        done.touch()
        child.wait(60)
        assert "stdout-159572" in log.read_text(encoding="utf-8-sig", errors="replace")
    finally:
        done.touch()
        psutil.Process(parent.pid).kill()
