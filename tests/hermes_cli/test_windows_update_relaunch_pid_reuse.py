"""Windows post-update gateway relaunch: which old PIDs the restart watcher may skip waiting for.

After the update stopped a gateway, the watcher's wait on its PID only delays the relaunch: on Windows
the watcher cannot read a start time, so a bystander that inherited the PID held it for the whole
deadline. The bypass is per entry and decided by the pause record's identity — only a proven-gone
gateway skips the wait; a live identity (a stop that did not take) or none recorded keeps it, so a
survivor is never respawned over.
"""

import os
import subprocess
import sys

import pytest


def _exited_gateway():
    """A process that ran and is gone: its ``(pid, ct)`` is a proven-dead identity."""
    from hermes_cli import update_pause_record as record

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    ct = record.identity(proc.pid)["ct"]
    proc.wait(timeout=30)
    return proc.pid, ct


@pytest.fixture
def recorded_launches(monkeypatch):
    """Capture every relaunch the resume would spawn, for profiles and unmapped entries alike."""
    from hermes_cli import gateway

    calls: list[tuple[str, tuple, dict]] = []
    monkeypatch.setattr(gateway, "launch_detached_profile_gateway_restart",
                        lambda *args, **kwargs: calls.append(("profile", args, kwargs)) or True)
    monkeypatch.setattr(gateway, "launch_detached_gateway_restart_by_cmdline",
                        lambda *args, **kwargs: calls.append(("unmapped", args, kwargs)) or True)
    return calls


def test_only_a_proven_gone_gateway_skips_the_wait(monkeypatch, recorded_launches):
    from hermes_cli import update_cmd_windows as update_windows
    from hermes_cli import update_pause_record as record

    gone, gone_ct = _exited_gateway()
    live = os.getpid()  # a stop that did not take: its identity is still live
    identities = {str(gone): gone_ct, str(live): record.identity(live)["ct"], "777": None}
    profiles = {"gone": gone, "live": live, "unreadable": 777, "unrecorded": 555}
    unmapped = [{"pid": gone, "argv": ["python", "gateway"], "host": False},
                {"pid": live, "argv": ["python", "gateway"], "host": False}]

    launched, launched_unmapped = update_windows._relaunch_paused_gateways(profiles, unmapped, identities)

    # Profiles relaunch in sorted order; every entry is launched either way.
    assert launched == {name: pid for name, pid in sorted(profiles.items())}
    assert launched_unmapped == unmapped
    assert [kwargs["wait_for_exit"] for kind, args, kwargs in recorded_launches if kind == "profile"] == [
        False, True, True, True]  # gone, live, unreadable, unrecorded (sorted by profile name)
    by_pid = [kwargs["wait_for_exit"] for kind, args, kwargs in recorded_launches if kind == "unmapped"]
    assert [args[0] for kind, args, kwargs in recorded_launches if kind == "unmapped"] == [gone, live]
    assert by_pid == [False, True]


def test_relaunch_without_identities_keeps_every_wait(recorded_launches):
    """A token from before identities were recorded (``identities`` absent) is never read as gone."""
    from hermes_cli import update_cmd_windows as update_windows

    launched, launched_unmapped = update_windows._relaunch_paused_gateways(
        {"default": 1234}, [{"pid": 5678, "argv": ["python", "gateway"]}], None)
    assert launched == {"default": 1234} and len(launched_unmapped) == 1
    assert [kwargs["wait_for_exit"] for _kind, _args, kwargs in recorded_launches] == [True, True]


def test_pending_relaunch_pids_follow_the_same_decision():
    """The verify budget's "still waiting" set excludes a PID whose paused identity is proven gone:
    the watcher for it was armed without the wait, so the PID alive now is a bystander's."""
    from hermes_cli import update_pause_record as record
    from hermes_cli.update_cmd_windows import _pending_relaunch_pids, _relaunch_verify_timeout_s

    gone, gone_ct = _exited_gateway()
    live = os.getpid()
    identities = {str(gone): gone_ct, str(live): record.identity(live)["ct"]}
    profiles = {"gone": gone, "live": live}
    unmapped = [{"pid": gone, "argv": ["python", "gateway"]}, {"pid": 4242, "argv": ["python", "gateway"]}]
    alive = {gone, live, 4242}  # every old PID "exists" (pid_exists injected)

    assert _pending_relaunch_pids(profiles, unmapped, alive.__contains__, identities) == sorted([live, 4242])
    # No identities: unchanged behaviour, every live old PID is pending.
    assert _pending_relaunch_pids(profiles, unmapped, alive.__contains__) == sorted(alive)
    # Only the gone gateway's PID is alive: nothing waits, the budget is the settled one.
    assert _relaunch_verify_timeout_s({"gone": gone}, [unmapped[0]], {gone}.__contains__, identities) < 60
    assert _relaunch_verify_timeout_s({"live": live}, [], {live}.__contains__, identities) > 120
