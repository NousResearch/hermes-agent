"""Regression for #108077: from Windows session 0, ``hermes update`` restarts the gateway through
its logon Scheduled Task.

A process the updater spawns inherits the updater's Windows session. Under an OpenSSH login that is
session 0, so both the restart watcher's ``gateway run --replace`` (a gateway that was running) and
the detached cold start (one that was down) left the gateway without the user's desktop. A task
registered with ``InteractiveToken`` is started by Task Scheduler in the signed-in user's session.

The contract: the task route applies only in session 0 with an ``InteractiveToken`` task, and it
counts only once a gateway other than the replaced one is ready. Every other outcome falls through
to the start the path already had, so the route can add a better start and never remove one.

Task Scheduler is never touched: the session id, the task export, task discovery, the task start
and the readiness poll are replaced at their seams.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway as gateway_mod
from hermes_cli import gateway_runtime_service
from hermes_cli import gateway_windows
from hermes_cli import main as cli_main
from hermes_cli import main_install_repair
from hermes_cli import profiles as profiles_mod
from hermes_cli import update_cmd
from hermes_cli import update_cmd_windows
from hermes_cli.gateway_runtime_service import ExistingService, RuntimeStartError

OLD_PID, NEW_PID, SPAWNED_PID = 111, 222, 4242

_LOGON_TYPE = "<LogonType>InteractiveToken</LogonType>"
# The task this install registers, the S4U principal elevated installs registered before #152218,
# and an export without the element.
INTERACTIVE_TASK = gateway_windows._build_scheduled_task_xml(
    "Hermes_Gateway", Path("C:/hermes/gateway-service/Hermes_Gateway.vbs"), "HOST\\user")
S4U_TASK = INTERACTIVE_TASK.replace(_LOGON_TYPE, "<LogonType>S4U</LogonType>")
NO_LOGON_TYPE_TASK = INTERACTIVE_TASK.replace(_LOGON_TYPE, "")


# ── The decision, on injected probes ────────────────────────────────────────────────────────────

class Probes:
    """The three injected probes; ``asked`` is the order they were called in. *xml* and *start*
    may be an exception to raise; *live* is what the readiness poll sees before filtering."""

    def __init__(self, xml, start, live):
        self.xml, self.start, self.live = xml, start, live
        self.asked: list[str] = []

    def _answer(self, name: str, value):
        self.asked.append(name)
        if isinstance(value, Exception):
            raise value
        return value

    def read_task_xml(self):
        return self._answer("query", self.xml)

    def start_task(self):
        return self._answer("start", self.start)

    def wait_ready(self, pid_filter):
        self.asked.append("wait")
        return list(pid_filter(self.live)) if pid_filter else list(self.live)


BOTH_LIVE = [OLD_PID, NEW_PID]
ALL_PROBES = ["query", "start", "wait"]

# (session id, task export, task start, live gateways, ready PIDs, probes asked)
DECISIONS = {
    "session 0, InteractiveToken task": (0, INTERACTIVE_TASK, True, BOTH_LIVE, [NEW_PID], ALL_PROBES),
    "desktop session": (1, INTERACTIVE_TASK, True, BOTH_LIVE, [], []),
    "session unreadable, or not Windows": (None, INTERACTIVE_TASK, True, BOTH_LIVE, [], []),
    "no task registered": (0, None, True, BOTH_LIVE, [], ["query"]),
    "task query raises": (0, OSError("schtasks"), True, BOTH_LIVE, [], ["query"]),
    "S4U task": (0, S4U_TASK, True, BOTH_LIVE, [], ["query"]),
    "export omits LogonType": (0, NO_LOGON_TYPE_TASK, True, BOTH_LIVE, [], ["query"]),
    "unparseable export": (0, "<Task", True, BOTH_LIVE, [], ["query"]),
    "no startable task": (0, INTERACTIVE_TASK, False, BOTH_LIVE, [], ["query", "start"]),
    "task start refused": (0, INTERACTIVE_TASK, RuntimeStartError("service_start_failed"), BOTH_LIVE, [],
                           ["query", "start"]),
    "task start times out": (0, INTERACTIVE_TASK, TimeoutError(), BOTH_LIVE, [], ["query", "start"]),
    "nothing becomes ready": (0, INTERACTIVE_TASK, True, [], [], ALL_PROBES),
    "only the replaced gateway is live": (0, INTERACTIVE_TASK, True, [OLD_PID], [], ALL_PROBES),
}


@pytest.mark.parametrize("session_id, xml, start, live, ready, asked", list(DECISIONS.values()), ids=list(DECISIONS))
def test_logon_task_start_decision(session_id, xml, start, live, ready, asked):
    probes = Probes(xml, start, live)

    result = update_cmd_windows._logon_task_start(
        session_id=session_id, read_task_xml=probes.read_task_xml, start_task=probes.start_task,
        wait_ready=probes.wait_ready, old_pid=OLD_PID)

    assert result == ready
    assert probes.asked == asked


def test_a_cold_start_has_no_gateway_to_exclude():
    probes = Probes(INTERACTIVE_TASK, True, [NEW_PID])

    assert update_cmd_windows._logon_task_start(
        session_id=0, read_task_xml=probes.read_task_xml, start_task=probes.start_task,
        wait_ready=probes.wait_ready) == [NEW_PID]


# ── The start sites, with the host replaced at the seams ────────────────────────────────────────

TASK_NAME = "Hermes_Gateway_work"
TASK = ExistingService("windows", ("schtasks.exe", "/Run", "/TN", TASK_NAME))


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A session-0 host whose gateway task is registered and startable. ``live`` is the gateways the
    readiness poll sees: starting the task adds ``task_starts``, a detached spawn adds its own PID.
    The lists record what was asked of the host."""
    state = SimpleNamespace(
        session=0, xml=INTERACTIVE_TASK, service=TASK, start_error=None, live=[OLD_PID], task_starts=[NEW_PID],
        queried=[], started=[], waited_homes=[], watchers=[], replays=[], spawned=[], profiles=tmp_path)

    def discover(home, *, deadline):
        if isinstance(state.service, Exception):
            raise state.service
        return state.service

    def start(service, *, deadline):
        state.started.append(service.start_argv)
        if state.start_error:
            raise state.start_error
        state.live.extend(state.task_starts)

    def wait_ready(*_args, home=None, pid_filter=None, **_kwargs):
        state.waited_homes.append(home)
        return list(pid_filter(state.live)) if pid_filter else list(state.live)

    def spawn_detached(home=None):
        state.spawned.append(home)
        state.live.append(SPAWNED_PID)
        return SPAWNED_PID

    monkeypatch.setattr("hermes_platform.host.windows_session_id", lambda: state.session)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda name: state.queried.append(name) or state.xml)
    monkeypatch.setattr(gateway_runtime_service, "_windows_task_name", lambda home: TASK_NAME)
    monkeypatch.setattr(gateway_runtime_service, "discover_existing_gateway_service", discover)
    monkeypatch.setattr(gateway_runtime_service, "start_existing_gateway_service", start)
    monkeypatch.setattr(gateway_windows, "_wait_for_gateway_ready", wait_ready)
    monkeypatch.setattr(gateway_windows, "_spawn_detached", spawn_detached)
    monkeypatch.setattr(gateway_mod, "launch_detached_profile_gateway_restart",
                        lambda profile, old_pid: state.watchers.append((profile, old_pid)) or True)
    monkeypatch.setattr(gateway_mod, "launch_detached_gateway_restart_by_cmdline",
                        lambda old_pid, argv, home=None: state.replays.append((old_pid, argv)) or True)
    monkeypatch.setattr(profiles_mod, "get_profile_dir", lambda name: tmp_path / name)
    return state


# What makes the task route yield nothing, as changes to the session-0 host above.
FALLBACKS = {
    "desktop session": {"session": 1},
    "session unreadable, or not Windows": {"session": None},
    "no task registered": {"xml": None},
    "S4U task": {"xml": S4U_TASK},
    "unparseable export": {"xml": "<Task"},
    "task of another account": {"service": RuntimeStartError("service_account_mismatch")},
    "disabled task": {"service": RuntimeStartError("service_disabled")},
    "task that is not run on demand": {"service": None},
    "task start refused": {"start_error": RuntimeStartError("service_start_failed")},
    "task starts, nothing new becomes ready": {"task_starts": []},
}
fallbacks = pytest.mark.parametrize("change", list(FALLBACKS.values()), ids=list(FALLBACKS))


def test_paused_profile_is_restarted_through_its_task_and_no_watcher_is_armed(host, capsys):
    launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({"work": OLD_PID}, [])

    assert (launched, launched_unmapped) == ({"work": OLD_PID}, [])
    assert host.watchers == []
    assert host.queried == [TASK_NAME]
    assert host.started == [TASK.start_argv]
    assert host.waited_homes == [host.profiles / "work"]
    assert f"Scheduled Task {TASK_NAME}" in capsys.readouterr().out


@fallbacks
def test_paused_profile_still_gets_the_watcher_when_the_task_yields_nothing(host, change, capsys):
    vars(host).update(change)

    launched, _unmapped = update_cmd_windows._relaunch_paused_gateways({"work": OLD_PID}, [])

    assert launched == {"work": OLD_PID}
    assert host.watchers == [("work", OLD_PID)]
    assert "Scheduled Task" not in capsys.readouterr().out


@pytest.mark.parametrize("session", [1, None], ids=["desktop session", "session unreadable"])
def test_outside_session_0_the_task_is_never_queried_or_started(host, session):
    host.session = session

    update_cmd_windows._relaunch_paused_gateways({"work": OLD_PID}, [])

    assert (host.queried, host.started, host.waited_homes) == ([], [], [])


def test_unmapped_replay_keeps_the_watcher_in_session_0(host):
    entry = {"pid": OLD_PID, "argv": ["python", "-m", "hermes_cli.main", "gateway", "run"], "home": "C:/hermes"}

    launched, launched_unmapped = update_cmd_windows._relaunch_paused_gateways({}, [entry])

    assert (launched, launched_unmapped) == ({}, [entry])
    assert host.replays == [(OLD_PID, entry["argv"])]
    assert host.started == []


@pytest.fixture
def down_host(host, monkeypatch):
    """The same host with no gateway running, on the active-profile cold-start path."""
    host.live = []
    monkeypatch.setattr(cli_main, "_is_windows", lambda: True)
    monkeypatch.setattr(main_install_repair, "_is_windows", lambda: True)
    monkeypatch.setattr(update_cmd, "_desktop_owns_gateway_lifecycle", lambda: False)
    monkeypatch.setattr(gateway_mod, "find_gateway_pids", lambda **_kwargs: [])
    monkeypatch.setattr(gateway_windows, "_write_start_attestation", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gateway_windows, "_consume_start_attestation", lambda *_args, **_kwargs: None)
    return host


def test_cold_start_goes_through_the_task_instead_of_the_detached_spawn(down_host, capsys):
    assert update_cmd_windows._cold_start_windows_gateway_after_update({"attested_generation": None})

    assert down_host.spawned == []
    assert down_host.started == [TASK.start_argv]
    out = capsys.readouterr().out
    assert f"Scheduled Task {TASK_NAME}" in out
    assert f"✓ Gateway started via cold-start after update (PID: {NEW_PID})" in out


@fallbacks
def test_cold_start_keeps_the_detached_spawn_when_the_task_yields_nothing(down_host, change, capsys):
    vars(down_host).update(change)

    assert update_cmd_windows._cold_start_windows_gateway_after_update({"attested_generation": None})

    assert down_host.spawned == [None]
    assert f"(PID: {SPAWNED_PID})" in capsys.readouterr().out


def test_attested_profile_cold_start_goes_through_its_task(down_host, monkeypatch):
    monkeypatch.setattr(gateway_windows, "_live_gateway_pids", lambda **_kwargs: [])
    token = {"cold_start_profiles": {"work": "generation-1"}}

    update_cmd_windows._cold_start_attested_profiles(token)

    assert down_host.spawned == []
    assert down_host.started == [TASK.start_argv]
    assert "cold_start_profiles" not in token


@fallbacks
def test_attested_profile_cold_start_keeps_the_detached_spawn(down_host, change, monkeypatch):
    monkeypatch.setattr(gateway_windows, "_live_gateway_pids", lambda **_kwargs: [])
    vars(down_host).update(change)
    token = {"cold_start_profiles": {"work": "generation-1"}}

    update_cmd_windows._cold_start_attested_profiles(token)

    assert down_host.spawned == [down_host.profiles / "work"]
    assert "cold_start_profiles" not in token
