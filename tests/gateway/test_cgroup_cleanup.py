"""Tests for the systemd ExecStopPost cgroup reaper (issue #37454)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gateway import cgroup_cleanup


class TestOwnCgroupPath:
    def test_parses_v2_cgroup_path(self, tmp_path, monkeypatch):
        proc_self = tmp_path / "cgroup"
        proc_self.write_text("0::/user.slice/user-1000.slice/hermes-gateway.service\n")
        monkeypatch.setattr(
            cgroup_cleanup,
            "Path",
            lambda p: proc_self if p == "/proc/self/cgroup" else Path(p),
        )

        assert cgroup_cleanup._own_cgroup_path() == "/user.slice/user-1000.slice/hermes-gateway.service"


class TestReapCgroup:
    def test_noop_when_procs_file_missing(self, tmp_path, monkeypatch):
        cgroup_path = "/missing.slice/hermes-gateway.service"
        monkeypatch.setattr(
            cgroup_cleanup,
            "Path",
            lambda p: tmp_path / "does-not-exist" if "cgroup.procs" in p else Path(p),
        )

        def _explode(*_a, **_kw):
            pytest.fail("os.kill must not be called when cgroup.procs is unreadable")

        monkeypatch.setattr(cgroup_cleanup.os, "kill", _explode)
        assert cgroup_cleanup.reap_cgroup(cgroup_path) == 0


class TestMain:
    def test_main_refuses_when_pid1_parent_is_not_systemd(self, tmp_path, monkeypatch):
        # Regression: a container where the gateway itself is PID 1 (or init
        # is tini/launchd) must NOT be authorized by "ppid == 1". PID 1 has to
        # present as systemd in /proc/1/comm like any other parent.
        comm = tmp_path / "comm"
        comm.write_text("tini\n")
        monkeypatch.setattr(cgroup_cleanup.os, "getppid", lambda: 1)
        monkeypatch.setattr(
            cgroup_cleanup,
            "Path",
            lambda p: comm if p == "/proc/1/comm" else Path(p),
        )

        def _explode(*_a, **_kw):
            pytest.fail("os.kill must not be called for a non-systemd PID 1 parent")

        monkeypatch.setattr(cgroup_cleanup.os, "kill", _explode)
        assert cgroup_cleanup.main() == 1

    def _turn_reaper(self, monkeypatch, reaped, unit=("apollo-gateway.service", "hermes-gateways.slice")):
        calls = []
        monkeypatch.setattr(cgroup_cleanup, "_parent_is_systemd", lambda: True)
        monkeypatch.setattr(cgroup_cleanup, "reap_cgroup", lambda: reaped)
        monkeypatch.setattr(cgroup_cleanup, "own_user_unit", lambda: unit)
        monkeypatch.setattr(cgroup_cleanup.subprocess, "run", lambda argv, **kw: calls.append(argv))
        return calls

    @pytest.mark.parametrize("reaped", [0, 3])
    def test_main_reaps_this_units_turn_scopes_by_name_once_the_gateway_is_gone(self, monkeypatch, reaped):
        calls = self._turn_reaper(monkeypatch, reaped)
        assert cgroup_cleanup.main() == 0
        # Exactly eight ?: apollo-gateway's pattern can never match apollo-gateway-x's turns.
        assert calls == [["systemctl", "--user", "kill", "--signal=SIGKILL",
                          "hermes-worker-turn-apollo-gateway-????????.scope"]]

    def test_main_spares_turn_scopes_while_a_live_gateway_holds_the_cgroup(self, monkeypatch):
        # reap_cgroup() None == a live gateway is still in the unit: its turn scopes are its
        # in-flight turns and must never be SIGKILLed.
        calls = self._turn_reaper(monkeypatch, None)
        assert cgroup_cleanup.main() == 1
        assert calls == []

    def test_main_outside_a_user_unit_signals_no_scopes(self, monkeypatch):
        calls = self._turn_reaper(monkeypatch, 0, unit=None)
        assert cgroup_cleanup.main() == 0
        assert calls == []


class TestLiveGatewayGuard:
    @pytest.mark.parametrize("verb", ["run", "restart"])
    def test_reap_refuses_when_live_gateway_in_cgroup(self, monkeypatch, verb):
        # Regression: a live gateway PID still in cgroup.procs (gateway is PID 1
        # in a plain container, a targeted reap of a running service, or an
        # in-process `gateway restart` on a host without a service manager)
        # must abort the reap before any signal — even under a systemd parent —
        # and main() must report the refusal with a non-zero exit.
        import gateway.status

        cgroup_path = "/some.slice/some-gateway.service"
        gateway_cmdline = f"/opt/hermes/venv/bin/python -m hermes_cli.main gateway {verb}"
        monkeypatch.setattr(
            cgroup_cleanup, "_read_cgroup_pids", lambda _p: [777, os.getpid()]
        )
        monkeypatch.setattr(
            gateway.status,
            "_read_process_cmdline",
            lambda pid: gateway_cmdline if pid == 777 else None,
        )

        def _explode(*_a, **_kw):
            pytest.fail("os.kill must not signal a cgroup holding a live gateway")

        monkeypatch.setattr(cgroup_cleanup.os, "kill", _explode)
        assert cgroup_cleanup.reap_cgroup(cgroup_path) is None
        monkeypatch.setattr(cgroup_cleanup, "_parent_is_systemd", lambda: True)
        monkeypatch.setattr(cgroup_cleanup, "_own_cgroup_path", lambda: cgroup_path)
        assert cgroup_cleanup.main() == 1

        # Allow-path: once the gateway is gone, a non-gateway orphan in the
        # same cgroup must still be reaped — the guard must not destroy the
        # feature it secures.
        monkeypatch.setattr(
            gateway.status,
            "_read_process_cmdline",
            lambda pid: "bash -c adb forward tcp:8888 tcp:8889" if pid == 777 else None,
        )
        killed: list[int] = []
        monkeypatch.setattr(cgroup_cleanup.os, "kill", lambda pid, sig: killed.append(pid))
        assert cgroup_cleanup.reap_cgroup(cgroup_path) == 1
        assert killed == [777]

        # The kill set comes from a fresh cgroup.procs read taken after the
        # (slow) guard: a PID that exited meanwhile is not signalled (it may be
        # reused outside the cgroup) and an orphan spawned meanwhile is reaped.
        reads = iter([[777, os.getpid()], [888, os.getpid()]])
        monkeypatch.setattr(cgroup_cleanup, "_read_cgroup_pids", lambda _p: next(reads))
        killed.clear()
        assert cgroup_cleanup.reap_cgroup(cgroup_path) == 1
        assert killed == [888]


_LIVE_UNITS = [
    "hermes-gateway.service", "apollo-gateway.service", "athena-gateway.service",
    "athena2-gateway.service", "hermes-gateway-supp-ops.service",
    "hermes-nihongo-ale.service", "hermes-nihongo-jose.service", "gw@a.service",
]


def test_reap_kills_only_this_units_turn_scopes_with_one_glob(monkeypatch):
    calls = []
    monkeypatch.setattr(cgroup_cleanup.subprocess, "run", lambda argv, **_kw: calls.append(argv))
    cgroup_cleanup.reap_turn_scopes("hermes-gateway.service")
    assert calls == [["systemctl", "--user", "kill", "--signal=SIGKILL",
                      "hermes-worker-turn-hermes-gateway-????????.scope"]]


@pytest.mark.parametrize("owner", _LIVE_UNITS)
def test_a_units_reap_pattern_never_matches_another_units_turns(owner):
    from fnmatch import fnmatchcase

    pattern = f"hermes-worker-turn-{cgroup_cleanup.turn_scope_stem(owner)}-????????.scope"
    for other in _LIVE_UNITS:
        scope = f"hermes-worker-turn-{cgroup_cleanup.turn_scope_stem(other)}-0123abcd.scope"
        assert fnmatchcase(scope, pattern) is (other == owner), (owner, other)


@pytest.mark.parametrize("exc", [FileNotFoundError("systemctl"), __import__("subprocess").TimeoutExpired("systemctl", 10)])
def test_a_failed_reap_never_raises(monkeypatch, exc):
    # start_gateway calls this before the runtime starts: a failure must not abort startup.
    def boom(*_a, **_kw):
        raise exc
    monkeypatch.setattr(cgroup_cleanup.subprocess, "run", boom)
    cgroup_cleanup.reap_turn_scopes("hermes-gateway.service")
