"""Profile dashboards (see ``test_profile_dashboards``): a retirement interrupted at any point of its journal is
finished by the next ``--apply``; a restore that failed is tried again by the next ``--restore``; the sign-in
comparison reads each process's own environment and the owner home's own gateway service; the guards the
primary has (its own unit's cgroup, a parked LaunchAgent, a background restore) cover the profile dashboards."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli.gateway_migrate_backends import BackendItem
from hermes_cli.gateway_migrate_backends_host import DETACHED_UNIT_PREFIX, SystemHost
from tests.hermes_cli.gateway_migrate_backends_apply.test_profile_dashboards import (
    _SAME_ENV, ProfilesHost, _apply, _b2, _served_profile, _work_home,
)
from tests.hermes_cli.test_gateway_migrate_backends_apply import Killed, _args, _plan

_WORK = "hermes-dashboard-work.service"


# --------------------------------------------------------------------------- an interrupted retirement resumes


def _kill_in(host, monkeypatch, point):
    """The run dies at *point* of the work dashboard's retirement (each one a journal save apart)."""
    if point == "before_stop":  # state "stopping" saved, nothing called yet
        real = engine._changed_since_check

        def changed(h, rec):
            if rec.get("unit") == _WORK:
                raise Killed()
            return real(h, rec)
        monkeypatch.setattr(engine, "_changed_since_check", changed)
        return
    method, after = {"in_stop": ("old_stop", False), "after_stop": ("old_stop", True),
                     "after_disable": ("old_disable", True), "before_dropin": ("write_old_unit_dropin", False),
                     "in_check": ("gateway_serves_profile", False)}[point]
    real = getattr(host, method)

    def dying(*args):
        if method == "gateway_serves_profile":
            hit = True
        elif method == "write_old_unit_dropin":
            hit = _WORK in args[0]
        else:
            hit = args[0].get("unit") == _WORK
        if hit and not after:
            raise Killed()
        out = real(*args)
        if hit:
            raise Killed()
        return out
    monkeypatch.setattr(host, method, dying)


@pytest.mark.parametrize("point", ["before_stop", "in_stop", "after_stop", "after_disable", "before_dropin",
                                   "in_check"])
def test_a_retirement_interrupted_at_each_journal_point_is_finished_by_the_next_apply(home, capsys, monkeypatch,
                                                                                    point):
    host = _b2(home)
    work = host.others[_WORK]
    with monkeypatch.context() as mp:
        _kill_in(host, mp, point)
        with pytest.raises(Killed):
            engine.cmd_apply(host, _args())
    m = engine.read_manifest(home)
    assert m["state"] == "done" and m["secondaries"][0]["state"] == "stopping"
    assert "not finished" in engine.status_payload(host)["message"]
    capsys.readouterr()

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK, out
    assert "already migrated" not in out.lower()
    assert work["active"] is False and work["enabled"] is False
    entry = engine.read_manifest(home)["secondaries"][0]
    assert entry["state"] == "retired" and Path(entry["dropin"]).is_file()
    assert host.calls.count(f"stop:{_WORK}") == 1  # a stop that took effect is not made again
    assert host.calls.count("gateway_start") == 1  # the verified primary was not touched again

    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert work["active"] and work["enabled"] and not Path(entry["dropin"]).exists()


def test_a_resumed_stop_still_waits_for_a_running_turn(home, capsys, monkeypatch):
    host = _b2(home)
    work = host.others[_WORK]
    with monkeypatch.context() as mp:
        _kill_in(host, mp, "in_stop")
        with pytest.raises(Killed):
            engine.cmd_apply(host, _args())
    host.running_turns = lambda pid, start: int(pid == work["pid"])

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK and work["active"] and work["enabled"]
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "left_running"
    assert "turn(s) are running" in out


