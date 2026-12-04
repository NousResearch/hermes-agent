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
    _SAME_ENV, ProfilesHost, _apply, _b1, _b2, _killed_after, _served_profile, _work_home,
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


@pytest.mark.parametrize("point", ["after_stop", "after_disable"])
def test_a_unit_started_again_after_an_interrupted_stop_is_not_touched(home, capsys, monkeypatch, point):
    host = _b2(home)
    work = host.others[_WORK]
    with monkeypatch.context() as mp:
        _kill_in(host, mp, point)
        with pytest.raises(Killed):
            engine.cmd_apply(host, _args())
    work.update(active=True, pid=work["pid"] + 1)  # someone started the unit again: another process
    calls = len(host.calls)

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK, out
    assert host.calls[calls:] == [] and work["active"]
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "not_touched"
    assert "was left running" in out and "started again" in out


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


# --------------------------------------------------------------------------- a failed restore is tried again


def test_a_failed_profile_dashboard_restore_is_tried_again_by_the_next_restore(home, capsys, monkeypatch):
    host = _b2(home)
    work = host.others[_WORK]
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    real = host.old_start

    def start(rec, env, argv=None):
        if rec.get("unit") == _WORK:
            raise RuntimeError("Job for hermes-dashboard-work.service failed")
        return real(rec, env, argv)

    host.old_start = start
    assert engine.restore(host, yes=True) == engine.EXIT_ROLLBACK_INCOMPLETE
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "restore_failed"
    assert "not finished" in engine.status_payload(host)["message"]
    host.old_start = real
    capsys.readouterr()

    code = engine.cmd_restore(host, _args(apply=False, restore=True))

    out = capsys.readouterr().out
    assert code == engine.EXIT_OK, out
    assert "Nothing to restore" not in out and work["active"] and work["enabled"]
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "restored"


def test_a_profile_dashboard_not_put_back_after_a_failed_retirement_comes_back_with_restore(home, capsys):
    host = _b2(home)
    host.serves.discard("work")  # the check after the stop fails
    real = host.old_start
    host.old_start = lambda rec, env, argv=None: (_ for _ in ()).throw(RuntimeError("no start")) \
        if rec.get("unit") == _WORK else real(rec, env, argv)
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "put_back_failed"
    host.old_start = real

    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert host.others[_WORK]["active"] and host.old["active"]


# --------------------------------------------------------------------------- sign-in read per process


_TEMPLATE = "dashboard:\n  basic_auth:\n    username: spike\n    password: ${LOGIN_PASSWORD}\n"


@pytest.mark.parametrize(("gateway_value", "work_value", "retire"), [("pw-a", "pw-b", False), ("pw-a", "pw-a", True),
                                                                     (None, "pw-a", False)])
def test_a_config_template_is_resolved_in_each_processs_own_environment(home, capsys, monkeypatch, gateway_value,
                                                                        work_value, retire):
    monkeypatch.delenv("LOGIN_PASSWORD", raising=False)  # this command's environment does not decide it
    host = _b2(home, env={**_SAME_ENV, "LOGIN_PASSWORD": work_value})
    for h in (home, home / "profiles" / "work"):
        with open(h / "config.yaml", "a", encoding="utf-8") as fh:
            fh.write(_TEMPLATE)
    host.gateway_env = {"PATH": "/usr/bin", **({"LOGIN_PASSWORD": gateway_value} if gateway_value else {})}

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK
    assert out["plan"]["secondaries"][0]["retire"] is retire, out["plan"]["secondaries"][0]["reason"]


_ONEPASSWORD = "secrets:\n  onepassword:\n    enabled: {}\n    override_existing: true\n"


def _public_url(home):
    """The moved home sets webapp.public_url, so the move's own secret-source check (the public URL) passes."""
    with open(home / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write("webapp:\n  public_url: http://127.0.0.1:9119\n")


@pytest.mark.parametrize(("where", "enabled", "retire"), [("owner", "true", False), ("profile", "true", False),
                                                          ("owner", "false", True)])
def test_an_enabled_external_secret_source_makes_the_sign_in_unknown(home, capsys, where, enabled, retire):
    """A source (here 1Password, override_existing) is applied after .env when the process starts, and may
    replace a sign-in key: what either side ends up with cannot be told without fetching it, so no retirement."""
    host = _b2(home)
    _public_url(home)
    target = home if where == "owner" else home / "profiles" / "work"
    with open(target / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write(_ONEPASSWORD.format(enabled))

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK
    (entry,) = out["plan"]["secondaries"]
    assert entry["retire"] is retire, entry["reason"]
    if not retire:
        assert any("Leaves profile work" in n for n in out["plan"]["notices"])


def test_an_external_secret_source_of_the_shared_home_blocks_the_same_home_move(home, capsys):
    host = _b1(home)
    _public_url(home)
    with open(home / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write(_ONEPASSWORD.format("true"))

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_BLOCKED and out["plan"]["secondaries"][0]["retire"] is False
    assert any("More than one old backend" in b and "external secret source" in b for b in out["plan"]["blockers"])


def test_the_owner_gateways_environment_is_read_from_the_owners_own_service(home, monkeypatch):
    from hermes_cli import gateway as gw
    work = _work_home(home)
    monkeypatch.setenv("HERMES_HOME", str(work))  # the command runs from profile work
    asked: list[str] = []
    monkeypatch.setattr(SystemHost, "gateway_kind", lambda self: "systemd")
    monkeypatch.setattr(SystemHost, "unit_environment",
                        lambda self, unit, scope: (asked.append(unit), ({"UNIT": unit}, None))[1])
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: Path(home))  # it exists
    from agent.runtime_scope import bind_profile_scope
    with bind_profile_scope(home, hydrate_secrets=False):
        owners = gw.get_service_name()
    assert owners != gw.get_service_name()  # the two homes' services have different names

    env, why = SystemHost(work).for_home(home).gateway_environment()

    assert why is None and asked == [owners] and env == {"UNIT": owners}


# --------------------------------------------------------------------------- the primary's guards cover them too


def test_a_retire_only_plan_run_inside_the_dashboards_own_unit_is_refused(home, capsys, monkeypatch):
    from hermes_cli import update_cmd_posix_pause as pause
    host = _served_profile(home)
    host.unit_cgroup = "/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-dashboard.service"
    monkeypatch.setattr(pause, "_pid_cgroup", lambda pid="self": host.unit_cgroup + "/terminal")

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_BLOCKED
    assert any("runs inside hermes-dashboard.service itself" in b and "--detach" in b
               for b in out["plan"]["blockers"])


class LaunchdProfilesHost(ProfilesHost):
    """B2 with profile work's dashboard as a LaunchAgent (its plist a real file)."""

    def backends(self):
        items = [i for i in super().backends() if i.unit != _WORK]
        o = self.others[_WORK]
        items.append(BackendItem(supervisor="launchd", running=True, pid=o["pid"], argv=list(o["argv"]),
                                 unit="ai.hermes.dashboard-work", scope="gui/501", unit_path=self.plist,
                                 state="enabled", hermes_home=str(o["home"]), this_home=False))
        return items


def test_a_parked_launchagent_plist_keeps_the_profile_dashboard(home, capsys):
    host = LaunchdProfilesHost(home)
    host.add(_WORK, pid=6161, port=9300, home=_work_home(home), argv_extra=("-p", "work", "dashboard", "--isolated"))
    host.serves.add("work")
    host.plist = str(home / "ai.hermes.dashboard-work.plist")
    Path(host.plist).write_text("<plist/>", encoding="utf-8")
    Path(host.plist + ".disabled").write_text("an earlier backup", encoding="utf-8")

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK
    (entry,) = out["plan"]["secondaries"]
    assert entry["retire"] is False and ".plist.disabled already exists" in entry["reason"]


class ManualProfilesHost(ProfilesHost):
    """B2 with profile work's dashboard started by hand (no unit)."""

    def backends(self):
        items = [i for i in super().backends() if i.unit != _WORK]
        o = self.others[_WORK]
        if o["active"]:
            items.append(BackendItem(supervisor="manual", running=True, pid=o["pid"], argv=list(o["argv"]),
                                     hermes_home=str(o["home"]), this_home=False))
        return items

    def _mine(self, rec):
        return rec.get("unit") is None and rec.get("pid") == self.others[_WORK]["pid"]

    def old_stop(self, rec):
        if not self._mine(rec):
            return super().old_stop(rec)
        self._change(f"stop:{_WORK}")
        self.others[_WORK]["active"] = False

    def old_disable(self, rec):
        if not self._mine(rec):
            return super().old_disable(rec)

    def old_start(self, rec, launcher_env, argv=None):
        if not self._mine(rec):
            return super().old_start(rec, launcher_env, argv)
        self._change(f"start:{_WORK}")
        self.others[_WORK]["active"] = True


def _manual_b2(home) -> ManualProfilesHost:
    host = ManualProfilesHost(home)
    host.add(_WORK, pid=6161, port=9300, home=_work_home(home), argv_extra=("-p", "work", "dashboard", "--isolated"))
    host.serves.add("work")
    return host


def test_a_background_restore_does_not_start_a_hand_started_profile_dashboard(home, capsys):
    host = _manual_b2(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "retired"

    assert engine.cmd_restore(host, _args(apply=False, restore=True, detach=True)) == engine.EXIT_BLOCKED
    assert "profile work" in capsys.readouterr().out and host.spawned == []

    host.caller_unit = f"{DETACHED_UNIT_PREFIX}restore-1.service"  # the background run itself
    assert engine.restore(host, yes=True, detached=True) == engine.EXIT_ROLLBACK_INCOMPLETE
    assert f"start:{_WORK}" not in host.calls and not host.others[_WORK]["active"]
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "restore_failed"

    host.caller_unit = None  # from a terminal
    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_OK
    assert host.others[_WORK]["active"]


# --------------------------------------------------------------------------- a Windows run the move refuses


_REFUSED_CALLERS = [{"elevated": True, "session": 1}, {"elevated": False, "session": 0}]


def _windows_caller(host, caller):
    """From here on the run is a Windows one, elevated or in session 0 (passed as data, as the Windows tests do)."""
    host.os_family = lambda: "win32"
    host.windows_caller = lambda: dict(caller)
    host.calls.clear()


@pytest.mark.parametrize("caller", _REFUSED_CALLERS)
def test_a_restore_that_finishes_the_profile_dashboards_refuses_the_runs_the_move_refuses(home, capsys,
                                                                                         monkeypatch, caller):
    host = _b2(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    with monkeypatch.context() as mp:
        mp.setattr(engine.Run, "finish", _killed_after("restored"))
        with pytest.raises(Killed):
            engine.restore(host, yes=True)
    _windows_caller(host, caller)
    capsys.readouterr()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_BLOCKED

    assert host.calls == [] and "This command runs" in capsys.readouterr().out
    assert not host.others[_WORK]["active"]


@pytest.mark.parametrize("caller", _REFUSED_CALLERS)
def test_a_retire_only_restore_refuses_the_runs_the_move_refuses(home, capsys, caller):
    host = _served_profile(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    _windows_caller(host, caller)
    capsys.readouterr()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_BLOCKED

    assert host.calls == [] and "This command runs" in capsys.readouterr().out
    assert engine.read_manifest(host.home)["state"] == "done"


@pytest.mark.parametrize("caller", _REFUSED_CALLERS)
def test_an_apply_that_finishes_pending_retirements_refuses_the_runs_the_move_refuses(home, capsys, monkeypatch,
                                                                                     caller):
    host = _b2(home)
    with monkeypatch.context() as mp:
        mp.setattr(engine.Run, "finish", _killed_after("done"))
        with pytest.raises(Killed):
            engine.cmd_apply(host, _args())
    _windows_caller(host, caller)
    capsys.readouterr()

    assert engine.cmd_apply(host, _args()) == engine.EXIT_BLOCKED

    assert host.calls == [] and "This command runs" in capsys.readouterr().out
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "pending"
