"""A machine running a separate dashboard per profile: one ``--apply`` from the default profile moves its
dashboard as before and retires the other profiles' dashboards once the move verified; ``--restore`` brings
every one back.

- B1 ("same home"): ``hermes -p work dashboard --port 9201`` without ``--isolated`` routes to the machine
  home (its process runs ``-p default dashboard ... --open-profile work``), so two backends serve one home.
- B2 ("own home"): ``hermes -p work dashboard --isolated`` serves ``<root>/profiles/work``.

The fake host extends the engine tests' one (a systemd user unit on 0.0.0.0:9119, signed in with basic auth)
with more dashboard units; config.yaml, .env, the manifest and the drop-ins are real files.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli.gateway_migrate_backends import BackendItem
from tests.hermes_cli.test_gateway_migrate_backends_apply import (
    _BACKEND_PID, _PASSWORD, FakeHost, Killed, _args, _config_files, _plan,
)

_WORK_PID = 6161
_SAME_ENV = {"PATH": "/usr/bin", "HERMES_DASHBOARD_BASIC_AUTH_USERNAME": "spike",
             "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": _PASSWORD}
_SIGNED_IN = {"ok": True, "auth_required": True, "auth_providers": ["basic"]}


class ProfilesHost(FakeHost):
    """The default profile's dashboard (FakeHost's unit) plus one dashboard unit per entry of ``others``."""

    def __init__(self, home, **kw):
        super().__init__(home, **kw)
        self.others: dict[str, dict] = {}
        self.serves: set[str] = {"default"}  # the profiles the gateway serves once it runs

    def add(self, unit, *, pid, port, home, argv_extra=(), bind="0.0.0.0", env=None, auth=None):
        argv = ["/venv/bin/python", "-m", "hermes_cli.main", *argv_extra, "--host", bind, "--port", str(port)]
        self.others[unit] = {"pid": pid, "port": port, "home": Path(home), "argv": argv, "bind": bind,
                             "env": dict(env or _SAME_ENV), "auth": dict(auth or _SIGNED_IN),
                             "active": True, "enabled": True}
        return self.others[unit]

    def for_home(self, home):
        view = copy.copy(self)  # shares every recorded state (others, calls, old, gw); its own home
        view.home = Path(home)
        return view

    def gateway_serves_profile(self, name):
        return self.gw["active"] and name in self.serves

    gateway_env: dict = {"PATH": "/usr/bin"}  # the environment the gateway service runs with

    def gateway_environment(self):
        return dict(self.gateway_env), None

    def _by_pid(self, pid):
        return next((o for o in self.others.values() if o["pid"] == pid), None)

    def backends(self):
        items = super().backends()
        for unit, o in self.others.items():
            if o["active"] or o["enabled"]:
                items.append(BackendItem(
                    supervisor="systemd", running=o["active"], pid=o["pid"] if o["active"] else None,
                    argv=list(o["argv"]), unit=unit, scope="user", unit_path=f"/home/u/.config/systemd/user/{unit}",
                    state="enabled" if o["enabled"] else "disabled", hermes_home=str(o["home"]),
                    this_home=o["home"] == Path(self.home)))
        return items

    def unit_props(self, unit, scope):
        if (o := self.others.get(unit)) is None:
            return super().unit_props(unit, scope)
        return {"UnitFileState": "enabled" if o["enabled"] else "disabled",
                "ActiveState": "active" if o["active"] else "inactive", "ControlGroup": f"/fake/{unit}"}

    def process_env(self, pid):
        return dict(o["env"]) if (o := self._by_pid(pid)) else super().process_env(pid)

    def same_process(self, pid, start_time):
        o = self._by_pid(pid)
        return bool(o["active"]) if o else super().same_process(pid, start_time)

    def old_stop(self, rec):
        if (o := self.others.get(rec.get("unit"))) is None:
            return super().old_stop(rec)
        self._change(f"stop:{rec['unit']}")
        o["active"] = False

    def old_disable(self, rec):
        if (o := self.others.get(rec.get("unit"))) is None:
            return super().old_disable(rec)
        self._change(f"disable:{rec['unit']}")
        o["enabled"] = False

    def old_enable(self, rec):
        if (o := self.others.get(rec.get("unit"))) is None:
            return super().old_enable(rec)
        self._change(f"enable:{rec['unit']}")
        o["enabled"] = True

    def old_start(self, rec, launcher_env, argv=None):
        if (o := self.others.get(rec.get("unit"))) is None:
            return super().old_start(rec, launcher_env, argv)
        self._change(f"start:{rec['unit']}")
        o["active"] = True
        return None

    def old_unit_active(self, rec):
        o = self.others.get(rec.get("unit"))
        return o["active"] if o else super().old_unit_active(rec)

    def http_status(self, host, port):
        o = next((o for o in self.others.values() if o["port"] == port), None)
        if o is None:
            return super().http_status(host, port)
        self.probes.append((host, port))
        return dict(o["auth"]) if o["active"] else None


def _work_home(home) -> Path:
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    (work / "config.yaml").write_text("model:\n  default: fake-model\n", encoding="utf-8")
    (work / ".env").write_text("OPENAI_API_KEY=sk-work\n", encoding="utf-8")
    os.chmod(work / ".env", 0o600)
    return work


def _b2(home, **kw) -> ProfilesHost:
    host = ProfilesHost(home)
    host.add("hermes-dashboard-work.service", pid=_WORK_PID, port=9300, home=_work_home(home),
             argv_extra=("-p", "work", "dashboard", "--isolated"), **kw)
    host.serves.add("work")
    return host


def _b1(home, **kw) -> ProfilesHost:
    host = ProfilesHost(home)
    host.add("hermes-dashboard-work.service", pid=_WORK_PID, port=9201, home=home,
             argv_extra=("-p", "default", "dashboard", "--open-profile", "work"), **kw)
    host.serves.add("work")
    return host


def _apply(host, capsys, **kw):
    code = engine.cmd_apply(host, _args(**kw))
    return code, capsys.readouterr().out


# --------------------------------------------------------------------------- B2: own home


def test_b2_the_plan_names_the_profile_dashboard_it_retires(home, capsys):
    code, out = _plan(_b2(home), capsys)

    assert code == engine.EXIT_OK, out["plan"]["blockers"]
    plan = out["plan"]
    assert any("profile work" in t and "0.0.0.0:9300" in t and "0.0.0.0:9119" in t for t in plan["takes_over"])
    (entry,) = plan["secondaries"]
    assert entry["profile"] == "work" and entry["shape"] == "own-home" and entry["retire"] is True
    assert entry["address"] == "0.0.0.0:9300" and entry["unit"] == "hermes-dashboard-work.service"
    assert _PASSWORD not in json.dumps(out)


def test_b2_one_apply_moves_the_primary_then_retires_the_profile_dashboard(home, capsys):
    host = _b2(home)

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK, out
    work = host.others["hermes-dashboard-work.service"]
    assert work == {**work, "active": False, "enabled": False}
    # Retired only after the primary verified: the primary's stop and the gateway's start come first.
    assert host.calls.index("gateway_start") < host.calls.index("stop:hermes-dashboard-work.service")
    m = engine.read_manifest(home)
    assert m["state"] == "done" and [e["state"] for e in m["secondaries"]] == ["retired"]
    assert "Profile work now opens on 0.0.0.0:9119" in out and "profile switcher" in out
    dropin = Path(m["secondaries"][0]["dropin"])
    assert dropin.is_file() and "RestartPreventExitStatus=78" in dropin.read_text()


def test_b2_a_profile_dashboard_with_another_sign_in_is_left_running_and_the_primary_moves(home, capsys):
    host = _b2(home, env={**_SAME_ENV, "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": "another-password-9f"})

    code, out = _plan(host, capsys)
    assert code == engine.EXIT_OK
    (entry,) = out["plan"]["secondaries"]
    assert entry["retire"] is False and "sign-in settings differ" in entry["reason"]
    assert any("Leaves profile work's dashboard on 0.0.0.0:9300" in n and "sign-in" in n
               for n in out["plan"]["notices"])
    assert not any("profile work" in t for t in out["plan"]["takes_over"])
    assert "another-password-9f" not in json.dumps(out)

    code, text = _apply(host, capsys)
    assert code == engine.EXIT_OK, text
    assert host.others["hermes-dashboard-work.service"]["active"] is True
    assert not any("work" in c for c in host.calls)
    assert "sign-in settings differ" in text


def test_b2_a_local_only_dashboard_without_sign_in_is_retired_whatever_its_settings(home, capsys):
    host = _b2(home, bind="127.0.0.1", env={"PATH": "/usr/bin"}, auth={"ok": True, "auth_required": False})

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK and out["plan"]["secondaries"][0]["retire"] is True


def test_b2_a_failed_check_puts_the_profile_dashboard_back_and_keeps_the_primary_moved(home, capsys):
    host = _b2(home)
    host.serves.discard("work")  # the gateway does not pick the profile up

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK, out
    work = host.others["hermes-dashboard-work.service"]
    assert work["active"] is True and work["enabled"] is True
    m = engine.read_manifest(home)
    assert m["state"] == "done" and m["secondaries"][0]["state"] == "put_back"
    assert not Path(m["secondaries"][0]["dropin"]).exists()
    assert "does not serve profile work" in out and "put back" in out
    assert host.gw["active"] and not host.old["active"]  # the verified primary stays moved


def test_b2_a_primary_that_rolls_back_touches_no_profile_dashboard(home, capsys):
    host = _b2(home)
    host.gateway_lies = True  # the primary's verify fails

    code, _out = _apply(host, capsys)

    assert code == engine.EXIT_ROLLED_BACK
    assert not any("work" in c for c in host.calls)
    assert "secondaries" not in engine.read_manifest(home)


def test_b2_restore_brings_back_the_primary_and_the_profile_dashboard(home, capsys):
    host = _b2(home)
    before = _config_files(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK

    code = engine.restore(host, yes=True)

    out = capsys.readouterr().out
    assert code == engine.EXIT_OK, out
    assert host.old == {"enabled": True, "active": True} and _config_files(home) == before
    work = host.others["hermes-dashboard-work.service"]
    assert work["active"] is True and work["enabled"] is True
    m = engine.read_manifest(home)
    assert m["state"] == "restored" and m["secondaries"][0]["state"] == "restored"
    assert not Path(m["secondaries"][0]["dropin"]).exists()
    assert "profile work's dashboard answers on 0.0.0.0:9300 again" in out


def test_b2_a_restore_finished_by_a_later_run_brings_the_profile_dashboard_back_too(home, capsys, monkeypatch):
    host = _b2(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    real = host.old_start
    monkeypatch.setattr(host, "old_start", lambda rec, env, argv=None: None if rec["unit"] == "hermes-dashboard.service"
                        else real(rec, env, argv))  # the primary does not come up the first time

    assert engine.restore(host, yes=True) == engine.EXIT_ROLLBACK_INCOMPLETE
    assert host.others["hermes-dashboard-work.service"]["active"] is False  # never beside a primary not back
    monkeypatch.setattr(host, "old_start", real)

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_ROLLED_BACK

    out = capsys.readouterr().out
    assert host.old["active"] and host.others["hermes-dashboard-work.service"]["active"] is True, out
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "restored"


def test_b2_restore_from_the_profiles_own_home_names_the_owners_command(home, capsys):
    host = _b2(home)
    assert _apply(host, capsys)[0] == engine.EXIT_OK

    code = engine.restore(host.for_home(home / "profiles" / "work"), yes=True)

    out = capsys.readouterr().out
    assert code == engine.EXIT_BLOCKED
    assert "hermes -p default gateway migrate --backends --restore" in out


def test_a_standalone_profile_keeps_its_dashboard(home, capsys):
    host = _b2(home)
    with open(home / "profiles" / "work" / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write("gateway:\n  standalone: true\n")

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK and out["plan"]["secondaries"][0]["retire"] is False
    assert "standalone" in out["plan"]["secondaries"][0]["reason"]


# --------------------------------------------------------------------------- B1: same home


def test_b1_the_default_profiles_dashboard_is_the_primary_and_the_other_retires(home, capsys):
    code, out = _plan(_b1(home), capsys)

    assert code == engine.EXIT_OK, out["plan"]["blockers"]
    plan = out["plan"]
    assert plan["old_address"] == "0.0.0.0:9119" and plan["old_backend"]["unit"] == "hermes-dashboard.service"
    (entry,) = plan["secondaries"]
    assert entry["shape"] == "same-home" and entry["profile"] == "work" and entry["retire"] is True
    assert any("profile work" in t and "0.0.0.0:9201" in t for t in plan["takes_over"])


def test_b1_apply_and_restore(home, capsys):
    host = _b1(home)

    code, out = _apply(host, capsys)
    assert code == engine.EXIT_OK, out
    assert host.others["hermes-dashboard-work.service"]["active"] is False
    assert "Profile work now opens on 0.0.0.0:9119" in out

    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert host.others["hermes-dashboard-work.service"]["active"] is True and host.old["active"]


def test_b1_a_same_home_dashboard_that_cannot_be_retired_blocks_and_nothing_moves(home, capsys):
    host = _b1(home, env={**_SAME_ENV, "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": "another-password-9f"})
    before = _config_files(home)

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_BLOCKED
    assert "More than one old backend serves this home" in out and "sign-in settings differ" in out
    assert host.calls == [] and _config_files(home) == before
    assert not engine.manifest_path(home).exists()


@pytest.mark.parametrize("bind", ["0.0.0.0", "127.0.0.1"])
def test_b1_two_default_profile_dashboards_keep_the_existing_blocker(home, capsys, bind):
    host = ProfilesHost(home)
    host.add("hermes-dashboard-2.service", pid=_WORK_PID, port=9201, home=home, argv_extra=("dashboard",), bind=bind)

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_BLOCKED and "secondaries" not in out["plan"]
    assert any(b.startswith("More than one old backend serves this home") and "--address" in b
               for b in out["plan"]["blockers"])


def test_b1_when_every_launch_names_a_profile_the_only_non_loopback_one_is_the_primary(home, capsys):
    host = ProfilesHost(home, host="127.0.0.1")
    host.argv = [*host.argv[:3], "-p", "default", "dashboard", "--open-profile", "home", "--host", "127.0.0.1",
                 "--port", "9119"]
    host.add("hermes-dashboard-work.service", pid=_WORK_PID, port=9201, home=home,
             argv_extra=("-p", "default", "dashboard", "--open-profile", "work"))

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK, out["plan"]["blockers"]
    assert out["plan"]["old_address"] == "0.0.0.0:9201"
    assert out["plan"]["secondaries"][0]["address"] == "127.0.0.1:9119"


# --------------------------------------------------------------------------- unchanged


def test_a_single_backend_plan_has_no_secondaries_key_and_the_same_token(home, capsys):
    code, out = _plan(FakeHost(home), capsys)

    assert code == engine.EXIT_OK and "secondaries" not in out["plan"]
    assert out["expect_token"] == engine.plan_token(engine.build_plan(FakeHost(home)))
    assert _BACKEND_PID == out["plan"]["old_backend"]["pid"]



# --------------------------------------------------------------------------- B2 after the owner moved (rule 8)


class ServedProfileHost(FakeHost):
    """Profile ``work``'s own home with its ``--isolated`` dashboard (FakeHost's unit on 0.0.0.0:9119); the
    default profile's gateway serves the profile, with its Webapp on 0.0.0.0:9200 once ``owner_up``."""

    owner_up = True
    owner_serves = True

    def __init__(self, home, owner_home, **kw):
        super().__init__(home, **kw)
        self.owner_home = owner_home

    def for_home(self, home):
        view = copy.copy(self)
        view.home = Path(home)
        return view

    def gateway_owner(self):
        return "other", "PID 42 (launched by profile 'default'; serves: default, work)"

    def owner_gateway_home(self):
        return self.owner_home

    def gateway_environment(self):
        return {}, None

    owner_serves_without_webapp = False  # the roster still names the profile while the Webapp is off

    def gateway_serves_profile(self, name):
        return (self.owner_up or self.owner_serves_without_webapp) and self.owner_serves and name == "work"

    def gateway_status(self, host, port):
        if port == 9200:
            return {"gateway_state": "running", **_SIGNED_IN} if self.owner_up else None
        return super().gateway_status(host, port)


def _served_profile(home, *, owner_password=_PASSWORD) -> ServedProfileHost:
    with open(home / "config.yaml", "a", encoding="utf-8") as fh:
        fh.write("webapp:\n  enabled: true\n  host: 0.0.0.0\n  port: 9200\n")
    with open(home / ".env", "a", encoding="utf-8") as fh:  # what the owner's own move carried over
        fh.write(f"HERMES_DASHBOARD_BASIC_AUTH_USERNAME=spike\nHERMES_DASHBOARD_BASIC_AUTH_PASSWORD={owner_password}\n")
    return ServedProfileHost(_work_home(home), home)


def test_rule8_a_served_profile_gets_a_plan_that_only_retires_its_dashboard(home, capsys):
    host = _served_profile(home)

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK, out["plan"]["blockers"]
    plan = out["plan"]
    assert [s["name"] for s in plan["steps"]] == ["preflight", "manifest", "stop_old_backend", "verify"]
    assert plan["old_address"] == "0.0.0.0:9119" and plan["new_address"] == "0.0.0.0:9200"
    assert any("Retires profile work's dashboard on 0.0.0.0:9119" in t and "0.0.0.0:9200" in t
               for t in plan["takes_over"])
    assert out["expect_token"]


def test_rule8_apply_retires_it_records_it_here_and_restore_brings_it_back(home, capsys):
    host = _served_profile(home)
    work = host.home
    files = {p: (work / p).read_bytes() for p in ("config.yaml", ".env")}
    owner_files = _config_files(home)

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK, out
    assert host.old == {"enabled": False, "active": False}
    assert host.calls == ["old_stop", "old_disable", "daemon_reload_user"]  # no gateway start, no config write
    assert {p: (work / p).read_bytes() for p in files} == files and _config_files(home) == owner_files
    m = engine.read_manifest(work)
    assert m["state"] == "done" and m["mode"] == "retire" and m["secondaries"][0]["state"] == "retired"
    assert not engine.manifest_path(home).exists()
    assert "opens on 0.0.0.0:9200" in out and "hermes -p work gateway migrate --backends --restore" in out

    code = engine.restore(host, yes=True)

    out = capsys.readouterr().out
    assert code == engine.EXIT_OK, out
    assert host.old == {"enabled": True, "active": True}
    assert engine.read_manifest(work)["state"] == "restored"
    assert not Path(m["secondaries"][0]["dropin"]).exists()


def test_rule8_a_failed_check_puts_the_dashboard_back(home, capsys):
    host = _served_profile(home)
    host.owner_serves = False

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_ROLLED_BACK, out
    assert host.old == {"enabled": True, "active": True}
    assert engine.read_manifest(host.home)["state"] == "rolled_back"


def test_rule8_another_sign_in_keeps_the_dashboard_and_changes_nothing(home, capsys):
    host = _served_profile(home, owner_password="the-owners-other-password")

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_BLOCKED
    assert any("left running" in b and "sign-in settings differ" in b for b in out["plan"]["blockers"])


def test_rule8_while_the_owners_webapp_is_off_the_refusal_names_the_owners_command(home, capsys):
    host = _served_profile(home)
    host.owner_up = False

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_BLOCKED
    assert any("served by another home's gateway" in b and "hermes -p default gateway migrate --backends --apply" in b
               for b in out["plan"]["blockers"])



# --------------------------------------------------------------------------- review follow-ups


def test_b1_a_template_password_that_resolves_differently_blocks(home, capsys):
    """``.env`` says PASSWORD=${CRED}; each launch environment sets another CRED: the values differ."""
    host = _b1(home, env={**_SAME_ENV, "CRED": "value-b"})
    (home / ".env").write_text("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${CRED}\n", encoding="utf-8")
    primary_env = {**_SAME_ENV, "CRED": "value-a"}
    real = host.process_env
    host.process_env = lambda pid: dict(primary_env) if pid == _BACKEND_PID else real(pid)
    host.gateway_env = dict(primary_env)

    code, out = _plan(host, capsys)
    assert code == engine.EXIT_BLOCKED and out["plan"]["secondaries"][0]["retire"] is False
    assert "value-a" not in json.dumps(out) and "value-b" not in json.dumps(out)
    assert _apply(host, capsys)[0] == engine.EXIT_BLOCKED and host.calls == []


def test_b1_a_template_that_reads_a_variable_the_gateway_lacks_is_not_equal(home, capsys):
    host = _b1(home, env={**_SAME_ENV, "CRED": "same"})
    (home / ".env").write_text("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=${CRED}\n", encoding="utf-8")
    real = host.process_env
    host.process_env = lambda pid: {**_SAME_ENV, "CRED": "same"} if pid == _BACKEND_PID else real(pid)

    _code, out = _plan(host, capsys)  # the gateway's environment has no CRED: what it resolves to is unknown

    assert out["plan"]["secondaries"][0]["retire"] is False


def test_b2_an_unreadable_profile_config_leaves_its_dashboard_and_the_primary_plans(home, capsys):
    host = _b2(home)
    (home / "profiles" / "work" / "config.yaml").write_text("dashboard: [\n", encoding="utf-8")

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK and out["plan"]["steps"]
    assert any("Leaves profile work" in n and "cannot be read" in n for n in out["plan"]["notices"])


def test_a_turn_started_after_the_plan_keeps_the_profile_dashboard_running(home, capsys):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    host.running_turns = lambda pid, start: int(pid == work["pid"] and host.gw["active"])

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK and host.gw["active"]
    assert not any("work" in c for c in host.calls) and work["active"] and work["enabled"]
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "left_running"
    assert "left running" in out and "turn(s) are running" in out
    host.running_turns = lambda pid, start: 0  # the turn finished: the next --apply retires it
    assert _apply(host, capsys)[0] == engine.EXIT_OK and not work["active"]


def test_a_replaced_profile_dashboard_gets_no_supervisor_call(home, capsys):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    real = host.gateway_verb

    def verb(name):
        real(name)
        work["pid"] += 1  # its process is not the one the plan recorded any more

    host.gateway_verb = verb

    assert _apply(host, capsys)[0] == engine.EXIT_OK
    assert not any("work" in c for c in host.calls)
    assert engine.read_manifest(home)["secondaries"][0]["state"] == "not_touched"


def test_a_disable_that_fails_part_way_is_put_back_enabled(home, capsys):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    real = host.old_disable

    def disable(rec):
        real(rec)
        if rec["unit"] == "hermes-dashboard-work.service":
            raise TimeoutError("no answer after disabling")

    host.old_disable = disable

    assert _apply(host, capsys)[0] == engine.EXIT_OK
    assert work["active"] and work["enabled"]
    assert [c.split(":")[0] for c in host.calls if "work" in c] == ["stop", "disable", "enable", "start"]


def test_a_run_killed_between_stop_calls_is_recorded_before_each_call(home, capsys):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    real = host.old_disable

    def disable(rec):
        if rec["unit"] == "hermes-dashboard-work.service":
            real(rec)
            raise Killed()
        real(rec)

    host.old_disable = disable
    with pytest.raises(Killed):
        engine.cmd_apply(host, _args())
    entry = engine.read_manifest(home)["secondaries"][0]
    assert entry["stopped"] is True and entry["disabled"] == "disabling"

    host.old_disable = real
    assert engine.restore(host, yes=True) == engine.EXIT_OK
    assert work["active"] and work["enabled"]


def _killed_after(state):
    real = engine.Run.finish

    def finish(self, new_state, message):
        real(self, new_state, message)
        if new_state == state:
            raise Killed()
    return finish


def test_a_run_killed_after_the_primary_verified_leaves_pending_work_the_next_apply_finishes(home, capsys,
                                                                                            monkeypatch):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    with monkeypatch.context() as mp:
        mp.setattr(engine.Run, "finish", _killed_after("done"))
        with pytest.raises(Killed):
            engine.cmd_apply(host, _args())
    assert work["active"]
    status = engine.status_payload(host)
    assert status["secondaries"][0]["state"] == "pending" and "not finished" in status["message"]
    capsys.readouterr()

    code, out = _apply(host, capsys)

    assert code == engine.EXIT_OK and "already migrated" not in out.lower()
    assert not work["active"] and engine.read_manifest(home)["secondaries"][0]["state"] == "retired"
    assert host.calls.count("gateway_start") == 1  # the verified primary was not touched again


def test_a_restore_killed_after_the_primary_came_back_is_finished_by_the_next_restore(home, capsys,
                                                                                        monkeypatch):
    host = _b2(home)
    work = host.others["hermes-dashboard-work.service"]
    assert _apply(host, capsys)[0] == engine.EXIT_OK
    with monkeypatch.context() as mp:
        mp.setattr(engine.Run, "finish", _killed_after("restored"))
        with pytest.raises(Killed):
            engine.restore(host, yes=True)
    assert host.old["active"] and not work["active"]
    assert "not finished" in engine.status_payload(host)["message"]

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_OK

    assert work["active"] and engine.read_manifest(home)["secondaries"][0]["state"] == "restored"


def test_rule8_a_webapp_that_stops_answering_puts_the_dashboard_back(home, capsys):
    host = _served_profile(home)
    real = host.old_stop

    def stop(rec):
        real(rec)
        host.owner_up = False  # still on the roster, but nothing answers where the profile would open

    host.owner_serves_without_webapp = True
    host.old_stop = stop

    code, _out = _apply(host, capsys)

    assert code == engine.EXIT_ROLLED_BACK and host.old["active"]


def test_rule8_a_webapp_that_is_off_at_apply_time_stops_nothing(home, capsys, monkeypatch):
    host = _served_profile(home)
    plan = engine.build_plan(host)
    host.owner_up = False  # went off between the plan and the stop

    code = engine.apply(host, plan)

    assert code == engine.EXIT_BLOCKED and host.calls == []
    assert "hermes -p default gateway migrate --backends --apply" in capsys.readouterr().out


def test_the_token_covers_each_profile_dashboards_profile(home, capsys):
    host = _b1(home)
    before = _plan(host, capsys)[1]["expect_token"]
    work = host.others["hermes-dashboard-work.service"]
    work["argv"][work["argv"].index("--open-profile") + 1] = "other"
    host.serves.add("other")

    assert _plan(host, capsys)[1]["expect_token"] != before
    assert engine.cmd_apply(host, _args(expect=before)) == engine.EXIT_PLAN_CHANGED
