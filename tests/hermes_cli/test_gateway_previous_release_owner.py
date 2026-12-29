"""``hermes gateway`` commands keep working when the process holds the previous release's owner module.

The gateway parser imports ``gateway_service_owner`` (through ``gateway_setup_service``) before
``hermes_cli.gateway``. A checkout that moves between the two leaves the previous release's owner loaded
while the command imports the new ``hermes_cli.gateway``. Each case binds an owner holding only the names
0eede3c076 defines in its place and runs the command.
"""

from __future__ import annotations

import argparse
import os
from contextvars import ContextVar
from pathlib import Path
import shutil
import subprocess
import sys
import types

import pytest

import hermes_cli
from hermes_cli import gateway as gw
from hermes_cli import gateway_profile_lifecycle as lifecycle
from hermes_cli import gateway_service_owner as owner
from hermes_cli.gateway_systemd_unit_text import account_identity
from tests.gateway.test_control_resolve_previous_release import PREVIOUS_OWNER
from tests.hermes_cli import test_gateway_system_service_home as home_tests

pytestmark = pytest.mark.platforms("linux")


def _hold_previous_owner(monkeypatch, **behaviour) -> types.ModuleType:
    legacy = types.ModuleType(owner.__name__)
    for name in PREVIOUS_OWNER:
        if hasattr(owner, name):
            setattr(legacy, name, getattr(owner, name))
    for name, value in behaviour.items():
        setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, owner.__name__, legacy)
    monkeypatch.setattr(hermes_cli, "gateway_service_owner", legacy)
    for module in (gw, lifecycle):  # imported after the checkout moved, bound to what the process holds
        monkeypatch.setattr(module, "gateway_service_owner", legacy)
    return legacy


def _run(tmp_path, monkeypatch, capsys, argv, previous_owner):
    """``hermes gateway <argv>`` for an installed user service, dispatched as the parser does; the owner is
    swapped after parsing, as a checkout moving at that point leaves it. Returns (exit code, output)."""
    from hermes_cli.main import cmd_gateway
    from hermes_cli.subcommands.gateway import build_gateway_parser

    unit = tmp_path / "user.service"
    home = tmp_path / "home"
    home.mkdir(parents=True)
    unit.write_text("[Service]\nType=simple\nExecStart=/usr/bin/true\n", encoding="utf-8")
    (home / "gateway.pid").write_text("4242", encoding="utf-8")  # stale: no such gateway runs
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name, value in {"has_legacy_hermes_units": lambda: False, "has_conflicting_systemd_units": lambda: False,
                        "get_systemd_unit_path": lambda **k: unit, "_ensure_user_systemd_env": lambda: None,
                        "systemd_unit_is_current": lambda **k: True, "_ensure_linger_enabled": lambda: None,
                        "_service_backend": lambda: "systemd", "_service_mgmt_blocked": lambda: False,
                        "_is_service_installed": lambda: True, "find_gateway_pids": lambda *a, **k: [],
                        "_wait_for_systemd_service_restart": lambda **k: True,
                        "_read_systemd_unit_properties": lambda *a, **k: {"MainPID": "0", "ActiveState": "inactive"},
                        "_run_systemctl": lambda args, **k: subprocess.CompletedProcess(args, 0, "", "")}.items():
        monkeypatch.setattr(gw, name, value, raising=False)
    parser = argparse.ArgumentParser()
    build_gateway_parser(parser.add_subparsers(), cmd_gateway=cmd_gateway, cmd_proxy=print,
                         cmd_gateway_enroll=print)
    args = parser.parse_args(["gateway", *argv])
    if previous_owner:
        _hold_previous_owner(monkeypatch)
    try:
        args.func(args)
        code = 0
    except SystemExit as exc:
        code = exc.code or 0
    return code, capsys.readouterr().out.replace(str(tmp_path), "<tmp>")


@pytest.mark.parametrize("argv", [["install"], ["start"], ["stop"], ["restart"], ["status"]], ids=" ".join)
def test_user_service_verbs_with_the_previous_owner_held(tmp_path, capsys, argv):
    """Each verb gives the exit code and output it gives with every module current."""
    runs = []
    for previous_owner in (False, True):
        shutil.rmtree(tmp_path / "run", ignore_errors=True)  # the same home: unit names derive from it
        with pytest.MonkeyPatch.context() as patch:
            runs.append(_run(tmp_path / "run", patch, capsys, argv, previous_owner))
    current, held = runs

    assert held == current
    assert current[0] == 0, current[1]


def _previous_operation(monkeypatch, foreign_homes: dict) -> None:
    """Hold the previous owner with an open operation of its shape (``foreign_homes``: home -> account)."""
    operation: ContextVar[types.SimpleNamespace | None] = ContextVar("gateway_service_operation", default=None)
    operation.set(types.SimpleNamespace(foreign_homes=foreign_homes))

    def foreign_service_home_account(h):  # 0eede3c076's lookup, verbatim
        op = operation.get()
        return op.foreign_homes.get(Path(h).resolve()) if op else None

    _hold_previous_owner(monkeypatch, _operation=operation, foreign_service_home_account=foreign_service_home_account)


@pytest.mark.parametrize("account", [None, "svc"], ids=["own-home", "adopted-foreign"])
def test_skipped_writes_read_an_operation_opened_by_the_previous_owner(tmp_path, monkeypatch, capsys, account):
    """The previous owner's operation records adopted homes' accounts in ``foreign_homes`` and keeps no
    printed notes: a write in such a home is still skipped, with its note printed once."""
    home = (tmp_path / "svc-home").resolve()
    home.mkdir()
    (home / "gateway.pid").write_text("4242", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import gateway_service_writes as writes

    _previous_operation(monkeypatch, {home: account} if account else {})
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, cleanup_stale=True: None)

    skipped = [writes.skips_write("the planned-stop marker", "Run it as {account}.") for _ in range(2)]
    writes.running_gateway_pid()

    assert skipped == [bool(account)] * 2
    out = capsys.readouterr().out
    assert out.count("Not writing the planned-stop marker") == (1 if account else 0)
    assert ("Not writing the stale gateway.pid removal" in out) is bool(account)


def test_the_previous_owners_unknown_account_placeholder_never_becomes_a_command(tmp_path, monkeypatch, capsys):
    """For a unit naming no account, 0eede3c076's owner records the phrase "the service's account". Read
    as an account, it would print ``--run-as-user "the service's account"`` and ``sudo -u ...``: it
    counts as unknown, so the notes ask for the account and print no command to run."""
    home = (tmp_path / "svc-home").resolve()
    home.mkdir()
    (home / "gateway.pid").write_text("4242", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _previous_operation(monkeypatch, {home: "the service's account"})
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, cleanup_stale=True: None)
    from hermes_cli import gateway_service_writes as writes

    lifecycle.mark_planned_stop()
    writes.running_gateway_pid()

    out = capsys.readouterr().out
    assert "Not writing the planned-stop marker" in out and "Not writing the stale gateway.pid removal" in out
    assert "--run-as-user <account>" in out
    assert "the service's account" not in out and "sudo -u" not in out and "--run-as-user '" not in out


service_account = home_tests.service_account  # the system-service fixture, shared with its own file


def _previous_unit_owner(monkeypatch) -> None:
    """The previous owner, whose ``unit_belongs_to_caller`` has no unknown-account refusal (0eede3c076's)."""
    _hold_previous_owner(monkeypatch, unit_belongs_to_caller=lambda unit_path, system, action, run_as_user=None: (
        owner.definition_belongs_to_home(unit_path, owner.service_home_for_unit(unit_path, system), action)))


@pytest.mark.parametrize("verb", ["start", "restart"])
def test_refresh_never_regenerates_an_unknown_account_as_the_sudo_caller(service_account, monkeypatch, verb):
    """A quoted ``User=`` leaves the unit's account unknown. With the previous owner held, its home check
    passes the unit on to refresh, which must still leave it as installed rather than regenerate it for
    the installer's default account (``SUDO_USER``)."""
    home_tests._install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={home_tests.SERVICE_USER}\n",
                                             f'User="{home_tests.SERVICE_USER}"\n'))
    before = unit.read_text()
    monkeypatch.setenv("SUDO_USER", "root")
    monkeypatch.delenv("HERMES_HOME")  # sudo clears it: the unit's home is the one judged
    _previous_unit_owner(monkeypatch)

    home_tests._cli(verb, "--system", *(("--yes",) if verb == "restart" else ()))

    assert unit.read_text() == before


def test_the_planned_stop_note_for_an_unknown_account_names_no_command(service_account, monkeypatch, capsys):
    """Current modules: systemd gives no complete account answer (``DynamicUser=`` not a clean no), so the
    adopted home's account is unknown. The planned-stop note asks for the account instead of printing a
    reinstall that would pass the placeholder as ``--run-as-user``."""
    home_tests._install(False)
    service_account.manager.dynamic = "yes"
    monkeypatch.delenv("HERMES_HOME")  # sudo clears it: the unit's home is adopted
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: 4242)

    home_tests._cli("stop", "--system")

    out = capsys.readouterr().out
    assert "Not writing the planned-stop marker" in out and "--run-as-user <account>" in out
    assert "manual equivalent; `" not in out and owner.UNKNOWN_ACCOUNT not in out.split("--run-as-user")[1]


def _uid_without_account() -> int:
    import pwd

    uid = 4_000_000_000
    while True:
        try:
            pwd.getpwuid(uid)
        except KeyError:
            return uid
        uid -= 1


@pytest.mark.parametrize("resolves", [True, False, "aliased"],
                         ids=["uid-with-account", "uid-without-account", "uid-whose-name-is-another-uid"])
def test_restart_of_a_unit_naming_a_numeric_uid_reaches_its_main_pid(service_account, monkeypatch, tmp_path,
                                                                    resolves):
    """systemd accepts a uid as ``User=``. With the operator's home exported, restart adopts the unit's
    home and compares the unit: a uid with a passwd entry is compared and regenerated as that uid (never
    the name NSS gives it), one without is left as installed. Either way restart goes on to the MainPID."""
    home_tests._install(False)
    uid = _uid_without_account() if resolves is False else 31415
    if resolves:  # a passwd entry under tmp_path: a real one would lead the command to a real home
        from tests.hermes_cli.test_gateway_installed_unit_account import _nss
        # "aliased": NSS names uid 31415 "shared-name", which is uid 27182
        # the account whose home the unit pins (a scratch dir), never a real passwd home
        _nss(monkeypatch, service_account.target_home.parent, forward_uid=27182 if resolves == "aliased" else 31415)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={home_tests.SERVICE_USER}\n", f"User={uid}\n"))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))  # exported, not cleared by sudo
    named = gw._system_service_identity  # the fixture's account; a uid is looked up for real
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: (
        account_identity(run_as_user) if run_as_user and run_as_user.isdigit() else named(run_as_user)))
    accounts, signalled = [], []
    generate = gw.generate_systemd_unit
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **k: accounts.append(k.get("run_as_user")) or generate(**k))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 5151)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: signalled.append(pid) and None)

    home_tests._cli("restart", "--system", "--yes")

    assert signalled == [5151]
    if resolves:
        assert set(accounts) == {str(uid)}
        assert f"User={uid}" in unit.read_text().splitlines()
    else:
        assert accounts == [] and unit.read_text() == before


def test_restart_settings_in_a_home_the_previous_owner_adopted_write_nothing(tmp_path, monkeypatch):
    """The previous owner judges an adopted home by ``User=`` alone (a ``DynamicUser=`` unit read as the
    uid it names, here this process's). Restart's drain-timeout read there must not save a copy of a
    broken config.yaml into that home."""
    home = (tmp_path / "svc-home").resolve()
    home.mkdir()
    (home / "config.yaml").write_text("gateway: [\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    operation: ContextVar[types.SimpleNamespace | None] = ContextVar("gateway_service_operation", default=None)
    operation.set(types.SimpleNamespace(foreign_homes={}, adopted=True))  # adopted, judged this process's
    _hold_previous_owner(monkeypatch, _operation=operation, foreign_service_home_account=lambda h: None)
    before = sorted(p.relative_to(home) for p in home.rglob("*"))

    gw._get_restart_drain_timeout()

    assert sorted(p.relative_to(home) for p in home.rglob("*")) == before


@pytest.mark.parametrize("verb", ["restart", "install"])
@pytest.mark.parametrize("who", ["this-uid", "uid-whose-name-is-another-uid", "uid-without-account"])
def test_a_numeric_user_line_publishes_the_launcher_by_uid(service_account, monkeypatch, capsys, verb, who):
    """A source install publishes the launcher for ``User=<uid>`` with that uid's entry (its group for the
    published files, never a name lookup of the digits) and goes on to the MainPID; a uid with no entry
    is left as installed and nothing is published."""
    from tests.hermes_cli.test_gateway_launcher_directories import _uid_named_like_another
    from tests.hermes_cli.test_source_launcher_publication import fixture_tree

    home_tests._install(False)
    account = service_account.target_home.parent
    uid = {"this-uid": os.geteuid(), "uid-whose-name-is-another-uid": 31415,
           "uid-without-account": _uid_without_account()}[who]
    if who != "uid-without-account":  # another uid gets a group that owns nothing in the fixture tree
        _uid_named_like_another(monkeypatch, account, uid, gid=os.getegid() if who == "this-uid" else 0)
    repo, _home, _interpreter = fixture_tree(account, monkeypatch)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={home_tests.SERVICE_USER}\n", f"User={uid}\n"))
    monkeypatch.setenv("HOME", str(service_account.caller_home.parent))
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr(gw, "PROJECT_ROOT", repo)
    monkeypatch.setattr(gw, "_prepare_service_launcher", home_tests._REAL_PREPARE_LAUNCHER)
    monkeypatch.setattr("hermes_cli._launchers.publishes_service_launcher", lambda root: True)
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: account_identity(run_as_user))
    chowned, signalled = [], []
    monkeypatch.setattr(os, "chown", lambda path, u, g: chowned.append((u, g)))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 5151)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: signalled.append(pid) and None)

    if verb == "restart":
        home_tests._cli("restart", "--system", "--yes")
        assert signalled == [5151]
    elif who == "uid-without-account":
        with pytest.raises(SystemExit):  # systemd could not start it either: refused before anything is written
            home_tests._cli("install", "--system", "--force", "--run-as-user", str(uid))
    else:
        home_tests._cli("install", "--system", "--force", "--run-as-user", str(uid))

    published = (repo / ".hermes" / "bin" / "hermes").exists()
    assert f"User={uid}" in unit.read_text().splitlines()
    assert published is (who != "uid-without-account")
    assert set(chowned) == ({(uid, os.getegid())} if who == "this-uid" else set())
    if who == "uid-without-account" and verb == "restart":  # exported home, no entry to remap: judged first
        assert "Refusing to rewrite" in capsys.readouterr().out  # before adopting, as start (and 3df5d8bd) did


@pytest.mark.parametrize("verb", ["stop", "restart", "status", "install"])
def test_a_unit_account_whose_group_has_no_entry(service_account, monkeypatch, tmp_path, capsys, verb):
    """``User=31415`` whose primary gid has no group entry: verbs that only read the account's home or uid
    reach systemd as before; the unit is never regenerated (``Group=`` cannot be rendered), with a note,
    and an install for that account is refused as for an unknown one."""
    import grp
    import subprocess as sp

    from tests.hermes_cli.test_gateway_installed_unit_account import _nss

    home_tests._install(False)
    _nss(monkeypatch, service_account.target_home.parent, forward_uid=31415)  # uid 31415, the unit's account home
    by_gid = grp.getgrgid
    gid = os.getgid()  # _nss's primary gid; here it has no group entry
    monkeypatch.setattr(grp, "getgrgid", lambda g: (_ for _ in ()).throw(KeyError(g)) if g == gid else by_gid(g))
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={home_tests.SERVICE_USER}\n", "User=31415\n"))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: account_identity(run_as_user))
    systemctl, signalled = [], []
    recorded = gw._run_systemctl
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **k: systemctl.append(args[0]) or recorded(args, **k))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 5151)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: signalled.append(pid) and None)
    monkeypatch.setattr(gw.subprocess, "run", lambda argv, **k: sp.CompletedProcess(argv, 0, "", ""))

    if verb == "install":  # a new unit for that account: refused before writing, as for an unknown account
        unit.unlink()
        for account, error in (("31415", "Unknown group"), ("no-such-account-xyz", "Unknown user")):
            with pytest.raises(ValueError, match=error):
                home_tests._cli("install", "--system", "--run-as-user", account)
            assert not unit.exists()
    else:
        home_tests._cli(verb, "--system", *(("--yes",) if verb == "restart" else ()))
        assert unit.read_text() == before

    out = capsys.readouterr().out
    assert {"stop": "stop" in systemctl, "restart": signalled == [5151], "status": bool(systemctl),
            "install": "enable" not in systemctl}[verb], (systemctl, signalled, out[-600:])
    if verb == "restart":
        assert "primary group has no group entry on this host, so it is left as installed" in out


@pytest.mark.parametrize("cause", ["no-group-entry", "no-passwd-entry"])
def test_an_install_over_a_unit_it_would_leave_as_installed_fails(service_account, monkeypatch, tmp_path, capsys,
                                                                    cause):
    """An unforced ``install --system`` over a unit whose account cannot be rendered here (its primary group
    has no entry, or the uid has no passwd entry) exits 1 with the note: no daemon-reload, no enable, no
    "updated" message, the unit unchanged. restart of the same unit still reaches its MainPID."""
    import grp

    from tests.hermes_cli.test_gateway_installed_unit_account import _nss

    home_tests._install(False)
    if cause == "no-group-entry":
        _nss(monkeypatch, tmp_path, forward_uid=31415)
        by_gid, gid = grp.getgrgid, os.getgid()
        monkeypatch.setattr(grp, "getgrgid", lambda g: (_ for _ in ()).throw(KeyError(g)) if g == gid else by_gid(g))
    uid = 31415 if cause == "no-group-entry" else _uid_without_account()
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={home_tests.SERVICE_USER}\n", f"User={uid}\n"))
    before = unit.read_bytes()
    monkeypatch.delenv("HERMES_HOME")  # sudo clears it: the unit's home is the one acted on
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: account_identity(run_as_user))
    systemctl, signalled = [], []
    recorded = gw._run_systemctl
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **k: systemctl.append(args[0]) or recorded(args, **k))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 5151)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: signalled.append(pid) and None)

    with pytest.raises(SystemExit) as refused:
        home_tests._cli("install", "--system")
    out = capsys.readouterr().out
    assert refused.value.code == 1 and "left as installed" in out and "definition updated" not in out
    assert not {"enable", "daemon-reload"} & set(systemctl) and unit.read_bytes() == before

    home_tests._cli("restart", "--system", "--yes")
    assert signalled == [5151] and unit.read_bytes() == before
