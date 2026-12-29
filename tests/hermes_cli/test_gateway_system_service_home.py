"""A root ``hermes gateway install|status --system`` for another account's unit leaves that account's home alone.

The system verbs adopt the unit's ``HERMES_HOME``; the dispatcher's follow-up steps (setup-choice
persistence after install, the per-profile config diagnostics after status) must not then load or
save config there as the invoking account.
"""

from __future__ import annotations

import argparse
import builtins
import json
import os
import shlex
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_constants
from hermes_cli import config
from hermes_cli import gateway as gw
from hermes_cli import gateway_service_owner as gso
from hermes_cli import gateway_service_writes
from hermes_cli.gateway_systemd_unit_text import unit_service_user
from hermes_cli.subcommands.gateway import build_gateway_parser

SERVICE_USER = "hermes-test-svc"
_REAL_PREPARE_LAUNCHER = gw._prepare_service_launcher
_REAL_RESTART_WAIT = gw._wait_for_systemd_service_restart

pytestmark = pytest.mark.platforms("linux")  # system units and the pwd account lookup are Linux-only


@pytest.fixture
def service_account(tmp_path, monkeypatch):
    """A scratch service account whose home has config.yaml and ``backups/config`` -> ``elsewhere/``."""
    caller_home = tmp_path / "root" / ".hermes"
    account = tmp_path / "account"
    target_home = account / ".hermes"
    elsewhere = tmp_path / "elsewhere"
    unit_dir = tmp_path / "units"
    for path in (caller_home, target_home / "backups", elsewhere, unit_dir):
        path.mkdir(parents=True)
    (target_home / "config.yaml").write_text("model: {default: x}\nmarker: benign\n", encoding="utf-8")
    os.symlink(elsewhere, target_home / "backups" / "config")
    monkeypatch.setenv("HOME", str(caller_home.parent))
    monkeypatch.setenv("HERMES_HOME", str(caller_home))
    for name in ("SUDO_USER", "SUDO_UID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gw, "_system_service_identity",
                        lambda run_as_user=None: (SERVICE_USER, SERVICE_USER, str(account), os.getuid()))
    monkeypatch.setattr(gw, "get_systemd_unit_path",
                        lambda system=False: unit_dir / ("hermes-gateway.service" if system else "user.service"))
    monkeypatch.setattr(gw, "_require_root_for_system_service", lambda action: None)
    disabled = []

    def systemctl(args, **kwargs):
        if args[0] == "disable":
            disabled.append(True)
        if args[0] == "is-enabled" and disabled:
            return subprocess.CompletedProcess(args, 1, "disabled\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(gw, "_run_systemctl", systemctl)
    monkeypatch.setattr(gw, "supports_systemd_services", lambda: True)
    # The service manager's User= (drop-ins included); None: the unit file's, as for a loaded unit.
    manager = SimpleNamespace(user=None, answers=True, dynamic="no")

    def show(props, **k):
        if not manager.answers or "User" not in props:
            return {}
        unit_user = gw._read_systemd_user_from_unit(unit_dir / "hermes-gateway.service") or ""
        return {"User": unit_user if manager.user is None else manager.user, "DynamicUser": manager.dynamic}

    monkeypatch.setattr(gw, "_systemctl_show", show)
    monkeypatch.setattr(gw, "find_gateway_pids", lambda *a, **k: [])
    monkeypatch.setattr(gw, "_prepare_service_launcher", lambda **k: None)
    monkeypatch.setattr(gw, "_wait_for_systemd_service_restart", lambda **k: True)
    monkeypatch.setattr(gw, "_ensure_system_service_linger", lambda *a, **k: None)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: caller_home)
    monkeypatch.setattr(gso, "refuse_service_write", lambda *a, **k: False)
    monkeypatch.setattr(gso, "refuse_foreign_systemd_unit", lambda *a, **k: None)
    # The verbs switch the process to this home; a thread an earlier file left running then loads config too
    # and would make folders here. A thread the verb itself starts still counts.
    earlier, ensure_home = frozenset(threading.enumerate()) - {threading.current_thread()}, config.ensure_hermes_home
    monkeypatch.setattr(config, "ensure_hermes_home",
                        lambda: None if threading.current_thread() in earlier else ensure_home())

    def snapshot():
        return (sorted(str(p.relative_to(account)) for p in account.rglob("*")), sorted(os.listdir(elsewhere)),
                (target_home / "config.yaml").read_text(encoding="utf-8"))

    return SimpleNamespace(caller_home=caller_home, target_home=target_home, snapshot=snapshot, manager=manager)


def _cli(*argv: str) -> None:
    """``hermes gateway <argv>`` through the registered parser and handler."""
    parser = argparse.ArgumentParser()
    build_gateway_parser(parser.add_subparsers(), cmd_gateway=gw.gateway_command,
                         cmd_proxy=gw.gateway_command, cmd_gateway_enroll=gw.gateway_command)
    args = parser.parse_args(["gateway", *argv])
    args.func(args)


def _install(start_now: bool) -> None:
    gw.gateway_command(SimpleNamespace(gateway_command="install", system=True, force=True,
                                       run_as_user=SERVICE_USER, start_now=start_now))


@pytest.mark.parametrize("start_now", [True, False], ids=["install-and-start", "install"])
def test_system_install_for_another_account_records_nothing_in_its_home(service_account, start_now):
    before = service_account.snapshot()

    _install(start_now)

    assert service_account.snapshot() == before


def test_system_reinstall_for_another_account_records_nothing_in_its_home(service_account, monkeypatch):
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    before = service_account.snapshot()

    _install(False)  # an existing unit: its HERMES_HOME is adopted before regeneration

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert service_account.snapshot() == before


@pytest.mark.parametrize("argv", [("status", "--system"), ("status",)],
                         ids=["status-system", "status-auto-selects-the-system-unit"])
def test_system_status_for_another_account_skips_the_config_loading_check(service_account, monkeypatch, capsys,
                                                                          argv):
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    before = service_account.snapshot()

    _cli(*argv)

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert service_account.snapshot() == before
    assert f"run `hermes gateway status` as {SERVICE_USER}" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [("uninstall", "--system", "--decline"),
                                  ("uninstall", "--system", "--keep-running", "--decline")],
                         ids=["uninstall-decline", "keep-running-decline"])
def test_system_uninstall_decline_for_another_account_saves_nothing_in_its_home(service_account, monkeypatch,
                                                                               capsys, argv):
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    before = service_account.snapshot()

    _cli(*argv)

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert service_account.snapshot() == before
    assert "Gateway service choice not saved" in capsys.readouterr().out


def _me() -> str:
    import pwd
    return pwd.getpwuid(os.geteuid()).pw_name


@pytest.mark.parametrize(
    ("unit_user", "manager_user", "checked"),
    [
        (_me, None, True),                           # named: this account
        (lambda: str(os.geteuid()), None, True),     # numeric: this account's uid
        (_me, SERVICE_USER, False),                  # a manager drop-in runs it as another account
        (lambda: None, "", False),                   # no User= anywhere, home is not this account's
    ],
    ids=["named-self", "numeric-self", "manager-override-foreign", "unknown-account-foreign-home"],
)
def test_status_judges_the_units_account_by_effective_identity(service_account, monkeypatch, unit_user,
                                                                manager_user, checked):
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    user = unit_user()
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f"User={user}\n" if user else ""))
    service_account.manager.user = manager_user
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    calls = []
    monkeypatch.setattr("hermes_cli.gateway_migrate.duplicate_credential_findings", lambda: calls.append(1) or [])

    _cli("status", "--system")

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert calls == ([1] if checked else [])


def test_reinstall_of_a_unit_naming_no_account_keeps_judging_by_the_callers_home(service_account, monkeypatch,
                                                                                   capsys):
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", ""))
    monkeypatch.delenv("HERMES_HOME")  # sudo strips it; the unit's home is adopted more than once
    before = service_account.snapshot()

    _cli("install", "--system", "--no-start-now")

    assert service_account.snapshot() == before
    assert "Gateway service choice not saved" in capsys.readouterr().out


def test_restart_all_in_the_service_homes_skips_the_api_port_wait_without_loading_its_config(service_account,
                                                                                             monkeypatch):
    target = service_account.target_home
    with (target / "config.yaml").open("a", encoding="utf-8") as fh:
        fh.write("platforms:\n  api_server:\n    enabled: true\n    port: 18765\n")
    (target / ".env").write_text("API_SERVER_PORT=18766\n", encoding="utf-8")
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(target))  # the host scope `--all` binds is the service home
    monkeypatch.setenv("API_SERVER_PORT", "18764")  # this account's own api_server
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.get_default_hermes_root", lambda: target)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: None)
    monkeypatch.setattr(gw, "kill_gateway_processes", lambda **k: 0)
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: True)
    monkeypatch.setattr(gw, "_discard_dead_host_record", lambda: None)
    monkeypatch.setattr("gateway.restart_notice.write_planned_restart_marker", lambda *a, **k: None)
    waited, loads = [], []
    monkeypatch.setattr(gw, "_wait_for_tcp_port_free", lambda host, port, **k: waited.append(port) or True)
    real_loader = gw.load_gateway_config
    monkeypatch.setattr(gw, "load_gateway_config",
                        lambda **k: loads.append(hermes_constants.get_hermes_home()) or real_loader(**k))
    before = service_account.snapshot()

    _cli("restart", "--all", "--system", "--yes")

    assert waited == []
    assert loads == []
    assert service_account.snapshot() == before


def test_restart_all_on_a_unit_naming_no_account_judges_by_the_callers_home(service_account, monkeypatch):
    target = service_account.target_home
    real_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "gateway.platforms.api_server" and gso.adopted_foreign_service_account():
            pytest.fail("foreign-home restart imported the API adapter before skipping its port wait")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    with (target / "config.yaml").open("a", encoding="utf-8") as fh:
        fh.write("platforms:\n  api_server:\n    enabled: true\n    port: 18765\n")
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", ""), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.get_default_hermes_root", lambda: target)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: None)
    monkeypatch.setattr(gw, "kill_gateway_processes", lambda **k: 0)
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: True)
    monkeypatch.setattr(gw, "_discard_dead_host_record", lambda: None)
    monkeypatch.setattr("gateway.restart_notice.write_planned_restart_marker", lambda *a, **k: None)
    waited, loads = [], []
    monkeypatch.setattr(gw, "_wait_for_tcp_port_free", lambda host, port, **k: waited.append(port) or True)
    real_loader = gw.load_gateway_config
    monkeypatch.setattr(gw, "load_gateway_config",
                        lambda **k: loads.append(hermes_constants.get_hermes_home()) or real_loader(**k))
    before = service_account.snapshot()

    _cli("restart", "--all", "--system", "--yes")

    assert waited == []
    assert loads == []
    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert service_account.snapshot() == before


def _restart_live_service(service_account, monkeypatch, config_text: str, **env: str) -> list[float]:
    """``restart --system`` against a live service gateway whose home holds *config_text*, with *env*
    set after the install; returns the drain budgets the graceful restart waited with."""
    _install(False)
    (service_account.target_home / "config.yaml").write_text(config_text, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name in ("HERMES_RESTART_DRAIN_TIMEOUT", "HERMES_RESTART_AFTER_TURN_TIMEOUT", "HERMES_CRON_DRAIN_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 4242)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: None)
    budgets = []
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1", lambda pid, budget, **k: budgets.append(budget) or True)

    _cli("restart", "--system", "--yes")

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    return budgets


def test_live_restart_with_a_broken_service_config_copies_nothing_into_its_home(service_account, monkeypatch):
    before = service_account.snapshot()[:2]

    budgets = _restart_live_service(service_account, monkeypatch, "agent: [\n")

    assert service_account.snapshot()[:2] == before  # no corrupt-config copy through backups/config
    assert budgets == [gw._get_restart_exit_wait_budget()]  # this account's (default) budget


def test_live_restart_waits_with_the_service_homes_drain_timeout(service_account, monkeypatch):
    budgets = _restart_live_service(service_account, monkeypatch, "agent:\n  restart_drain_timeout: 5000\n")

    assert len(budgets) == 1 and budgets[0] >= 5000


def _select_remote_config_backend(monkeypatch) -> dict[str, str]:
    """The bundled remote config backend with its default credentials and no network; returns the env
    that selects it."""
    from plugins.config_backends.remote import client

    for name in [n for n in os.environ if "TOKEN_URL" in n]:
        monkeypatch.delenv(name)
    monkeypatch.setattr(client, "request", lambda *a, **k: pytest.fail("unexpected network request"))
    return {"HERMES_CONFIG_BACKEND": "remote", "HERMES_CONFIG_INSTANCE_ID": "test-instance"}


def test_live_restart_reads_the_service_homes_local_config_under_a_remote_backend(service_account, monkeypatch):
    env = _select_remote_config_backend(monkeypatch)
    before = service_account.snapshot()[:2]

    budgets = _restart_live_service(service_account, monkeypatch, "agent:\n  restart_drain_timeout: 5000\n", **env)

    assert service_account.snapshot()[:2] == before  # no auth.lock or other file in the service home
    assert len(budgets) == 1 and budgets[0] >= 5000


def test_system_unit_for_another_uid_reads_its_watchdog_from_the_local_file_under_a_remote_backend(
        service_account, monkeypatch):
    caller_profile = service_account.caller_home / "profiles" / "named"  # a profile the remote backend serves
    caller_profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(caller_profile))
    target = service_account.target_home / "profiles" / "named"
    target.mkdir(parents=True)
    (target / "config.yaml").write_text("gateway:\n  systemd_watchdog_seconds: 90\n", encoding="utf-8")
    account_dir = str(service_account.target_home.parent)
    monkeypatch.setattr(gw, "_system_service_identity",
                        lambda run_as_user=None: (SERVICE_USER, SERVICE_USER, account_dir, os.geteuid() + 1))
    monkeypatch.setenv("HERMES_RESTART_DRAIN_TIMEOUT", "60")  # this account's timeouts come from env, not config
    monkeypatch.setenv("HERMES_CRON_DRAIN_TIMEOUT", "60")
    for name, value in _select_remote_config_backend(monkeypatch).items():
        monkeypatch.setenv(name, value)
    before = service_account.snapshot()

    unit = gw.generate_systemd_unit(system=True, run_as_user=SERVICE_USER)

    assert service_account.snapshot() == before
    assert "WatchdogSec=90s" in unit


def test_system_status_for_another_account_reads_no_profile_config_under_a_remote_backend(service_account,
                                                                                         monkeypatch, capsys):
    _install(False)
    named = service_account.target_home / "profiles" / "other"
    named.mkdir(parents=True)
    (named / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    for name, value in _select_remote_config_backend(monkeypatch).items():
        monkeypatch.setenv(name, value)
    before = service_account.snapshot()

    _cli("status", "--system")

    assert service_account.snapshot() == before  # no auth.lock in the service home or its profiles
    assert f"run `hermes gateway status` as {SERVICE_USER}" in capsys.readouterr().out


def test_system_status_for_another_account_skips_standalone_reason_profile_scan(
        service_account, monkeypatch, capsys):
    from gateway.status import _get_process_start_time

    _install(False)
    named = service_account.target_home / "profiles" / "other"
    named.mkdir(parents=True)
    (named / "config.yaml").write_text("gateway:\n  standalone: false\n", encoding="utf-8")
    (service_account.target_home / "gateway_state.json").write_text(
        json.dumps({
            "gateway_state": "running",
            "pid": os.getpid(),
            "start_time": _get_process_start_time(os.getpid()),
            "multiplex_standalone_reason": "duplicate bot credentials",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    for name, value in _select_remote_config_backend(monkeypatch).items():
        monkeypatch.setenv(name, value)
    before = service_account.snapshot()

    _cli("status", "--system")

    assert service_account.snapshot() == before  # no auth.lock in profiles/other
    assert f"run `hermes gateway status` as {SERVICE_USER}" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [("start", "--all", "--system"), ("stop", "--all", "--system"),
                                  ("restart", "--all", "--system", "--yes")], ids=["start", "stop", "restart"])
def test_all_verbs_return_with_the_callers_home_not_the_host_scopes(service_account, monkeypatch, argv):
    target = service_account.target_home
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.get_default_hermes_root", lambda: target)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: None)
    monkeypatch.setattr(gw, "kill_gateway_processes", lambda **k: 0)
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: True)
    monkeypatch.setattr(gw, "_discard_dead_host_record", lambda: None)
    monkeypatch.setattr("gateway.restart_notice.write_planned_restart_marker", lambda *a, **k: None)

    _cli(*argv)

    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)
    assert hermes_constants.get_hermes_home_override() is None


def test_a_later_user_unit_command_at_a_once_adopted_home_records_and_checks(service_account, monkeypatch):
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    _cli("status", "--system")  # adopts the service account's home for that command
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    gw.get_systemd_unit_path(system=True).unlink()
    for name in ("_preflight_user_systemd", "_ensure_linger_enabled"):
        monkeypatch.setattr(gw, name, lambda *a, **k: None)
    calls = []
    monkeypatch.setattr("hermes_cli.gateway_migrate.duplicate_credential_findings", lambda: calls.append(1) or [])

    _cli("install", "--force", "--no-start-now")
    _cli("status")

    assert os.environ["HERMES_HOME"] == str(service_account.target_home)
    assert "service_install_choice: install" in (service_account.target_home / "config.yaml").read_text()
    assert calls == [1]


def _wizard_gateway_section(monkeypatch, *, running: bool) -> tuple[list, list]:
    """``hermes setup gateway`` under sudo (HERMES_HOME stripped) with only the system unit installed;
    returns the home each config save went to and the home each service step ran with."""
    from hermes_cli import config_backups, setup

    _install(False)
    monkeypatch.delenv("HERMES_HOME")
    systemctl = gw._run_systemctl
    during = []  # the home each service step ran with

    def ctl(args, **kwargs):
        if args[0] == "is-active":
            return subprocess.CompletedProcess(args, 0 if running else 3, "active\n" if running else "inactive\n", "")
        if args[0] in ("start", "restart"):
            during.append((args[0], hermes_constants.get_hermes_home()))
        return systemctl(args, **kwargs)

    monkeypatch.setattr(gw, "_run_systemctl", ctl)
    monkeypatch.setattr(gw, "_system_scope_wizard_would_need_root", lambda: False)
    monkeypatch.setattr(gw, "_served_profile_needs_no_service", lambda: False)
    monkeypatch.setattr(gw, "_all_platforms", lambda **k: [{"emoji": "", "label": "Demo"}])
    monkeypatch.setattr(gw, "_platform_status", lambda *a, **k: "configured")
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: None)
    monkeypatch.setattr("gateway.status.get_running_pid",
                        lambda *a, **k: during.append(("pid", hermes_constants.get_hermes_home())) and None)
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    for name, value in (("prompt_checklist", []), ("prompt_yes_no", True), ("get_env_value", None),
                        ("is_interactive_stdin", True), ("ensure_hermes_home", None), ("load_config", {})):
        monkeypatch.setattr(setup, name, lambda *a, _v=value, **k: _v)
    monkeypatch.setattr(config_backups, "backup_config", lambda *a, **k: None)
    saved = []
    monkeypatch.setattr(setup, "save_config", lambda config: saved.append(hermes_constants.get_hermes_home()))

    setup.run_setup_wizard(SimpleNamespace(section="gateway"))

    return saved, during


@pytest.mark.parametrize("running", [False, True], ids=["starts-stopped-service", "restarts-running-service"])
def test_setup_gateway_saves_the_callers_config_in_the_callers_home(service_account, monkeypatch, running):
    saved, during = _wizard_gateway_section(monkeypatch, running=running)

    target = service_account.target_home
    assert during == ([("pid", target), ("restart", target)] if running else [("start", target)])
    assert saved == [service_account.caller_home]
    assert "HERMES_HOME" not in os.environ


@pytest.mark.parametrize("running", [False, True], ids=["starts-stopped-service", "restarts-running-service"])
def test_gateway_setup_wizard_runs_for_the_callers_home_after_a_named_profiles_service_call(
        service_account, monkeypatch, running):
    """``hermes gateway setup`` under sudo where the system unit runs another account's named profile,
    with the remote config backend: the platform loop and post-setup checks after the wizard's
    start/restart run for the caller's home, and nothing is created in the service account's tree."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    named = service_account.target_home / "profiles" / "named"
    named.mkdir(parents=True)
    (named / "config.yaml").write_text("model: {default: x}\n", encoding="utf-8")
    unit.write_text(unit.read_text().replace(f"HERMES_HOME={service_account.target_home}",
                                             f"HERMES_HOME={named}"))
    for name, value in _select_remote_config_backend(monkeypatch).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("HERMES_HOME")  # sudo strips it
    systemctl, active, homes = gw._run_systemctl, [running], []

    def ctl(args, **kwargs):
        if args[0] == "is-active":
            return subprocess.CompletedProcess(args, 0 if active[0] else 3, "active\n" if active[0] else "inactive\n", "")
        if args[0] in ("start", "restart"):
            active[0] = True
            homes.append((args[0], hermes_constants.get_hermes_home()))
        return systemctl(args, **kwargs)

    real_served_check = gw._served_profile_needs_no_service
    monkeypatch.setattr(gw, "_served_profile_needs_no_service",
                        lambda: homes.append(("post-setup", hermes_constants.get_hermes_home())) or real_served_check())
    monkeypatch.setattr(gw, "_run_systemctl", ctl)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: None)
    monkeypatch.setattr(gw, "_system_scope_wizard_would_need_root", lambda: False)
    monkeypatch.setattr(gw, "_all_platforms", lambda **k: [{"key": "demo", "emoji": "", "label": "Demo"}])
    monkeypatch.setattr(gw, "_platform_status", lambda *a, **k: "configured")
    monkeypatch.setattr(gw, "prompt_choice", lambda question, items, default: len(items) - 1)  # "Done"
    monkeypatch.setattr(gw, "prompt_yes_no", lambda *a, **k: True)
    before = service_account.snapshot()

    _cli("setup")

    caller = service_account.caller_home
    assert homes == ([("post-setup", caller), ("restart", named)] if running
                     else [("start", named), ("post-setup", caller), ("restart", named)])
    assert "HERMES_HOME" not in os.environ
    assert service_account.snapshot() == before  # no auth.lock in the named profile's home


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="as root the removal would run the real systemctl")
def test_uninstall_leaves_the_callers_home_after_checking_the_system_unit(service_account, monkeypatch):
    from hermes_cli import uninstall

    _install(False)
    monkeypatch.delenv("HERMES_HOME")

    uninstall._remove_systemd_gateway()  # non-root: checks the system unit, then skips its removal

    assert "HERMES_HOME" not in os.environ


def _draining_on_cron_job(home: Path) -> None:
    """The service home's gateway is draining on a cron job; the home has no cron store."""
    import json
    from datetime import UTC, datetime

    (home / "gateway_state.json").write_text(json.dumps({
        "pid": 4242, "gateway_state": "draining", "updated_at": datetime.now(UTC).isoformat(),
        "active_work": [{"kind": "cron", "job_id": "nightly"}]}), encoding="utf-8")


def test_status_of_a_draining_service_names_its_cron_job_without_touching_the_cron_store(service_account,
                                                                                       monkeypatch, capsys):
    _install(False)
    _draining_on_cron_job(service_account.target_home)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    before = service_account.snapshot()

    _cli("status", "--system")

    assert "cron job nightly" in capsys.readouterr().out
    assert service_account.snapshot() == before
    assert not (service_account.target_home / "cron").exists()


def test_restart_left_pending_names_the_services_cron_job_without_touching_the_cron_store(service_account,
                                                                                        monkeypatch, capsys):
    from hermes_cli import update_cmd_drain_report

    _install(False)
    _draining_on_cron_job(service_account.target_home)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: None)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: 1)
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: 4242)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid, **k: None)
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1", lambda pid, budget, **k: False)
    monkeypatch.setattr(update_cmd_drain_report, "restart_left_pending", lambda *a, **k: True)
    before = service_account.snapshot()

    _cli("restart", "--system", "--yes")

    assert "cron job nightly" in capsys.readouterr().out
    assert service_account.snapshot() == before
    assert not (service_account.target_home / "cron").exists()


def _owned_by_another_uid(monkeypatch) -> None:
    """This process runs as a uid other than the one owning the scratch homes (root's view of them)."""
    real = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: real + 1)


@pytest.mark.parametrize("verb,confirm", [("restart", False), ("restart", True), ("stop", False)],
                         ids=["restart-refused", "restart-confirmed", "stop-refused"])
def test_live_work_preflight_names_the_services_cron_job_without_touching_the_cron_store(
        service_account, monkeypatch, capsys, verb, confirm):
    """The preflight reads the unit's pinned home before any adoption (HERMES_HOME unset under sudo)."""
    from gateway import control_socket

    _install(False)
    target = service_account.target_home
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setattr(gso, "foreign_systemd_unit_home", lambda system: None)
    monkeypatch.setattr(control_socket, "query_gateway_control", lambda home, verb, **kw: (
        {"active_agents": 1, "active_work": [{"kind": "cron", "job_id": "nightly"}]}
        if home == target and verb == "active-work" else None))
    before = service_account.snapshot()
    if confirm:
        restarted = []
        monkeypatch.setattr(gw, "systemd_restart", lambda system: restarted.append(system))
        _cli(verb, "--system", "--yes")
        assert restarted == [True]
    else:
        with pytest.raises(SystemExit) as exit_info:
            _cli(verb, "--system")
        assert exit_info.value.code == 1

    assert "cron job nightly" in capsys.readouterr().out
    assert service_account.snapshot() == before


def _cron_store(home: Path, raw: str) -> Path:
    store = home / "cron"
    store.mkdir(parents=True)
    (store / "jobs.json").write_text(raw, encoding="utf-8")
    return store


_BARE_LIST = '[{"id": "nightly", "name": "Daily Summary"}]'  # a bare list: the loader rewraps it


def _describe_nightly(home: Path) -> str:
    from hermes_cli.update_cmd_drain_report import describe_active_work_unit

    return describe_active_work_unit({"kind": "cron", "job_id": "nightly"}, home)


def test_this_accounts_cron_store_names_the_job_through_its_loader(tmp_path):
    store = _cron_store(tmp_path, _BARE_LIST)

    assert _describe_nightly(tmp_path).startswith("cron job nightly (Daily Summary)")
    assert (store / "jobs.json").read_text(encoding="utf-8") != _BARE_LIST  # normalized, as before
    assert (store / "output").is_dir()


@pytest.mark.parametrize("layout", ["another-uid", "another-uid-no-store", "cron-dir-link", "jobs-file-link"])
def test_a_cron_store_this_account_does_not_own_is_named_by_id_and_left_alone(tmp_path, monkeypatch, layout):
    """Another uid's home, or this account's home whose store is redirected by a link: the job id only,
    nothing opened or created there and nothing read through the link."""
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    home.mkdir()
    unrelated = _cron_store(elsewhere, '[{"id": "nightly", "name": "Unrelated marker"}]')
    if layout == "another-uid":
        _cron_store(home, _BARE_LIST)
        _owned_by_another_uid(monkeypatch)
    elif layout == "another-uid-no-store":  # the loader would create cron/ and cron/output/
        _owned_by_another_uid(monkeypatch)
    elif layout == "cron-dir-link":
        (home / "cron").symlink_to(unrelated)
    else:
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").symlink_to(unrelated / "jobs.json")
    loads = []
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: loads.append(1) or [])
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    assert _describe_nightly(home) == "cron job nightly in-process"
    assert loads == []
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == before


def test_live_work_preflight_classifies_a_unit_home_that_is_also_the_callers_selected_home(
        service_account, monkeypatch, capsys):
    """The caller selected the unit's pinned home itself (a directory it owns); the unit's User= is
    another account. The candidate list holds the path once, and its job is still named by id."""
    from gateway import control_socket

    _install(False)
    target = service_account.target_home
    monkeypatch.setenv("HERMES_HOME", str(target))
    monkeypatch.setattr(gso, "foreign_systemd_unit_home", lambda system: None)
    monkeypatch.setattr(control_socket, "query_gateway_control", lambda home, verb, **kw: (
        {"active_agents": 1, "active_work": [{"kind": "cron", "job_id": "nightly"}]}
        if home == target and verb == "active-work" else None))
    loads = []
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: loads.append(1) or [])
    before = service_account.snapshot()

    with pytest.raises(SystemExit) as exit_info:
        _cli("restart", "--system")

    assert exit_info.value.code == 1
    assert "cron job nightly in-process" in capsys.readouterr().out
    assert loads == []
    assert service_account.snapshot() == before


@pytest.mark.parametrize("answering", ["pinned", "regenerated"])
def test_live_work_preflight_classifies_the_installed_units_pinned_home_not_a_regenerated_ones(
        service_account, monkeypatch, capsys, answering):
    """The installed unit names another account but pins the caller's selected default home. A unit
    generated now would pin that account's default home instead; the preflight still judges the pinned one."""
    from gateway import control_socket

    _install(False)
    selected = service_account.caller_home
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(str(service_account.target_home), str(selected)))
    monkeypatch.setenv("HERMES_HOME", str(selected))
    monkeypatch.setattr(gso, "foreign_systemd_unit_home", lambda system: None)
    assert gso.service_home_for_unit(unit, True) == service_account.target_home  # the two paths differ
    live = selected if answering == "pinned" else service_account.target_home  # the gateway that answers
    monkeypatch.setattr(control_socket, "query_gateway_control", lambda home, verb, **kw: (
        {"active_agents": 1, "active_work": [{"kind": "cron", "job_id": "nightly"}]}
        if home == live and verb == "active-work" else None))
    loads = []
    monkeypatch.setattr("cron.jobs.load_jobs", lambda: loads.append(1) or [])

    with pytest.raises(SystemExit) as exit_info:
        _cli("restart", "--system")

    assert exit_info.value.code == 1
    assert "cron job nightly in-process" in capsys.readouterr().out
    assert loads == []


def _without_unit_user(monkeypatch=None) -> None:
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", ""))


def _live_stop(service_account, monkeypatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: 4242)  # the live gateway
    _cli("stop", "--system")


def test_live_stop_leaves_the_planned_stop_marker_to_the_service_account(service_account, monkeypatch, capsys):
    from gateway import status

    _install(False)
    before = service_account.snapshot()

    _live_stop(service_account, monkeypatch)

    assert service_account.snapshot() == before
    assert not (service_account.target_home / status._PLANNED_STOP_MARKER_FILENAME).exists()
    assert f"ExecStop= writes it as {SERVICE_USER}" in capsys.readouterr().out
    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)


@pytest.mark.parametrize("manager_user", [None, "", lambda: str(os.geteuid())],
                         ids=["root-no-user-anywhere", "root-manager-reports-no-user", "manager-reports-this-uid"])
def test_live_stop_of_this_accounts_service_writes_the_marker_as_this_process(service_account, monkeypatch,
                                                                             manager_user):
    """systemd runs a unit whose effective ``User=`` is empty as root: root stopping it writes the
    marker, as before, and so does the account systemd reports the unit runs as. The manager's
    ``User=`` wins over the unit file's."""
    from gateway import status

    _install(False)
    if manager_user is None:
        _without_unit_user()
    if callable(manager_user):
        manager_user = manager_user()
    else:
        monkeypatch.setattr(os, "geteuid", lambda: 0)  # root runs the verb
    service_account.manager.user = manager_user

    _live_stop(service_account, monkeypatch)

    assert (service_account.target_home / status._PLANNED_STOP_MARKER_FILENAME).is_file()


@pytest.mark.parametrize("unit_user", [None, "root", lambda: str(os.geteuid())],
                         ids=["no-user", "root", "this-account"])
@pytest.mark.parametrize("manager", ["no-answer", "dynamic-user"])
def test_a_unit_whose_account_systemd_did_not_confirm_gets_no_writes_in_its_home(service_account, monkeypatch,
                                                                              unit_user, manager):
    """A drop-in may name any account: without the manager's answer the unit file's ``User=`` does not
    let this process write there, whatever it names."""
    from gateway import status

    _install(False)
    user = unit_user() if callable(unit_user) else unit_user
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f"User={user}\n" if user else ""))
    if manager == "no-answer":
        service_account.manager.answers = False
    else:
        service_account.manager.user, service_account.manager.dynamic = "", "yes"
    pid_file = service_account.target_home / "gateway.pid"
    pid_file.write_text('{"pid": 4194000}', encoding="utf-8")  # no gateway holds the home's lock
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr(gso, "unit_belongs_to_caller", lambda *a, **k: True)

    _cli("restart", "--system", "--yes")
    assert pid_file.read_text(encoding="utf-8") == '{"pid": 4194000}'

    _live_stop(service_account, monkeypatch)
    assert not (service_account.target_home / status._PLANNED_STOP_MARKER_FILENAME).exists()


@pytest.mark.parametrize("failure", ["exit-status", "timeout"])
@pytest.mark.parametrize("argv", [("stop", "--system"), ("stop", "--all", "--system", "--yes"),
                                  ("restart", "--all", "--system", "--yes")], ids=["stop", "stop-all", "restart-all"])
def test_an_unconfirmed_service_stop_leaves_the_service_accounts_gateway_to_systemd(
        service_account, monkeypatch, capsys, argv, failure):
    from gateway import status

    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.get_default_hermes_root",
                        lambda: service_account.caller_home)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: None)
    systemctl = gw._run_systemctl

    def failing_stop(args, **kwargs):
        if args[0] == "stop":
            raise (subprocess.TimeoutExpired(args, 90) if failure == "timeout" else
                   subprocess.CalledProcessError(1, args))
        return systemctl(args, **kwargs)

    monkeypatch.setattr(gw, "_run_systemctl", failing_stop)
    monkeypatch.setattr(status, "get_running_pid", lambda *a, **k: 4242)
    monkeypatch.setattr(gw, "stop_profile_gateway", lambda: pytest.fail("manual stop in the service's home"))
    monkeypatch.setattr(gw, "kill_gateway_processes", lambda **kw: pytest.fail("manual stop after the service's"))

    with pytest.raises(SystemExit) as exit_info:
        _cli(*argv)

    assert exit_info.value.code == 1
    assert "no safe manual stop" in capsys.readouterr().out
    assert not (service_account.target_home / status._PLANNED_STOP_MARKER_FILENAME).exists()


def _restart_all(service_account, monkeypatch) -> None:
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.get_default_hermes_root",
                        lambda: service_account.target_home)
    monkeypatch.setattr(gw, "_host_multiplexer_for_all_verb", lambda: None)
    monkeypatch.setattr(gw, "kill_gateway_processes", lambda **k: 0)
    monkeypatch.setattr(gw, "_discard_dead_host_record", lambda: None)
    _cli("restart", "--all", "--system", "--yes")


def test_restart_all_leaves_the_online_notice_marker_out_of_the_service_home(service_account, monkeypatch,
                                                                            capsys):
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: True)

    _restart_all(service_account, monkeypatch)

    assert not (service_account.target_home / ".restart_pending.json").exists()
    assert "starts without its online notice" in capsys.readouterr().out


def test_restart_all_waits_without_removing_the_service_homes_stale_pid_file(service_account, monkeypatch):
    pid_file = service_account.target_home / "gateway.pid"
    pid_file.write_text('{"pid": 4194000}', encoding="utf-8")  # no gateway holds the home's lock

    _restart_all(service_account, monkeypatch)  # the real exit wait

    assert pid_file.read_text(encoding="utf-8") == '{"pid": 4194000}'
    assert not (service_account.target_home / "gateway.lock").exists()


@pytest.mark.parametrize("real_wait", [False, True], ids=["restart", "restart-and-its-relaunch-wait"])
def test_restart_leaves_a_stale_pid_file_in_the_service_home_to_the_service(service_account, monkeypatch,
                                                                             capsys, real_wait):
    _install(False)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    if real_wait:
        monkeypatch.setattr(gw, "_wait_for_systemd_service_restart", _REAL_RESTART_WAIT)
        monkeypatch.setattr(gw, "_systemd_restart_wait_timeout", lambda **k: 0.05)
        monkeypatch.setattr(gw.time, "sleep", lambda seconds: None)
    pid_file = service_account.target_home / "gateway.pid"
    pid_file.write_text('{"pid": 4194000}', encoding="utf-8")  # no gateway holds the home's lock

    _cli("restart", "--system", "--yes")

    assert pid_file.read_text(encoding="utf-8") == '{"pid": 4194000}'
    out = capsys.readouterr().out
    assert f"{SERVICE_USER}'s gateway replaces it" in out
    assert shlex.split(out.split("To do it now, run `")[1].split("`")[0]) == [
        "sudo", "-u", SERVICE_USER, "--", "rm", "--", str(pid_file)]
    assert os.environ["HERMES_HOME"] == str(service_account.caller_home)


def test_restart_of_a_unit_naming_no_account_still_clears_a_stale_pid_file(service_account, monkeypatch):
    """systemd runs a unit without ``User=`` as root: root clears its stale PID file as before."""
    _install(False)
    _without_unit_user()
    monkeypatch.setattr(os, "geteuid", lambda: 0)  # root runs the verb
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr(gso, "unit_belongs_to_caller", lambda *a, **k: True)
    pid_file = service_account.target_home / "gateway.pid"
    pid_file.write_text('{"pid": 4194000}', encoding="utf-8")

    _cli("restart", "--system", "--yes")

    assert not pid_file.exists()


@pytest.mark.parametrize("line", ["user=" + SERVICE_USER, "DynamicUser=yes\nUser=" + SERVICE_USER, None],
                         ids=["unreadable-user-line", "dynamic-user", "another-installs-home"])
def test_restart_of_a_unit_it_will_not_rewrite_reads_the_pid_in_that_units_home(service_account, monkeypatch, tmp_path,
                                                                             line):
    """A refused rewrite must not leave the PID read in the caller's home (another gateway may run there).
    An outdated unit pinning another install's home is judged against the caller's home, as start does."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    home = service_account.target_home if line else tmp_path / "other-install" / ".hermes"
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", (line or f"User={SERVICE_USER}") + "\n")
                    .replace(str(service_account.target_home), str(home)).replace("Description=", "Description=old "))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    homes = []
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: homes.append(os.environ["HERMES_HOME"]))
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda **k: None)

    _cli("restart", "--system", "--yes")

    assert homes and set(homes) == {str(home)}
    assert unit.read_text() == before


def test_an_adopted_home_keeps_its_account_when_its_link_is_retargeted(service_account, monkeypatch, tmp_path):
    """The service home is a link, pointed elsewhere after adoption: the skip stays with the home as
    adopted."""
    from gateway import status

    _install(False)
    target = service_account.target_home
    real = target.parent / "real-home"
    target.rename(real)
    target.symlink_to(real)
    elsewhere = tmp_path / "elsewhere-home"
    elsewhere.mkdir()
    sync = gw._sync_hermes_home_from_systemd_unit

    def sync_then_retarget(*args, **kwargs):
        result = sync(*args, **kwargs)
        target.unlink()
        target.symlink_to(elsewhere)
        return result

    monkeypatch.setattr(gw, "_sync_hermes_home_from_systemd_unit", sync_then_retarget)

    _live_stop(service_account, monkeypatch)

    assert not (elsewhere / status._PLANNED_STOP_MARKER_FILENAME).exists()
    assert not (real / status._PLANNED_STOP_MARKER_FILENAME).exists()


def _publishing_launchers(service_account, monkeypatch, tmp_path, *, tree: Path | None = None):
    """A source checkout and runtime store as the system unit's launcher publication finds them: in the
    service account's home (remapped from this account's), or at *tree*. The service account resolves
    to another uid. Returns the checkout and the chown calls this process made."""
    import pwd
    import shutil

    from tests.hermes_cli.test_source_launcher_publication import fixture_tree

    account = service_account.target_home.parent
    uid, gid = os.geteuid() + 1, 0o7654321  # a group no directory here has
    real_getpwnam = pwd.getpwnam
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(
        pw_name=name, pw_uid=uid, pw_gid=gid, pw_dir=str(account)) if name == SERVICE_USER else real_getpwnam(name))
    repo, _home, _interpreter = fixture_tree(account, monkeypatch)  # store: the service home's tools/
    if tree is not None:
        repo, home, _interpreter = fixture_tree(tree, monkeypatch)
        shutil.copytree(home / "tools", service_account.caller_home / "tools")  # this process's runtime store
    monkeypatch.setenv("HOME", str(service_account.caller_home.parent))
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr(gw, "_prepare_service_launcher", _REAL_PREPARE_LAUNCHER)
    monkeypatch.setattr(gw, "PROJECT_ROOT", repo if tree else service_account.caller_home.parent / repo.name)
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: (
        SERVICE_USER, SERVICE_USER, str(account), uid))
    monkeypatch.setattr("hermes_cli._launchers.publishes_service_launcher", lambda root: True)
    chowns = []
    monkeypatch.setattr(os, "chown", lambda *a, **k: chowns.append(a))
    return repo, chowns


@pytest.mark.parametrize("published", [False, True], ids=["no-launcher-yet", "launcher-present"])
def test_system_install_leaves_the_launcher_in_a_tree_the_service_account_can_change(
        service_account, monkeypatch, tmp_path, capsys, published):
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path)
    repo.chmod(0o777)  # the service account can write the checkout
    launcher = repo / ".hermes" / "bin" / "hermes"
    if published:
        launcher.parent.mkdir(parents=True)
        launcher.write_text("#!/bin/sh\n# published by the service account\n", encoding="utf-8")

    if published:
        _install(False)
        assert launcher.read_text(encoding="utf-8").endswith("by the service account\n")
        assert sorted(p.name for p in launcher.parent.iterdir()) == ["hermes"]
    else:
        with pytest.raises(RuntimeError, match=f"sudo -u {SERVICE_USER} "):
            _install(False)
        assert not (repo / ".hermes").exists()
    assert chowns == []
    assert published is (f"run `sudo -u {SERVICE_USER} " in capsys.readouterr().out)


def test_system_install_publishes_into_a_tree_only_this_process_controls(service_account, monkeypatch, tmp_path):
    """A checkout the service account cannot change (an administrator's shared install) is published
    as before, and left this process's: chowning it to the account would hand it the next publication."""
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    repo.chmod(0o755)

    _install(False)

    assert sorted(p.name for p in (repo / ".hermes" / "bin").iterdir()) == ["hermes", "hermes-acp"]
    assert chowns == []


def _same_uid_unit_with_a_broken_config(service_account) -> None:
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f"User={os.geteuid()}\n"))
    (service_account.target_home / "config.yaml").write_text("agent: [\n", encoding="utf-8")


@pytest.mark.parametrize("answer", ["no-answer", "dynamic-user", "no-dynamic-user-in-reply"])
def test_status_without_a_complete_manager_answer_leaves_the_unit_home_alone(service_account, monkeypatch,
                                                                            answer):
    """The unit file names this account, but systemd did not confirm it (no answer, ``DynamicUser=``,
    or a reply without ``DynamicUser``): the config diagnostics treat the home as another account's and
    write no skeleton or parse-error copy there."""
    _same_uid_unit_with_a_broken_config(service_account)
    if answer == "no-answer":
        service_account.manager.answers = False
    elif answer == "dynamic-user":
        service_account.manager.user, service_account.manager.dynamic = str(os.geteuid()), "yes"
    else:
        monkeypatch.setattr(gw, "_systemctl_show",
                            lambda props, **k: {"User": str(os.geteuid())} if "User" in props else {})
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    before = service_account.snapshot()

    _cli("status", "--system")

    assert service_account.snapshot() == before


@pytest.mark.parametrize("which", ["confirmed-this-uid", "unconfirmed-own-home"])
def test_a_unit_running_as_this_account_keeps_its_planned_stop_marker(service_account, monkeypatch, which):
    from gateway import status

    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    raw, home = unit.read_text(), service_account.target_home
    if which == "unconfirmed-own-home":
        raw, home = raw.replace(str(home), str(service_account.caller_home)), service_account.caller_home
        service_account.manager.answers = False
    unit.write_text(raw.replace(f"User={SERVICE_USER}\n", f"User={os.geteuid()}\n"))

    _live_stop(service_account, monkeypatch)

    assert (home / status._PLANNED_STOP_MARKER_FILENAME).is_file()


@pytest.mark.parametrize("route_mode", [0o777, 0o1777, 0o755], ids=["writable", "sticky", "protected"])
def test_system_install_checks_the_route_to_the_checkout_not_only_its_target(service_account, monkeypatch,
                                                                            tmp_path, route_mode):
    """The code root is a link to a checkout only root controls, in a directory the service account can
    write: it could replace the link. In a sticky one it cannot replace a link root owns."""
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    trusted, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    route = tmp_path / "account-route"
    route.mkdir()
    alias = route / "checkout"
    alias.symlink_to(trusted, target_is_directory=True)
    route.chmod(route_mode)
    monkeypatch.setattr(gw, "PROJECT_ROOT", alias)

    if route_mode != 0o777:
        _install(False)
        assert (trusted / ".hermes" / "bin" / "hermes").is_file()
    else:
        with pytest.raises(RuntimeError, match="Not publishing the gateway launcher"):
            _install(False)
        assert not (trusted / ".hermes").exists()
    assert chowns == []


def test_launcher_route_check_follows_a_link_to_its_target_route(service_account, monkeypatch, tmp_path):
    """A link (in a protected directory) whose target passes through an account-writable directory."""
    import pwd

    owned = tmp_path / "owned"
    (owned / "repo").mkdir(parents=True)
    owned.chmod(0o777)
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "repo").symlink_to(owned / "repo")
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(pw_uid=os.geteuid() + 1, pw_gid=0o7654321))

    assert gateway_service_writes.launcher_root(protected / "repo", (os.geteuid() + 1, SERVICE_USER)) is None
    owned.chmod(0o755)
    assert gateway_service_writes.launcher_root(protected / "repo", (os.geteuid() + 1, SERVICE_USER))[0] == (owned / "repo").resolve()


@pytest.mark.parametrize("which", ["sticky-output-dir", "sticky-parent-missing-child", "sticky-parent-existing-child",
                                   "account-group-writable", "other-group-writable"])
def test_launcher_output_directory_permissions(service_account, monkeypatch, tmp_path, which):
    """Sticky protects an existing entry from replacement, not a directory from new entries: the
    directory the launchers are created in (or their missing parents are) must not be writable."""
    import pwd

    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    local = repo / ".hermes" / "bin"
    if which in ("sticky-output-dir", "sticky-parent-existing-child"):
        local.mkdir(parents=True)
    if which == "sticky-output-dir":
        local.chmod(0o1777)
    if which.startswith("sticky-parent"):
        repo.chmod(0o1777)
    if which.endswith("group-writable"):
        repo.chmod(0o775)
        group = repo.stat().st_gid
        monkeypatch.setattr(os, "getgrouplist", lambda *a: [group if which.startswith("account") else group + 1])
    account = pwd.getpwnam(SERVICE_USER)

    refused = which in ("sticky-output-dir", "sticky-parent-missing-child", "account-group-writable")
    assert (gateway_service_writes.launcher_root(repo, (account.pw_uid, SERVICE_USER)) is None) is refused
    assert chowns == []


def test_the_printed_launcher_command_keeps_each_argument(service_account, monkeypatch, tmp_path):
    shared = tmp_path / "shared install"
    shared.mkdir(mode=0o755)
    repo, _chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    repo.chmod(0o777)
    override = tmp_path / "root-only runtime"  # this process's runtime store, not the service's
    (override / "py" / "bin").mkdir(parents=True)
    (override / "py" / "bin" / "python3").write_text("", encoding="utf-8")
    (override / "facts.json").write_text(json.dumps({"packages": {"python": {"entry": "py"}}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(override))

    with pytest.raises(RuntimeError, match="Not publishing") as raised:
        _install(False)

    argv = shlex.split(str(raised.value).split("Run `")[1].split("`, then retry.")[0])
    assert argv[:4] == ["sudo", "-u", SERVICE_USER, "--"]
    assert argv[5:] == ["-I", str(repo / "hermes_cli" / "_launchers.py"), str(repo / ".hermes" / "bin")]
    assert "root-only runtime" not in argv[4]


def test_one_systemd_query_decides_a_linked_unit_home(service_account, monkeypatch):
    """The decision for the home and for its referent comes from one answer."""
    _install(False)
    alias = service_account.target_home.parent / "alias"
    alias.symlink_to(service_account.target_home)
    asked = []
    monkeypatch.setattr(gw, "_systemctl_show",
                        lambda props, **k: asked.append(props) or {"User": SERVICE_USER, "DynamicUser": "no"})

    with gso.service_operation():
        gso.note_system_unit_home(alias)
        gso.note_adopted_system_home(str(alias))
        assert gso.foreign_service_home_account(alias) == SERVICE_USER
        assert gso.foreign_service_home_account(service_account.target_home) == SERVICE_USER

    assert asked == [("User", "DynamicUser")]


def _retarget_after_adoption(monkeypatch, link: Path, new_target: Path) -> None:
    sync = gw._sync_hermes_home_from_systemd_unit

    def sync_then_retarget(*args, **kwargs):
        result = sync(*args, **kwargs)
        link.unlink()
        link.symlink_to(new_target)
        return result

    monkeypatch.setattr(gw, "_sync_hermes_home_from_systemd_unit", sync_then_retarget)


def test_status_keeps_the_decision_for_a_retargeted_home_spelled_with_a_double_slash(
        service_account, monkeypatch, tmp_path):
    """The unit spells its home with ``//``; the diagnostics look the home up as ``Path`` spells it."""
    _install(False)
    home = service_account.target_home
    alias = home.parent / "alias"
    alias.symlink_to(home)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(str(home), f"{alias.parent}//alias"))
    other = tmp_path / "other-home"
    other.mkdir()
    (other / "config.yaml").write_text("agent: [\n", encoding="utf-8")
    _retarget_after_adoption(monkeypatch, alias, other)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))

    _cli("status", "--system")

    assert sorted(p.name for p in other.iterdir()) == ["config.yaml"]


def test_a_home_judged_this_accounts_is_not_written_once_its_link_moves(service_account, monkeypatch):
    """systemd gave no answer and the unit home was a link to the caller's own home when judged; the
    link then moves into the service account's tree."""
    from gateway import status

    _install(False)
    target = service_account.target_home
    alias = target.with_name("service-alias")
    alias.symlink_to(service_account.caller_home)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(str(target), str(alias)))
    service_account.manager.answers = False
    _retarget_after_adoption(monkeypatch, alias, target)

    _live_stop(service_account, monkeypatch)

    assert not (target / status._PLANNED_STOP_MARKER_FILENAME).exists()


def test_launcher_route_publishes_where_the_kernel_resolves_a_parent_segment(service_account, monkeypatch,
                                                                             tmp_path):
    """The checkout is named through ``<link>/..``: the launcher lands under the link target's parent,
    the route that was checked."""
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, _chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    hop = shared / "hop"
    (hop / "inner").mkdir(parents=True)
    pointer = tmp_path / "pointer"
    pointer.mkdir()
    (pointer / "to-inner").symlink_to(hop / "inner")
    (hop / repo.name).symlink_to(repo)
    monkeypatch.setattr(gw, "PROJECT_ROOT", pointer / "to-inner" / ".." / repo.name)

    _install(False)

    assert (repo / ".hermes" / "bin" / "hermes").is_file()


@pytest.mark.parametrize("answers", [True, False], ids=["known-account", "unknown-account"])
def test_stale_pid_note_survives_braces_in_the_home_and_names_only_a_real_account(
        service_account, monkeypatch, capsys, answers):
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    old = service_account.target_home
    home = old.with_name("service-{profile}")
    old.rename(home)
    unit.write_text(unit.read_text().replace(str(old), str(home)))
    service_account.manager.answers = answers
    monkeypatch.setattr(gso, "unit_belongs_to_caller", lambda *a, **k: True)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    pid_file = home / "gateway.pid"
    pid_file.write_text('{"pid": 4194000}', encoding="utf-8")

    _cli("restart", "--system", "--yes")

    out = capsys.readouterr().out
    assert pid_file.is_file()
    assert ("To do it now, run `" in out) is answers
    if answers:
        assert shlex.split(out.split("To do it now, run `")[1].split("`")[0])[-1] == str(pid_file)
    else:
        assert "sudo -u" not in out


def test_stale_pid_note_names_an_account_systemd_reports_by_uid_as_a_uid(service_account, monkeypatch, capsys):
    """``sudo -u 1234`` looks up an account NAMED 1234; a uid needs ``#1234``."""
    _install(False)
    service_account.manager.user = str(os.geteuid() + 1)  # the unit (or a drop-in) says User=<uid>
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    (service_account.target_home / "gateway.pid").write_text('{"pid": 4194000}', encoding="utf-8")

    _cli("restart", "--system", "--yes")

    command = shlex.split(capsys.readouterr().out.split("To do it now, run `")[1].split("`")[0])
    assert command[:4] == ["sudo", "-u", f"#{os.geteuid() + 1}", "--"]


@pytest.mark.parametrize("which", [".hermes", "bin"])
def test_publication_through_a_linked_output_directory_keeps_the_exact_launcher(service_account, monkeypatch,
                                                                                tmp_path, which):
    """``.hermes`` or ``.hermes/bin`` is a link (in a tree only root controls): the launchers are
    published once into the real directory, not overwritten by a forwarder pointing at themselves."""
    shared = tmp_path / "shared-output"
    shared.mkdir()
    repo, _chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    real_output = repo / "actual-output"
    real_output.mkdir()
    if which == ".hermes":
        (repo / ".hermes").symlink_to(real_output)
        launcher = real_output / "bin" / "hermes"
    else:
        (repo / ".hermes").mkdir(exist_ok=True)
        (repo / ".hermes" / "bin").symlink_to(real_output)
        launcher = real_output / "hermes"

    _install(False)

    assert "sys.path.insert" in launcher.read_text(encoding="utf-8")


@pytest.mark.parametrize("reported", ["unknown", "same-uid"])
def test_a_second_look_at_a_moved_home_keeps_the_refusal(service_account, monkeypatch, reported):
    """A home judged the caller's, then seen again after its link moved (preflight, then adoption): the
    refusal the move earned stays, whatever systemd reports."""
    alias = service_account.target_home.with_name("service-alias")
    alias.symlink_to(service_account.caller_home)
    shown = {} if reported == "unknown" else {"User": str(os.geteuid()), "DynamicUser": "no"}
    monkeypatch.setattr(gw, "_systemctl_show", lambda *a, **k: shown)

    with gso.service_operation():
        gso.note_system_unit_home(alias)
        assert gso.foreign_service_home_account(alias) is None
        alias.unlink()
        alias.symlink_to(service_account.target_home)
        assert gso.foreign_service_home_account(alias) == gateway_service_writes.UNKNOWN_ACCOUNT
        gso.note_adopted_system_home(str(alias))
        assert gso.foreign_service_home_account(alias) == gateway_service_writes.UNKNOWN_ACCOUNT
        assert gso.foreign_service_home_account(service_account.target_home) == gateway_service_writes.UNKNOWN_ACCOUNT


def test_systemd_is_asked_once_per_unit_in_an_operation(service_account, monkeypatch):
    """A verb that moves between units (host scope and back) asks about each unit once."""
    asked = []
    monkeypatch.setattr(gw, "_systemctl_show",
                        lambda props, **k: asked.append(gw.get_service_name()) or {"User": SERVICE_USER,
                                                                                  "DynamicUser": "no"})
    names = iter(["hermes-gateway-a", "hermes-gateway-b", "hermes-gateway-a"])
    with gso.service_operation():
        for home in (service_account.target_home, service_account.caller_home, service_account.target_home):
            monkeypatch.setattr(gw, "get_service_name", lambda _n=next(names): _n)
            gso.note_system_unit_home(home)

    assert asked == ["hermes-gateway-a", "hermes-gateway-b"]


def test_same_uid_install_with_a_linked_output_leaves_the_link_targets_parent_alone(service_account, monkeypatch, tmp_path):
    """The service account is this process's: the checkout's ``.hermes`` and the output directory get
    its group as before; the directory holding the linked output's target does not."""
    shared = tmp_path / 'shared-output'
    shared.mkdir()
    same_uid = os.geteuid()
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    import pwd
    getpwnam = pwd.getpwnam
    def same_account(name):
        entry = getpwnam(name)
        return SimpleNamespace(pw_name=name, pw_uid=same_uid, pw_gid=entry.pw_gid,
                               pw_dir=entry.pw_dir) if name == SERVICE_USER else entry
    monkeypatch.setattr(pwd, 'getpwnam', same_account)
    monkeypatch.setattr(gw, '_system_service_identity', lambda run_as_user=None: (
        SERVICE_USER, SERVICE_USER, str(service_account.target_home.parent), same_uid))
    output = shared / 'group-project' / 'launcher-dir'
    output.mkdir(parents=True)
    local = repo / '.hermes'
    local.mkdir()
    (local / 'bin').symlink_to(output)
    _install(False)
    assert (output / 'hermes').is_file()
    targets = {Path(args[0]) for args in chowns}
    assert output.parent not in targets, chowns
    assert {repo / '.hermes', output} <= targets


_REAL_FOREIGN_UNIT_REFUSAL = gso.refuse_foreign_systemd_unit


@pytest.mark.parametrize("move", [False, True])
def test_stop_preflight_and_adoption_share_the_home_decision(service_account, monkeypatch, tmp_path, capsys, move):
    """``stop --system`` reaches the live-work preflight and then adopts the unit home without
    rewriting the unit. systemd reports this uid; the home is a link to the caller's home at the
    preflight and (moved) to the service account's at adoption: no marker is written then."""
    from gateway import status
    from hermes_cli import gateway_lifecycle_guards as guards

    _install(False)
    alias = tmp_path / 'service-home-alias'
    alias.symlink_to(service_account.caller_home)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(str(service_account.target_home), str(alias)))
    service_account.manager.user = str(os.geteuid())
    monkeypatch.setattr(gw, '_installed_service_kind', lambda: 'systemd')
    monkeypatch.setattr(gw, '_host_multiplexer_for_all_verb', lambda: None)
    monkeypatch.setattr(gw, '_dispatch_via_service_manager_if_s6', lambda *_: False)
    monkeypatch.setattr(gw, 'stop_profile_gateway', lambda: pytest.fail('unexpected manual stop'))
    monkeypatch.setattr(gso, 'refuse_foreign_systemd_unit', _REAL_FOREIGN_UNIT_REFUSAL)
    monkeypatch.setattr('gateway.status.get_running_pid', lambda **kw: 4242)
    seen = []
    after_move = []
    def no_live_work(home, profile):
        if not seen:
            seen.append(gso.foreign_service_home_account(home))
            if move:
                alias.unlink()
                alias.symlink_to(service_account.target_home)
                after_move.append(gso.foreign_service_home_account(alias))
    monkeypatch.setattr(guards, 'live_work', no_live_work)
    _cli('stop', '--system', '--yes')

    marker = status._PLANNED_STOP_MARKER_FILENAME
    assert seen == [None]
    assert after_move == ([gateway_service_writes.UNKNOWN_ACCOUNT] if move else [])
    assert 'service stopped' in capsys.readouterr().out
    assert (service_account.caller_home / marker).is_file() is not move
    assert not (service_account.target_home / marker).exists()




@pytest.mark.parametrize('manager_kind, fragment_is_own', [
    ('own', True), ('foreign', True), ('unknown', True), ('dynamic', True), ('own', False),
])
def test_unit_comparison_reads_the_watchdog_as_the_account_systemd_runs_it_as(
        service_account, monkeypatch, manager_kind, fragment_is_own):
    """status --system compares the installed unit with one generated for it. The watchdog is read as
    the account systemd reports (a drop-in may override the unit file's User=): the own runner's loader
    for a confirmed own home, the file on disk otherwise, with nothing loaded in the target home."""
    from gateway import config_loader
    _install(False)
    target = service_account.target_home
    original = gw.load_gateway_config
    hits, watchdogs = [], []
    def load():
        hits.append((hermes_constants.get_hermes_home(), gateway_service_writes.write_account_here()))
        return original()
    watchdog = gw._systemd_watchdog_seconds
    def observe(home, uid):
        result = watchdog(home, uid)
        watchdogs.append((Path(home), uid, gso.foreign_service_home_account(home), result))
        return result
    monkeypatch.setattr(gw, 'load_gateway_config', load)
    monkeypatch.setattr(gw, '_systemd_watchdog_seconds', observe)
    monkeypatch.setattr(gw, '_system_service_identity', lambda user: (
        SERVICE_USER, SERVICE_USER, str(target.parent), os.geteuid() + (not fragment_is_own)))
    import pwd  # the installed unit's uid is read from the passwd entry alone (no group lookup)
    by_name = pwd.getpwnam
    monkeypatch.setattr(pwd, 'getpwnam', lambda n: pwd.struct_passwd((n, 'x', os.geteuid() + (not fragment_is_own),
        os.getegid(), '', str(target.parent), '/bin/false')) if n == SERVICE_USER else by_name(n))
    if manager_kind == 'unknown':
        service_account.manager.answers = False
    elif manager_kind == 'dynamic':
        service_account.manager.dynamic = 'yes'
    service_account.manager.user = str(os.geteuid() + (manager_kind == 'foreign'))
    def plugin_step_fails(*_a, **_kw):
        raise RuntimeError('scratch plugin fallback')
    monkeypatch.setattr(config_loader, 'apply_plugin_yaml_hooks', plugin_step_fails)
    (target / 'config.yaml').write_text('gateway: {systemd_watchdog_seconds: 52}\n')
    before = service_account.snapshot()
    _cli('status', '--system')
    assert len(watchdogs) == 1, watchdogs
    home, _uid, disposition, picked = watchdogs[0]
    assert home == target
    assert (disposition is None) is (manager_kind == 'own')
    if manager_kind == 'own':
        assert picked == 0, (watchdogs, hits)
        assert (target, None) in hits
    else:
        assert picked == 52
        assert not any(path == target for path, _ in hits), hits
        assert service_account.snapshot() == before


def test_a_new_unit_for_another_uid_reads_a_judged_own_home_from_disk(service_account, monkeypatch):
    """The operation judged the home this process's, but the unit being generated runs as another uid
    than the installed unit's ``User=`` (a new or repointed unit): its watchdog is read from disk."""
    _install(False)
    service_account.manager.user = str(os.geteuid())
    monkeypatch.setattr(gw, "_system_service_identity", lambda user=None: (
        SERVICE_USER, SERVICE_USER, str(service_account.target_home.parent), os.geteuid()))
    with gso.service_operation():
        gso.note_system_unit_home(service_account.target_home)
        assert gso.foreign_service_home_account(service_account.target_home) is None
        assert gso.reads_local_config_only(service_account.target_home, os.geteuid() + 7)
        assert not gso.reads_local_config_only(service_account.target_home, os.geteuid())
    assert gso.reads_local_config_only(service_account.target_home, os.geteuid() + 7)  # no operation: by uid




@pytest.mark.parametrize('bad_slot, expected', [(True, 41), (False, 52)])
def test_status_reads_another_accounts_watchdog_and_bridge_settings_without_writing(service_account, monkeypatch, bad_slot, expected):
    from gateway import config_loader
    _install(False)
    target = service_account.target_home
    service_account.manager.user = str(os.geteuid() + 1)
    monkeypatch.delenv('TELEGRAM_REQUIRE_MENTION', raising=False)
    monkeypatch.delenv('SIGNAL_REQUIRE_MENTION', raising=False)
    (target / 'gateway.json').write_text(json.dumps({
        'systemd_watchdog_seconds': 41, 'platforms': {'telegram': {'extra': None if bad_slot else {}}},
    }))
    (target / 'config.yaml').write_text('gateway: {systemd_watchdog_seconds: 52}\nrequire_mention: true\nsignal: {require_mention: false}\n')
    original_seed = config_loader.seed_core_bridge_extra
    seeds, watchdogs = [], []
    def seed(yaml_cfg, platforms, setter):
        if yaml_cfg.get('require_mention') is True:
            seeds.append(yaml_cfg)
        return original_seed(yaml_cfg, platforms, setter)
    original_watchdog = gw._systemd_watchdog_seconds
    def observe(home, uid):
        result = original_watchdog(home, uid)
        watchdogs.append((Path(home), result))
        return result
    original_load = gw.load_gateway_config
    def load():
        assert hermes_constants.get_hermes_home() != target
        return original_load()
    monkeypatch.setattr(config_loader, 'seed_core_bridge_extra', seed)
    monkeypatch.setattr(gw, '_systemd_watchdog_seconds', observe)
    monkeypatch.setattr(gw, 'load_gateway_config', load)
    before = {p: p.read_bytes() for p in target.rglob('*') if p.is_file()}
    snapshot = service_account.snapshot()
    _cli('status', '--system')
    assert watchdogs == [(target, expected)]
    assert len(seeds) == 1
    assert 'TELEGRAM_REQUIRE_MENTION' not in os.environ and 'SIGNAL_REQUIRE_MENTION' not in os.environ
    assert service_account.snapshot() == snapshot
    assert {p: p.read_bytes() for p in target.rglob('*') if p.is_file()} == before


def test_forced_reinstall_for_a_new_account_keeps_the_watchdog_when_the_old_account_is_gone(service_account, monkeypatch):
    """The installed unit names an account that no longer exists; the replacement for a live account
    reads that account's watchdog instead of failing on the old name and dropping it."""
    _install(False)
    target = service_account.target_home
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f'User={SERVICE_USER}\n', 'User=retired-service-account\n'))
    (target / 'config.yaml').write_text('gateway: {systemd_watchdog_seconds: 52}\n')
    # The caller deliberately selected the same home: account lookup with no manager reply keeps its own disposition.
    monkeypatch.setenv('HERMES_HOME', str(target))
    service_account.manager.answers = False
    def identity(run_as_user=None):
        if run_as_user == 'retired-service-account':
            raise ValueError(f'Unknown user: {run_as_user}')
        return SERVICE_USER, SERVICE_USER, str(target.parent), os.geteuid() + 1
    monkeypatch.setattr(gw, '_system_service_identity', identity)
    _cli('install', '--system', '--force', '--run-as-user', SERVICE_USER, '--no-start-now')
    installed = unit.read_text()
    assert f'User={SERVICE_USER}\n' in installed
    assert 'WatchdogSec=52s' in installed, installed


_REAL_SERVICE_IDENTITY = gw._system_service_identity
INVOKER, INVOKER_UID = "hermes-test-invoker", 4242


def _invoking_account(monkeypatch, home_dir: Path) -> str:
    """A non-root account that runs ``sudo hermes ...``, independent of the test runner's own (which may
    be root): its passwd entry is stubbed; every other name resolves for real."""
    import pwd

    real = pwd.getpwnam
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(
        pw_name=name, pw_uid=INVOKER_UID, pw_gid=os.getgid(), pw_dir=str(home_dir)) if name == INVOKER else real(name))
    return INVOKER


@pytest.mark.parametrize("old", ["no-user", "retired", "named-root"])
@pytest.mark.parametrize("sudo_user", [True, False], ids=["sudo-user", "no-sudo-user"])
def test_forced_reinstall_for_the_installing_account_reads_the_watchdog_from_disk(
        service_account, monkeypatch, old, sudo_user):
    """Root replaces a unit installed for root (no ``User=``, or ``User=root``) or for a removed account
    with one for the invoking account. The installed unit's account is root, not the installer's default
    for a new unit (``SUDO_USER``/``USER``), so the new unit is judged by the uid it will run as: its
    watchdog comes from the file on disk, and the home is not loaded as root's."""
    _install(False)
    target = service_account.target_home
    unit = gw.get_systemd_unit_path(system=True)
    old_line = {"no-user": "", "retired": "User=retired-service-account\n", "named-root": "User=root\n"}[old]
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", old_line))
    (target / "config.yaml").write_text("gateway: {systemd_watchdog_seconds: 52}\n", encoding="utf-8")
    username = _invoking_account(monkeypatch, target.parent)
    if sudo_user:
        monkeypatch.setenv("SUDO_USER", username)
    monkeypatch.setenv("USER", username)
    monkeypatch.setenv("HERMES_HOME", str(target))
    monkeypatch.setattr(os, "geteuid", lambda: 0)  # root runs the verb
    monkeypatch.setattr(gw, "_system_service_identity", _REAL_SERVICE_IDENTITY)
    loads = []
    monkeypatch.setattr(gw, "load_gateway_config", lambda: loads.append(hermes_constants.get_hermes_home())
                        or SimpleNamespace(systemd_watchdog_seconds=0))

    _cli("install", "--system", "--force", "--run-as-user", username, "--no-start-now")

    result = unit.read_text()
    assert f"User={username}\n" in result
    assert "WatchdogSec=52s" in result, result
    assert target not in loads


def test_an_unjudged_home_is_read_from_disk_even_for_the_installed_units_account(service_account, monkeypatch):
    """No operation judged the home (nothing adopted it): the installed unit's own ``User=`` is no reason
    to load another uid's home as this process's."""
    _install(False)
    other_uid = os.geteuid() + 1
    monkeypatch.setattr(gw, "_system_service_identity", lambda user=None: (
        SERVICE_USER, SERVICE_USER, str(service_account.target_home.parent), other_uid))

    assert gso.reads_local_config_only(service_account.target_home, other_uid)
    with gso.service_operation():
        assert gso.reads_local_config_only(service_account.target_home, other_uid)


def _installed_root_unit(service_account, monkeypatch) -> list[tuple[int, int]]:
    """The installed system unit names no ``User=`` (systemd runs it as root). The home holds watchdog 52
    on disk; the runner's own loader resolves 41. Returns the (uid, seconds) the unit generation reads."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", ""))
    (service_account.target_home / "config.yaml").write_text("gateway: {systemd_watchdog_seconds: 52}\n",
                                                              encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    monkeypatch.setattr(gw, "_system_service_identity", _REAL_SERVICE_IDENTITY)
    monkeypatch.setattr(gw, "load_gateway_config", lambda: SimpleNamespace(systemd_watchdog_seconds=41))
    readings = []
    read = gw._systemd_watchdog_seconds
    monkeypatch.setattr(gw, "_systemd_watchdog_seconds",
                        lambda home, uid: readings.append((uid, seconds := read(home, uid))) or seconds)
    return readings


@pytest.mark.parametrize("dropin", [False, True], ids=["root", "drop-in-runs-it-as-the-invoker"])
def test_sudo_status_compares_an_installed_root_unit_as_roots(service_account, monkeypatch, dropin):
    """``sudo hermes gateway status --system``: the installed unit without ``User=`` is judged as root's
    (systemd's default), not as the sudo caller's (the installer's default for a new unit). A drop-in
    that runs it as the caller makes the home another account's: its watchdog comes from disk."""
    readings = _installed_root_unit(service_account, monkeypatch)
    monkeypatch.setenv("SUDO_USER", _invoking_account(monkeypatch, service_account.target_home.parent))
    monkeypatch.setattr(os, "geteuid", lambda: 0)  # root runs the verb
    if dropin:
        service_account.manager.user = str(INVOKER_UID)

    _cli("status", "--system")

    assert readings == [(0, 52 if dropin else 41)]


def test_sudo_refresh_keeps_an_installed_root_unit_roots(service_account, monkeypatch):
    """Refreshing the installed unit without ``User=`` regenerates it for root with root's watchdog,
    not for the sudo caller."""
    _installed_root_unit(service_account, monkeypatch)
    monkeypatch.setenv("SUDO_USER", _invoking_account(monkeypatch, service_account.target_home.parent))
    monkeypatch.setattr(os, "geteuid", lambda: 0)  # root runs the verb

    assert gw.refresh_systemd_unit_if_needed(system=True)

    rows = gw.get_systemd_unit_path(system=True).read_text().splitlines()
    assert {row for row in rows if row.startswith(("User=", "WatchdogSec="))} == {"User=root", "WatchdogSec=41s"}


@pytest.mark.parametrize("manager_uid", [INVOKER_UID, 0], ids=["drop-in-runs-it-as-the-caller", "root"])
def test_status_by_a_non_root_caller_judges_an_installed_root_unit_by_its_uid(service_account, monkeypatch,
                                                                            manager_uid):
    """A non-root caller; the unit names no ``User=`` but a drop-in runs it as the caller: the home is
    the caller's (root's own loader is not involved), so the generated unit reads the runner's 41. When
    systemd runs it as root the home is another account's and the disk value 52 is read."""
    readings = _installed_root_unit(service_account, monkeypatch)
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setattr(os, "geteuid", lambda: INVOKER_UID)
    service_account.manager.user = str(manager_uid)

    _cli("status", "--system")

    assert readings == [(0, 41 if manager_uid == INVOKER_UID else 52)]


@pytest.mark.parametrize("user_line", ["user=nobody", "User nobody", 'User="nobody"'])
def test_a_unit_whose_user_line_cannot_be_read_is_not_rewritten(service_account, monkeypatch, capsys, user_line):
    """The installed account is unknown: refresh leaves the unit as it is (no root, no caller default),
    the comparison does not call it current, and its home is not this process's."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", user_line + "\n"))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    generated = []
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **k: generated.append(k) or pytest.fail("generated"))

    assert gw.refresh_systemd_unit_if_needed(system=True) is False
    assert not gw.systemd_unit_is_current(system=True)
    assert unit.read_text() == before
    assert generated == []
    assert "could not be read" in capsys.readouterr().out
    assert gso._installed_unit_uid() is None


@pytest.mark.parametrize("given", ["root", " root "])
def test_an_explicit_root_install_warns_however_the_name_is_spaced(service_account, monkeypatch, capsys, given):
    monkeypatch.setattr(gw, "_system_service_identity", lambda run_as_user=None: (
        run_as_user.strip(), "root", str(service_account.target_home.parent), 0))

    _cli("install", "--system", "--run-as-user", given, "--no-start-now")

    assert "Installing gateway service to run as root." in capsys.readouterr().out


def test_refresh_keeps_the_account_after_a_comment_ending_in_a_backslash(service_account, monkeypatch):
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n",
                                             f"# account note \\\nUser={SERVICE_USER}\n"))
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    chosen = []
    real = gw.generate_systemd_unit
    monkeypatch.setattr(gw, "generate_systemd_unit",
                        lambda system=False, run_as_user=None: chosen.append(run_as_user) or real(system=system, run_as_user=run_as_user))

    gw.refresh_systemd_unit_if_needed(system=True)

    assert chosen and set(chosen) == {SERVICE_USER}
    assert f"User={SERVICE_USER}" in unit.read_text().splitlines()


def test_an_unknown_installed_account_fails_install_and_names_a_repair_that_works(service_account, monkeypatch, capsys):
    """``install --system`` over a unit whose ``User=`` cannot be read exits 1 without enabling it or
    claiming an update; the printed command, run as printed, rewrites the unit for that account."""
    import shlex

    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f'User="{SERVICE_USER}"\n'))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))  # the operator of that install
    capsys.readouterr()
    systemctl = []
    real_systemctl = gw._run_systemctl
    monkeypatch.setattr(gw, "_run_systemctl", lambda args, **k: systemctl.append(args) or real_systemctl(args, **k))

    with pytest.raises(SystemExit) as exited:
        _cli("install", "--system")

    out = capsys.readouterr().out
    assert exited.value.code == 1
    assert unit.read_text() == before
    assert "definition updated" not in out and not any(a[:1] == ["enable"] for a in systemctl)
    command = shlex.split(out.split("\n  sudo ", 1)[1].splitlines()[0])
    assert command[:3] == ["hermes", "gateway", "install"] and "--force" in command

    _cli(*command[2:], "--no-start-now")

    assert f"User={SERVICE_USER}" in unit.read_text().splitlines()
    assert unit_service_user(unit) == (True, SERVICE_USER)


def test_status_as_root_does_not_compare_a_dynamic_user_unit_as_roots(service_account, monkeypatch, capsys):
    """A root operator without SUDO_USER: the installed DynamicUser= unit is neither compared nor
    refreshed as a static root unit; refresh leaves it byte-identical with the repair note."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", "DynamicUser=yes\n"))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setenv("USER", "root")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    generated = []
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **k: generated.append(k) or pytest.fail("generated"))

    assert not gw.systemd_unit_is_current(system=True)
    assert gw.refresh_systemd_unit_if_needed(system=True) is False
    assert unit.read_text() == before and generated == []
    assert "--force --run-as-user <account>" in capsys.readouterr().out


def test_refresh_as_root_leaves_a_private_users_unit_alone(service_account, monkeypatch, capsys):
    """Root operator, no SUDO_USER: a ``PrivateUsers=managed`` unit without ``User=`` is neither compared
    nor regenerated as static root; the repair note is printed."""
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", "PrivateUsers=managed\n"))
    before = unit.read_text()
    monkeypatch.setenv("HERMES_HOME", str(service_account.target_home))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.setenv("USER", "root")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(gw, "generate_systemd_unit", lambda **k: pytest.fail("generated"))

    assert not gw.systemd_unit_is_current(system=True)
    assert gw.refresh_systemd_unit_if_needed(system=True) is False
    assert unit.read_text() == before
    assert "--force --run-as-user <account>" in capsys.readouterr().out



def test_live_stop_names_a_reinstall_that_keeps_a_custom_home_unit_selected(service_account, monkeypatch, capsys):
    """For a unit with a hashed (non-default) name, the planned-stop note's reinstall command sets the
    unit's home after ``sudo``, which clears ``HERMES_HOME``; the default name keeps plain ``sudo``."""
    _install(False)
    default = gw.get_systemd_unit_path(system=True)
    hashed = default.with_name("hermes-gateway-0123abcd.service")
    default.rename(hashed)
    monkeypatch.setattr(gw, "get_systemd_unit_path", lambda system=False: hashed)
    service_account.manager.user = SERVICE_USER

    _live_stop(service_account, monkeypatch)

    home = str(service_account.target_home.resolve())
    expected = shlex.join(("sudo", "env", f"HERMES_HOME={home}", "hermes", "gateway", "install", "--system", "--force",
                           "--run-as-user", SERVICE_USER))
    assert f"`{expected}` adds it" in capsys.readouterr().out



def test_launcher_directories_made_for_another_account_are_searchable_under_a_restrictive_umask(
        service_account, monkeypatch, tmp_path):
    """Root publishing into a shared checkout under ``umask 077`` keeps the directories its own, but
    makes them 0755 explicitly, so the service account (another uid) can reach its launcher."""
    import stat

    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    repo.chmod(0o755)
    old = os.umask(0o077)
    try:
        _install(False)
    finally:
        os.umask(old)

    bin_dir = repo / ".hermes" / "bin"
    assert [stat.S_IMODE(p.stat().st_mode) for p in (repo / ".hermes", bin_dir)] == [0o755, 0o755]
    assert all(stat.S_IMODE(p.stat().st_mode) & 0o005 == 0o005 for p in bin_dir.iterdir())
    assert chowns == []


def test_an_existing_launcher_directory_the_account_cannot_enter_is_refused_not_changed(
        service_account, monkeypatch, tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    repo.chmod(0o755)
    (repo / ".hermes").mkdir(mode=0o700)
    (repo / ".hermes").chmod(0o700)

    with pytest.raises(RuntimeError, match="cannot enter .*chmod o\\+x"):
        _install(False)

    assert oct((repo / ".hermes").stat().st_mode & 0o777) == oct(0o700)
    assert not (repo / ".hermes" / "bin").exists() and chowns == []



@pytest.mark.parametrize("umask", [0o000, 0o077], ids=["umask-000", "umask-077"])
def test_a_new_launcher_directory_is_never_group_or_other_writable(service_account, monkeypatch, tmp_path, umask):
    """Each directory is created 0700 and only then opened to 0755 on its descriptor: right after the
    mkdir no class but the owner can write it, and no mode is set by path."""
    import stat

    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    repo, _chowns = _publishing_launchers(service_account, monkeypatch, tmp_path, tree=shared)
    repo.chmod(0o755)
    after_mkdir = []
    real_mkdir = os.mkdir

    def mkdir(path, mode=0o777, *a, **k):
        real_mkdir(path, mode, *a, **k)
        after_mkdir.append((Path(path).name, stat.S_IMODE(os.lstat(path).st_mode)))

    def chmod(*a, **k):
        raise AssertionError(f"chmod by path: {a}")

    # Only the guard module's view of os: the test runner and the launcher writer keep the real one.
    view = {n: getattr(os, n) for n in dir(os) if not n.startswith("__")}
    monkeypatch.setattr(gateway_service_writes, "os", SimpleNamespace(**{**view, "mkdir": mkdir, "chmod": chmod}))
    old = os.umask(umask)
    try:
        _install(False)
    finally:
        os.umask(old)

    created = [entry for entry in after_mkdir if entry[0] in (".hermes", "bin")]
    assert [name for name, _ in created] == [".hermes", "bin"]
    assert all(mode & 0o022 == 0 for _, mode in created), created
    assert [stat.S_IMODE((repo / p).stat().st_mode) for p in (".hermes", ".hermes/bin")] == [0o755, 0o755]


def _unreadable_account(service_account) -> None:
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f'User="{SERVICE_USER}"\n'))


def test_restart_of_a_unit_it_will_not_rewrite_still_targets_that_units_gateway(service_account, monkeypatch,
                                                                               capsys):
    """Root's default home holds another gateway's PID. ``restart --system`` refuses to rewrite the unit
    (account unknown) but still reads the unit's home for the PID: root's own gateway is not signalled."""
    _unreadable_account(service_account)
    monkeypatch.delenv("HERMES_HOME")  # sudo strips it: root's default home (HOME/.hermes = caller_home)
    homes = {None: 4242, str(service_account.caller_home): 4242, str(service_account.target_home): None}
    monkeypatch.setattr("gateway.status.get_running_pid",
                        lambda *a, **k: homes.get(os.environ.get("HERMES_HOME")))
    monkeypatch.setattr(gw, "_systemd_main_pid", lambda system=False: 5151)  # the unit's own process
    signalled = []
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action",
                        lambda system, pid: signalled.append(pid) or None)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: "alive")

    _cli("restart", "--system")

    assert signalled == [5151]
    assert "could not be read" in capsys.readouterr().out


@pytest.mark.parametrize("installed", [SERVICE_USER, None], ids=["name", "numeric-uid"])
def test_the_planned_stop_repair_keeps_the_installed_account(service_account, monkeypatch, capsys,
                                                             installed):
    """The reinstall the planned-stop note prints names the unit's account (``--run-as-user``), so run
    from an administrator's sudo it does not pick SUDO_USER. ``--run-as-user`` takes a name: a unit
    whose User= is a uid gets no command, only what to supply. The uid is never this process's (or the
    fixture account's): a unit running as the caller writes its own marker and prints no note."""
    if installed is None:
        installed = str(max(os.geteuid(), os.getuid()) + 1)
    _install(False)
    unit = gw.get_systemd_unit_path(system=True)
    unit.write_text(unit.read_text().replace(f"User={SERVICE_USER}\n", f"User={installed}\n"))
    service_account.manager.user = installed
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: 4242)

    _cli("stop", "--system")

    out = capsys.readouterr().out
    assert "A unit without that hook" in out
    if installed == SERVICE_USER:
        command = shlex.split(out.split("manual equivalent; `")[1].split("`")[0])
        assert command[-2:] == ["--run-as-user", SERVICE_USER] and "--force" in command
    else:
        assert "manual equivalent; `" not in out and "--run-as-user <account>" in out


def test_a_unit_of_another_home_is_not_adopted_because_its_account_is_unknown(service_account, monkeypatch, capsys):
    """The home check comes first: a unit pinning another install's home is refused as before, and its
    home is not adopted just because its account cannot be read."""
    _unreadable_account(service_account)
    monkeypatch.setenv("HERMES_HOME", str(service_account.caller_home))  # an explicit, different home
    adopted = []
    monkeypatch.setattr(gw, "_sync_hermes_home_from_systemd_unit", lambda system: adopted.append(system))

    assert gw.refresh_systemd_unit_if_needed(system=True) is False

    assert adopted == []
    assert "Refusing to rewrite" in capsys.readouterr().out


@pytest.mark.parametrize("overlay", [False, True], ids=["lock", "overlay-lock"])
@pytest.mark.parametrize("verb", ["status", "start", "stop", "restart"])
def test_lifecycle_verbs_leave_every_file_in_another_accounts_home_as_it_was(service_account, monkeypatch, verb,
                                                                           overlay):
    """The manager reports another uid: the adopted home is inspected only. An operator-owned 0644
    ``gateway.lock`` left there keeps its mode (endpoint discovery does not narrow it to 0600), also
    when it is an overlay's link to a lock in a home of its own that the command never judged, and
    no entry under the home changes mode, inode, mtime or content."""
    _install(False)
    service_account.manager.user = str(os.geteuid() + 1)
    monkeypatch.delenv("HERMES_HOME")  # sudo strips it: the unit's home is adopted
    home = service_account.target_home
    lock = home / "owner" / "gateway.lock" if overlay else home / "gateway.lock"
    lock.parent.mkdir(exist_ok=True)
    lock.touch()
    lock.chmod(0o644)
    if overlay:
        (home / "gateway.lock").symlink_to(lock)
    monkeypatch.setattr(gw, "_read_systemd_unit_properties",
                        lambda *a, **k: {"MainPID": "0", "ActiveState": "active", "SubState": "running"})
    monkeypatch.setattr(gw, "run_gateway", lambda *a, **k: None)

    def tree():
        return [(str(p.relative_to(home)), p.lstat().st_mode, p.lstat().st_ino, p.lstat().st_mtime_ns,
                 p.read_bytes() if p.is_file() and not p.is_symlink() else None) for p in sorted(home.rglob("*"))]

    before = tree()
    _cli(verb, "--system")

    assert tree() == before



def test_status_of_this_accounts_own_service_still_narrows_an_upgraded_lock(service_account, monkeypatch):
    """The same discovery for a unit that runs as this process's account repairs a 0644 lock to 0600."""
    _install(False)
    service_account.manager.user = str(os.geteuid())
    monkeypatch.delenv("HERMES_HOME")
    lock = service_account.target_home / "gateway.lock"
    lock.touch()
    lock.chmod(0o644)
    monkeypatch.setattr(gw, "_read_systemd_unit_properties",
                        lambda *a, **k: {"MainPID": "0", "ActiveState": "active", "SubState": "running"})

    _cli("status", "--system")

    assert lock.stat().st_mode & 0o777 == 0o600
