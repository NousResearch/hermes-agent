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
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_constants
from hermes_cli import gateway as gw
from hermes_cli import gateway_service_owner as gso
from hermes_cli.subcommands.gateway import build_gateway_parser

SERVICE_USER = "hermes-test-svc"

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
    manager = SimpleNamespace(user="")  # the service manager's User= (drop-ins included)
    monkeypatch.setattr(gw, "_systemctl_show",
                        lambda props, **k: {"User": manager.user} if props == ("User",) else {})
    monkeypatch.setattr(gw, "find_gateway_pids", lambda *a, **k: [])
    monkeypatch.setattr(gw, "_prepare_service_launcher", lambda **k: None)
    monkeypatch.setattr(gw, "_wait_for_systemd_service_restart", lambda **k: True)
    monkeypatch.setattr(gw, "_ensure_system_service_linger", lambda *a, **k: None)
    monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: caller_home)
    monkeypatch.setattr(gso, "refuse_service_write", lambda *a, **k: False)
    monkeypatch.setattr(gso, "refuse_foreign_systemd_unit", lambda *a, **k: None)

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
        (_me, "", True),                             # named: this account
        (lambda: str(os.geteuid()), "", True),       # numeric: this account's uid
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
