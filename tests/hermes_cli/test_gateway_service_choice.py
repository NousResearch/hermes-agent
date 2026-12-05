"""Service consent through real config/discovery/install; only OS peers are fake."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

from hermes_cli import config as config_api
from hermes_cli import gateway
from hermes_cli import gateway_setup_service as setup_service


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    # The installer intentionally rejects /tmp profiles. A disposable RAM-backed
    # home exercises that real guard without disabling it or touching user state.
    with tempfile.TemporaryDirectory(prefix="hermes-choice-", dir="/dev/shm") as directory:
        home = Path(directory)
        profile = home / "profile"
        profile.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("HERMES_HOME", str(profile))
        runtime = home / "run"
        runtime.mkdir()
        (runtime / "bus").touch()
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
        monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        calls = tmp_path / "calls.jsonl"
        state = tmp_path / "active"
        for name in ("systemctl", "loginctl", "sudo"):
            exe = bin_dir / name
            exe.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                f"calls = pathlib.Path({str(calls)!r})\n"
                "with calls.open('a') as stream: stream.write(json.dumps([pathlib.Path(sys.argv[0]).name, *sys.argv[1:]]) + '\\n')\n"
                f"active = pathlib.Path({str(state)!r})\n"
                "args = sys.argv[1:]\n"
                "if 'enable' in args and os.getenv('CHOICE_FAIL'): sys.exit(1)\n"
                "if 'start' in args: active.touch()\n"
                "if 'is-active' in args: print('active' if active.exists() else 'inactive')\n"
                "elif 'show-user' in args: print('yes')\n"
                "elif 'show' in args: print('LoadState=not-found')\n"
                "elif 'is-system-running' in args: print('running')\n",
                encoding="utf-8",
            )
            exe.chmod(0o700)
        monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
        # Inject the owned executable at the OS command boundary, retaining the
        # live-system guard (which correctly blocks a command named systemctl).
        peer = bin_dir / "supervisor-peer"
        peer.write_bytes((bin_dir / "systemctl").read_bytes())
        peer.chmod(0o700)
        monkeypatch.setattr(gateway, "_systemctl_cmd", lambda system=False: [str(peer)])
        yield profile, calls


def _operations(calls):
    return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("choice", [None, "decline", "install"])
@pytest.mark.parametrize("installed", [False, True])
def test_import_and_ordinary_setup_never_authorize_install(supervisor, choice, installed):
    profile, calls = supervisor
    config_api.save_config({"gateway": {"service_install_choice": choice}})
    if installed:
        unit = gateway.get_systemd_unit_path()
        unit.parent.mkdir(parents=True)
        unit.write_text(gateway.generate_systemd_unit(), encoding="utf-8")
    before = (profile / "config.yaml").read_bytes()
    assert setup_service.ensure_gateway_service() is installed
    assert setup_service.ensure_gateway_service(interactive=True) is installed
    assert setup_service.ensure_gateway_service(context="import", install=True) is installed
    from hermes_cli.backup import _revive_gateway_after_import
    _revive_gateway_after_import(profile)
    assert gateway.get_systemd_unit_path().exists() is installed
    forbidden = {"enable", "enable-linger", "daemon-reload"}
    if not installed:
        forbidden.add("start")
    assert not any(set(op) & forbidden for op in _operations(calls))
    assert (profile / "config.yaml").read_bytes() == before


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("answer, fail", [(False, False), (True, False), (True, True)])
def test_explicit_setup_consent_is_durable_only_after_success(supervisor, monkeypatch, answer, fail):
    _profile, calls = supervisor
    config_api.save_config({"gateway": {"service_install_choice": None}, "custom": "keep"})
    prompts = []
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: prompts.append(args) or answer)
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stream)
    if fail:
        monkeypatch.setenv("CHOICE_FAIL", "1")
    config = config_api.load_config()
    result = setup_service.ensure_gateway_service(interactive=True, config=config)
    expected = None if fail else ("install" if answer else "decline")
    assert config_api.load_config()["gateway"]["service_install_choice"] == expected
    assert config["gateway"]["service_install_choice"] == expected
    assert config_api.load_config()["custom"] == "keep"
    assert result is (answer and not fail)
    assert len(prompts) == 1
    if not fail:
        setup_service.ensure_gateway_service(interactive=True)
        assert len(prompts) == 1
    if not answer:
        assert not gateway.get_systemd_unit_path().exists()
        assert not any(set(op) & {"enable", "enable-linger", "start", "daemon-reload"} for op in _operations(calls))


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("start_now", [False, True])
@pytest.mark.parametrize("consent", [False, True])
def test_wizard_service_choice_controls_installation(supervisor, monkeypatch, start_now, consent):
    _profile, _calls = supervisor
    config_api.save_config({"gateway": {"service_install_choice": None}})
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stream)
    answers = iter([start_now, consent])
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: next(answers))
    monkeypatch.setattr(gateway, "prompt_choice", lambda *args, **kwargs: 0)
    spawned = []
    # Popen is the unmanaged process boundary; no real gateway is launched.
    original_popen = gateway.subprocess.Popen

    def popen(argv, *args, **kwargs):
        if "hermes_cli.main" in argv:
            spawned.append((argv, kwargs))
            return SimpleNamespace(pid=1, poll=lambda: None, wait=lambda: 0)
        return original_popen(argv, *args, **kwargs)

    monkeypatch.setattr(gateway.subprocess, "Popen", popen)
    setup_service._wizard_install_service("systemd")
    assert gateway.get_systemd_unit_path().exists() is consent
    assert bool(spawned) is (start_now and not consent)
    assert config_api.load_config()["gateway"]["service_install_choice"] == ("install" if consent else "decline")
    if spawned:
        assert "--replace" not in spawned[0][0]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("fail", [False, True])
def test_explicit_install_records_only_completed_install(supervisor, monkeypatch, fail):
    from argparse import Namespace
    import subprocess

    config_api.save_config({"gateway": {"service_install_choice": "decline"}})
    if fail:
        monkeypatch.setenv("CHOICE_FAIL", "1")
    args = Namespace(start_now=False, start_on_login=True)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            gateway._cmd_install(args)
    else:
        gateway._cmd_install(args)
    assert config_api.load_config()["gateway"]["service_install_choice"] == ("decline" if fail else "install")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("choice, answer, fail, messaging", [
    ("decline", True, False, True), (None, False, False, True), (None, True, True, True),
    ("install", True, True, False), (None, False, False, False), (None, False, False, "yaml")])
def test_installer_step_after_setup_honours_the_recorded_choice(supervisor, monkeypatch, choice, answer, fail,
                                                                 messaging):
    """Regression for #157677: ``install.sh``/``install.ps1`` run ``gateway install --if-missing``
    after setup. A decline recorded there installs nothing and stays recorded; an unanswered
    question is asked once whether or not a platform is connected (mobile and routines need the
    service too), No still writes no unit, and a Yes (fresh or saved) whose install fails exits 1."""
    from argparse import Namespace

    _profile, calls = supervisor
    config_api.save_config({"gateway": {"service_install_choice": choice}})
    if messaging == "yaml":  # a bot saved in config.yaml only, no env token
        config_api.save_config({"gateway": {"service_install_choice": choice},
                                "platforms": {"telegram": {"enabled": True, "token": "123:test-token"}}})
    elif messaging:
        config_api.save_env_value("TELEGRAM_BOT_TOKEN", "123:test-token")
    if fail:
        monkeypatch.setenv("CHOICE_FAIL", "1")
    prompts = []
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: prompts.append(args) or answer)
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stream)
    args = Namespace(if_missing=True, force=False, system=False, run_as_user=None,
                     start_now=None, start_on_login=None)
    if fail:
        with pytest.raises(SystemExit) as exc:
            gateway._cmd_install(args)
        assert exc.value.code == 1
        assert config_api.load_config()["gateway"]["service_install_choice"] == choice
        return
    gateway._cmd_install(args)
    assert not gateway.get_systemd_unit_path().exists()
    assert not any(set(op) & {"enable", "start", "daemon-reload"} for op in _operations(calls))
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"
    assert len(prompts) == (1 if choice is None else 0)


@pytest.mark.platforms("linux")
def test_first_run_installer_step_installs_by_default_without_a_platform(supervisor, monkeypatch):
    """Default-ON: with no platform connected, Enter at setup's question installs the service."""
    from argparse import Namespace

    config_api.save_config({"gateway": {"service_install_choice": None}})
    prompts = []
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda question, default: prompts.append((question, default)) or default)
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stream)
    gateway._cmd_install(Namespace(if_missing=True, force=False, system=False, run_as_user=None,
                                   start_now=None, start_on_login=None))
    assert prompts == [(setup_service.SERVICE_INSTALL_QUESTION, True)]
    assert "routines" in prompts[0][0] and "scheduled" not in prompts[0][0]
    assert gateway.get_systemd_unit_path().exists()
    assert config_api.load_config()["gateway"]["service_install_choice"] == "install"


@pytest.mark.platforms("linux")
def test_installer_opt_in_installs_without_a_terminal_and_never_starts(supervisor, monkeypatch):
    """``install.sh --install-gateway-service`` and Desktop: ``install --if-missing --start-on-login
    --no-start-now`` with stdin closed enables the login unit, records install, starts nothing."""
    from argparse import Namespace

    _profile, calls = supervisor
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *a: pytest.fail("no prompt without a terminal"))
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    gateway._cmd_install(Namespace(if_missing=True, force=False, system=False, run_as_user=None,
                                   start_now=False, start_on_login=True))
    assert gateway.get_systemd_unit_path().exists()
    assert config_api.load_config()["gateway"]["service_install_choice"] == "install"
    assert any("enable" in op for op in _operations(calls))
    assert not any("start" in op or "restart" in op for op in _operations(calls))


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("where", ["container", "managed", "termux", "unsupported"])
def test_installer_opt_in_degrades_to_exit_zero_where_no_service_can_run(supervisor, monkeypatch, capsys, where):
    from argparse import Namespace
    import hermes_constants

    _profile, calls = supervisor
    monkeypatch.setattr(hermes_constants, "is_container", lambda: where == "container")
    monkeypatch.setattr(config_api, "is_managed", lambda: where == "managed")
    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: where == "termux")
    if where == "unsupported":
        monkeypatch.setattr(gateway, "_service_backend", lambda **kw: None)
    assert setup_service.service_unavailable_reason() == where
    if where != "managed":  # managed: ``gateway install`` itself already prints and returns 0
        gateway._cmd_install(Namespace(if_missing=True, force=False, system=False, run_as_user=None,
                                       start_now=False, start_on_login=True))
        assert f"Gateway service not installed ({where})" in capsys.readouterr().out
    assert not gateway.get_systemd_unit_path().exists()
    assert not any(set(op) & {"enable", "start"} for op in _operations(calls))


@pytest.mark.platforms("linux")
def test_service_status_json_is_one_read_only_line(supervisor, capsys):
    from argparse import Namespace
    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status

    profile, calls = supervisor
    config_api.save_config({"gateway": {"service_install_choice": None}})
    before = (profile / "config.yaml").read_bytes()
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert json.loads(out) == {"available": True, "backend": "systemd", "installed": False,
                               "choice": None, "managed": False, "reason": None}
    assert (profile / "config.yaml").read_bytes() == before
    assert not any(set(op) & {"enable", "start", "daemon-reload"} for op in _operations(calls))
    assert not gateway.get_systemd_unit_path().exists()


@pytest.mark.platforms("linux")
def test_service_status_reports_store_alias_unavailable_on_windows(supervisor, monkeypatch):
    from hermes_cli import gateway_windows_store

    monkeypatch.setattr(gateway, "_service_backend", lambda **kw: "windows")
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: False)
    monkeypatch.setattr(gateway_windows_store, "_python", lambda: r"C:\Program Files\WindowsApps\Nous.Hermes\python.exe")
    monkeypatch.setattr(gateway_windows_store, "is_packaged_program", lambda _p: True)
    def _alias_off(_p):
        raise gateway_windows_store.AliasUnavailable("alias is turned off")
    monkeypatch.setattr(gateway_windows_store, "logon_program", _alias_off)
    status = setup_service.service_status()
    assert (status["available"], status["backend"], status["reason"]) == (False, "windows", "alias_unavailable")


def _parse(argv, cmd_gateway):
    import argparse
    from hermes_cli.subcommands.gateway import build_gateway_parser

    parser = argparse.ArgumentParser()
    build_gateway_parser(parser.add_subparsers(dest="command"), cmd_gateway=cmd_gateway,
                         cmd_proxy=None, cmd_gateway_enroll=None)
    return parser.parse_args(argv)


@pytest.mark.platforms("linux")
def test_install_decline_records_choice_and_installs_nothing(supervisor):
    _profile, calls = supervisor
    args = _parse(["gateway", "install", "--decline"], lambda a: pytest.fail("--decline installs nothing"))
    args.func(args)
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"
    assert not gateway.get_systemd_unit_path().exists()
    assert _operations(calls) == []


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("decline", [False, True])
def test_uninstall_records_decline_only_when_asked(supervisor, decline):
    from argparse import Namespace

    config_api.save_config({"gateway": {"service_install_choice": "install"}})
    ran = []
    run = setup_service.with_service_choice(ran.append)
    args = Namespace(gateway_command="uninstall", decline=decline)
    run(args)
    assert ran == [args]
    assert config_api.load_config()["gateway"]["service_install_choice"] == ("decline" if decline else "install")


@pytest.mark.parametrize("argv", [["gateway", "install"], ["gateway", "uninstall", "--decline"],
                                  ["gateway", "install", "--start-on-login", "--no-start-now"]])
def test_install_and_uninstall_reach_the_gateway_command(monkeypatch, argv):
    ran = []
    monkeypatch.setattr(setup_service, "record_service_choice", lambda choice: ran.append(choice))
    args = _parse(argv, lambda a: ran.append(a.gateway_command))
    args.func(args)
    assert ran[0] == argv[1]
    assert ran[1:] == (["decline"] if "--decline" in argv else [])


def _windows_install_stubs(monkeypatch, *, interactive: bool):
    from hermes_cli import gateway_windows as gw_win

    events = []
    monkeypatch.setattr(gw_win, "_assert_windows", lambda: None)
    monkeypatch.setattr(gw_win, "get_task_name", lambda: "Hermes_Gateway_test")
    monkeypatch.setattr(gw_win, "_write_task_script", lambda: Path("gateway.cmd"))
    monkeypatch.setattr(gw_win, "_startup_staging_path", lambda: Path(os.devnull + ".missing"))
    monkeypatch.setattr(gw_win, "_is_running_as_admin", lambda: False)
    monkeypatch.setattr(gw_win, "_console_can_answer", lambda: interactive)
    monkeypatch.setattr(gw_win, "_offer_elevated_install", lambda *a: events.append("uac") or False)
    monkeypatch.setattr(gw_win, "_install_startup_fallback", lambda *a: events.append("startup"))
    return gw_win, events


@pytest.mark.parametrize("interactive, offer, expected", [
    (False, True, ["startup"]), (True, False, ["startup"]), (True, True, ["uac", "startup"])])
def test_windows_install_asks_for_uac_only_when_offered_at_a_console(monkeypatch, interactive, offer, expected):
    gw_win, events = _windows_install_stubs(monkeypatch, interactive=interactive)
    gw_win.install(start_now=False, start_on_login=True, offer_elevation=offer)
    assert events == expected


def test_setup_default_on_never_offers_uac_on_windows(monkeypatch):
    calls = []
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    monkeypatch.setattr(gateway, "supports_systemd_services", lambda: False)
    monkeypatch.setattr(gateway, "is_macos", lambda: False)
    monkeypatch.setattr(gateway, "is_windows", lambda: True)
    monkeypatch.setattr(gateway, "_is_service_running", lambda: False)
    monkeypatch.setattr(gateway, "_served_profile_needs_no_service", lambda: False)
    installed = iter([False, True])
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: next(installed))
    monkeypatch.setattr(setup_service, "record_service_choice", lambda *a: calls.append(("record",) + a))

    class _Win:
        def install(self, **kw):
            calls.append(("install", kw))

        def start(self):
            calls.append(("start",))

    monkeypatch.setattr(gateway, "_gw_windows", lambda: _Win())
    assert setup_service.ensure_gateway_service(install=True)
    assert calls[0] == ("install", {"force": False, "start_now": True, "start_on_login": True,
                                    "offer_elevation": False})


@pytest.mark.platforms("linux")
def test_wizard_start_does_not_spawn_over_reserved_owner(supervisor, monkeypatch):
    from gateway.runtime_ownership import ProfileOwnership
    profile, _calls = supervisor
    profile.chmod(0o700)
    config_api.save_config({"gateway": {"service_install_choice": "decline"}})
    stream = io.StringIO()
    stream.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: True)
    spawned = []
    original = gateway.subprocess.Popen
    def boundary(argv, *args, **kwargs):
        if "hermes_cli.main" in argv:
            spawned.append(argv)
            return SimpleNamespace(pid=1, poll=lambda: None, wait=lambda: 0)
        return original(argv, *args, **kwargs)
    monkeypatch.setattr(gateway.subprocess, "Popen", boundary)
    owner = ProfileOwnership()
    owner.reserve([profile])
    try:
        setup_service._wizard_install_service("systemd")
        assert not spawned
    finally:
        owner.close()


def test_service_status_is_readonly_on_minimal_managed_home(tmp_path, monkeypatch):
    home = tmp_path / "managed-home"
    home.mkdir()
    (home / ".managed").write_text("nix\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda: "systemd")
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: False)

    status = setup_service.service_status()
    assert status == {
        "available": False,
        "backend": "systemd",
        "installed": False,
        "choice": None,
        "managed": True,
        "reason": "managed",
    }
    assert sorted(p.name for p in home.iterdir()) == [".managed"]


def test_decline_flags_on_managed_host_report_managed_once(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    home = tmp_path / "managed-home"
    home.mkdir()
    (home / ".managed").write_text("nix\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    wrapped = setup_service.with_service_choice(gateway.gateway_command)

    wrapped(SimpleNamespace(gateway_command="install", decline=True))
    out, err = capsys.readouterr()
    assert out == ""
    assert "managed by nix" in err

    wrapped(SimpleNamespace(gateway_command="uninstall", decline=True, system=False))
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("managed by nix") == 1


def test_windows_store_alias_enabled_with_stale_launcher_stays_available(monkeypatch):
    from hermes_cli import gateway_windows_store as store

    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda: "windows")
    monkeypatch.setattr(store, "_python", lambda: r"C:\Program Files\WindowsApps\Nous.Hermes\python.exe")
    monkeypatch.setattr(store, "is_packaged_program", lambda _p: True)

    monkeypatch.setattr(store, "logon_program", lambda _p: r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\hermes.exe")
    assert setup_service.service_unavailable_reason() is None

    def _raise_unavailable(_p):
        raise store.AliasUnavailable("alias off")

    monkeypatch.setattr(store, "logon_program", _raise_unavailable)
    assert setup_service.service_unavailable_reason() == "alias_unavailable"
