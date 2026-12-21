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
                "enabled = active.with_name('enabled')\n"
                "if 'enable' in args and os.getenv('CHOICE_FAIL'): sys.exit(1)\n"
                "if 'disable' in args and os.getenv('DISABLE_FAIL'): sys.exit(1)\n"
                "if 'enable' in args: enabled.touch()\n"
                "if 'disable' in args: enabled.unlink(missing_ok=True)\n"
                "if 'is-enabled' in args:\n"
                "    print('enabled' if enabled.exists() else 'disabled')\n"
                "    sys.exit(0 if enabled.exists() else 1)\n"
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
    question = prompts[0][0].lower()
    assert "background at login" in question and "routines" in question and "scheduled" not in question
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
    assert json.loads(out) == {"available": True, "backend": "systemd", "installed": False, "enabled": False,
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
    monkeypatch.setattr(setup_service, "service_enabled", lambda backend, **kw: False)
    args = _parse(argv, lambda a: ran.append(a.gateway_command))
    args.func(args)
    assert ran[0] == argv[1]
    assert ran[1:] == (["decline"] if "--decline" in argv else [])


@pytest.mark.platforms("linux")
def test_service_status_enabled_needs_an_enabled_unit_and_opt_in_reenables_it(supervisor):
    """A unit installed with ``--no-start-on-login`` is installed but not enabled. The installers'
    and Desktop's ``install --if-missing --start-on-login --no-start-now`` then enables it (it used
    to stop at "already installed"), and still starts nothing."""
    from argparse import Namespace

    _profile, calls = supervisor
    gateway._cmd_install(Namespace(start_now=False, start_on_login=False))
    status = setup_service.service_status()
    assert (status["installed"], status["enabled"]) == (True, False)
    args = _parse(["gateway", "install", "--if-missing", "--start-on-login", "--no-start-now"], gateway._cmd_install)
    args.func(args)
    status = setup_service.service_status()
    assert (status["installed"], status["enabled"], status["choice"]) == (True, True, "install")
    assert not any("start" in op for op in _operations(calls))


@pytest.mark.platforms("linux")
def test_uninstall_keep_running_turns_off_login_start_and_leaves_the_gateway_running(supervisor):
    from argparse import Namespace

    _profile, calls = supervisor
    gateway._cmd_install(Namespace(start_now=True, start_on_login=True))
    assert setup_service.service_status()["enabled"] is True
    args = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                  lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    args.func(args)
    status = setup_service.service_status()
    assert (status["enabled"], status["choice"]) == (False, "decline")
    assert gateway._is_service_running()
    operations = _operations(calls)
    assert any("disable" in op for op in operations)
    assert not any(set(op) & {"stop", "kill"} for op in operations)


@pytest.mark.platforms("linux")
def test_installer_if_missing_keeps_a_saved_opt_out_and_explicit_install_overrides_it(supervisor):
    """Startup turned off in Settings leaves a disabled unit and a saved decline. The installers'
    ``--if-missing --start-on-login --no-start-now`` keeps it off; Desktop's plain ``install
    --start-on-login --no-start-now`` turns it back on. Neither stops the running gateway."""
    from argparse import Namespace

    _profile, calls = supervisor
    gateway._cmd_install(Namespace(start_now=True, start_on_login=True))
    off = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                 lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    off.func(off)
    installer = _parse(["gateway", "install", "--if-missing", "--start-on-login", "--no-start-now"],
                       gateway._cmd_install)
    installer.func(installer)
    status = setup_service.service_status()
    assert (status["installed"], status["enabled"], status["choice"]) == (True, False, "decline")
    settings = _parse(["gateway", "install", "--start-on-login", "--no-start-now"], gateway._cmd_install)
    settings.func(settings)
    status = setup_service.service_status()
    assert (status["installed"], status["enabled"], status["choice"]) == (True, True, "install")
    assert gateway._is_service_running()
    assert not any(set(op) & {"stop", "kill", "restart"} for op in _operations(calls))


@pytest.mark.platforms("posix")
def test_launchd_startup_off_then_on_keeps_the_live_gateway(tmp_path, monkeypatch):
    """Settings turns Startup off (``uninstall --decline --keep-running``) and back on (``install
    --start-on-login --no-start-now``) while launchd runs the gateway: the plist comes back, the
    label is enabled, and nothing boots the live job out (a bootstrap of the loaded label fails EIO,
    whose recovery is a bootout)."""
    import subprocess

    from hermes_cli import gateway_service_owner

    label, uid = "ai.hermes.gateway", os.getuid()
    plist = tmp_path / "LaunchAgents" / f"{label}.plist"
    state = SimpleNamespace(pid=4242, disabled={label}, ran=[])
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr(gateway, "is_managed", lambda: False)
    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda *a, **k: "launchd")
    monkeypatch.setattr(gateway, "_guard_named_profile_under_multiplexer", lambda **k: None)
    monkeypatch.setattr(gateway, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gateway, "get_launchd_label", lambda: label)
    monkeypatch.setattr(gateway, "_launchd_domain", lambda: f"gui/{uid}")
    monkeypatch.setattr(gateway, "_launchctl_supervised_pid", lambda _label: state.pid)
    monkeypatch.setattr(gateway, "_clear_launchd_unsupported_marker", lambda: None)
    monkeypatch.setattr(gateway_service_owner, "refuse_temp_home_service_write", lambda *a: False)
    monkeypatch.setattr(setup_service, "record_service_choice", lambda choice, config=None: None)

    def launchctl(cmd, *a, **k):
        state.ran.append(cmd)
        verb = cmd[1] if cmd[0] == "launchctl" else None
        if verb == "bootout":
            state.pid = None
        if verb == "bootstrap" and state.pid is not None:
            raise subprocess.CalledProcessError(5, cmd)
        if verb == "enable":
            state.disabled.discard(label)
        out = "".join(f'\t"{name}" => disabled\n' for name in state.disabled)
        return SimpleNamespace(returncode=0, stdout=out if verb == "print-disabled" else "", stderr="")

    monkeypatch.setattr(subprocess, "run", launchctl)
    plist.parent.mkdir()
    plist.write_text(gateway.generate_launchd_plist(), encoding="utf-8")
    state.disabled.clear()
    assert setup_service.service_enabled("launchd") is True
    off = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                 lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    off.func(off)
    assert setup_service.service_enabled("launchd") is False
    state.disabled.add(label)  # a label left disabled by launchctl must not keep login start off
    on = _parse(["gateway", "install", "--start-on-login", "--no-start-now"], gateway._cmd_install)
    on.func(on)
    assert not any(cmd[:2] in (["launchctl", "bootout"], ["launchctl", "bootstrap"]) for cmd in state.ran)
    assert state.pid == 4242
    assert plist.exists()
    assert setup_service.service_enabled("launchd") is True


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("opt_in", [False, True])
def test_launchd_reinstall_leaves_a_disabled_label_alone_unless_login_start_is_asked(tmp_path, monkeypatch, opt_in):
    """A plain reinstall or repair (setup, wizard, migrate) keeps a label disabled outside Hermes
    disabled; only the explicit ``--start-on-login`` opt-in runs ``launchctl enable``."""
    import subprocess

    from hermes_cli import gateway_launchd

    label = "ai.hermes.gateway"
    plist = tmp_path / "LaunchAgents" / f"{label}.plist"
    ran = []
    monkeypatch.setattr(gateway, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gateway, "get_launchd_label", lambda: label)
    monkeypatch.setattr(gateway, "_launchctl_label_supervising_process", lambda _label: True)
    monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **k: ran.append(cmd) or SimpleNamespace(
        returncode=0, stdout="", stderr=""))
    plist.parent.mkdir()
    plist.write_text(gateway.generate_launchd_plist(), encoding="utf-8")
    gateway_launchd.launchd_install(force=False, start_now=False, enable_on_startup=opt_in)
    enables = [cmd for cmd in ran if cmd[:2] == ["launchctl", "enable"]]
    assert enables == ([["launchctl", "enable", f"gui/{os.getuid()}/{label}"]] if opt_in else [])
    assert not any(cmd[:2] in (["launchctl", "bootout"], ["launchctl", "bootstrap"]) for cmd in ran)


@pytest.mark.platforms("linux")
def test_service_status_fails_loudly_when_the_enabled_probe_times_out(supervisor, monkeypatch, capsys):
    """A unit that exists but whose ``systemctl is-enabled`` times out is unknown, not Off: exit 1
    so Desktop offers Retry instead of a false ``installed:false, enabled:false``."""
    import subprocess
    from argparse import Namespace
    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status

    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    real = gateway._run_systemctl

    def hanging(args, *a, **k):
        if "is-enabled" in args:
            raise subprocess.TimeoutExpired(args, k.get("timeout", 10))
        return real(args, *a, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", hanging)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "error"


@pytest.mark.platforms("posix")
def test_launchd_enabled_probe_failure_is_not_reported_as_on(tmp_path, monkeypatch):
    import subprocess

    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<plist/>", encoding="utf-8")
    monkeypatch.setattr(gateway, "get_launchd_plist_path", lambda: plist)

    def hanging(cmd, *a, **k):
        raise subprocess.TimeoutExpired(cmd, k.get("timeout", 10))

    monkeypatch.setattr(subprocess, "run", hanging)
    with pytest.raises(subprocess.TimeoutExpired):
        setup_service.service_enabled("launchd")


def test_keep_running_checks_only_the_scope_it_disabled_and_refuses_inside_the_gateway(monkeypatch):
    """With user and system units both present, turning off the user unit succeeds even while the
    system unit stays enabled; from inside the gateway process it refuses like ``uninstall``."""
    from argparse import Namespace
    from gateway import systemd_scope

    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda **kw: "systemd")
    monkeypatch.setattr(gateway, "_systemd_scope_preamble", lambda verb, system, **k: system)
    monkeypatch.setattr(gateway, "get_systemd_unit_path", lambda system=False: Path("/nonexistent/hermes.service"))
    monkeypatch.setattr(setup_service, "_systemd_unit_enabled", lambda gw, system: system)
    setup_service.disable_login_service(Namespace(system=False))
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    with pytest.raises(SystemExit) as exc:
        setup_service.disable_login_service(Namespace(system=False))
    assert exc.value.code == 1


@pytest.mark.platforms("linux")
def test_uninstall_decline_is_not_saved_when_login_start_stays_on(supervisor, monkeypatch):
    from argparse import Namespace

    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    monkeypatch.setenv("DISABLE_FAIL", "1")
    args = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                  lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 1
    assert config_api.load_config()["gateway"]["service_install_choice"] == "install"


@pytest.mark.parametrize("removed", [True, False])
def test_windows_keep_running_removes_launchers_and_saves_decline_only_on_success(monkeypatch, removed):
    events = []

    class _Win:
        def uninstall(self):
            events.append("uninstall")

        def is_installed(self):
            return not removed

        def stop(self):
            pytest.fail("--keep-running never stops the gateway")

    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda **kw: "windows")
    monkeypatch.setattr(gateway, "_gw_windows", lambda: _Win())
    monkeypatch.setattr(config_api, "is_managed", lambda: False)
    monkeypatch.setattr(setup_service, "record_service_choice", events.append)
    args = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                  lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    if removed:
        args.func(args)
        assert events == ["uninstall", "decline"]
        return
    with pytest.raises(SystemExit) as exc:
        args.func(args)
    assert exc.value.code == 1
    assert events == ["uninstall"]


@pytest.mark.platforms("linux")
def test_recorded_choice_honours_env_refs_and_the_managed_overlay(supervisor, monkeypatch, tmp_path):
    from hermes_cli import managed_scope

    profile, _calls = supervisor
    (profile / "config.yaml").write_text("gateway:\n  service_install_choice: ${SERVICE_CHOICE}\n", encoding="utf-8")
    monkeypatch.setenv("SERVICE_CHOICE", "decline")
    assert setup_service._recorded_choice() == "decline"
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("gateway:\n  service_install_choice: install\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        assert setup_service._recorded_choice() == "install"
    finally:
        managed_scope.invalidate_managed_cache()
    assert sorted(p.name for p in profile.iterdir()) == ["config.yaml"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("marker", [None, "nixos"])
def test_service_status_cli_writes_nothing_under_hermes_home(tmp_path, marker):
    """The real ``hermes --profile default gateway service-status --json`` entrypoint answers before
    startup logging and boot maintenance, so an empty writable home and a minimal Nix-managed home
    stay exactly as they were. TMPDIR is set like a desktop session's, which keeps the bootstrap's
    temp-dir setup (shared by every command) out of the home."""
    import subprocess

    home = tmp_path / "home"
    home.mkdir()
    if marker:
        (home / ".managed").write_text(marker, encoding="utf-8")
    temp = tmp_path / "tmp"
    temp.mkdir()
    before = sorted(home.rglob("*"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), TMPDIR=str(temp))
    result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "--profile", "default", "gateway", "service-status", "--json"],
        cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    status = json.loads(result.stdout)
    assert (status["managed"], status["installed"], status["enabled"]) == (bool(marker), False, False)
    assert sorted(home.rglob("*")) == before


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
        "enabled": False,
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


@pytest.mark.platforms("linux")
def test_install_warns_without_traceback_when_enabled_probe_fails(supervisor, monkeypatch, capsys):
    """A hung/failing ``is-enabled`` probe during ``install --start-on-login --no-start-now`` or
    ``install --if-missing --start-on-login --no-start-now`` prints a clear warning without a
    traceback and leaves the recorded choice untouched."""
    from argparse import Namespace
    import subprocess

    config_api.save_config({"gateway": {"service_install_choice": None}})
    real = gateway._run_systemctl

    def hanging(args, *a, **k):
        if "is-enabled" in args:
            raise subprocess.TimeoutExpired(args, k.get("timeout", 10))
        return real(args, *a, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", hanging)
    capsys.readouterr()
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    out, err = capsys.readouterr()
    assert "could not confirm start-at-login" in (out + err).lower()
    assert gateway.get_systemd_unit_path().exists()
    assert config_api.load_config()["gateway"]["service_install_choice"] is None

    # Already-installed unit under --if-missing --start-on-login also warns cleanly and returns.
    gateway._cmd_install(Namespace(if_missing=True, force=False, system=False, run_as_user=None,
                                   start_now=False, start_on_login=True))
    out, err = capsys.readouterr()
    assert "could not confirm start-at-login" in (out + err).lower()
    assert config_api.load_config()["gateway"]["service_install_choice"] is None


@pytest.mark.platforms("linux")
def test_uninstall_keep_running_records_decline_and_warns_when_probe_fails(supervisor, monkeypatch, capsys):
    """If ``disable`` ran cleanly and only the post-disable ``is-enabled`` probe hangs/fails,
    ``uninstall --decline --keep-running`` warns without a traceback and still records ``decline``."""
    from argparse import Namespace
    import subprocess

    _profile, calls = supervisor
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    assert config_api.load_config()["gateway"]["service_install_choice"] == "install"
    real = gateway._run_systemctl

    def hanging(args, *a, **k):
        if "is-enabled" in args:
            raise subprocess.TimeoutExpired(args, k.get("timeout", 10))
        return real(args, *a, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", hanging)
    capsys.readouterr()
    args = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                  lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    args.func(args)
    out, err = capsys.readouterr()
    assert "could not confirm start-at-login" in (out + err).lower()
    assert any("disable" in op for op in _operations(calls))
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"


@pytest.mark.platforms("linux")
def test_service_status_errors_on_nonzero_systemctl_bus_failure_but_accepts_disabled(supervisor, monkeypatch, capsys):
    """Nonzero ``systemctl is-enabled`` is ``False`` only for known disabled/off states; operational
    errors such as ``Failed to connect to bus`` raise so ``service-status`` exits 1."""
    from argparse import Namespace
    import subprocess
    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status

    gateway._cmd_install(Namespace(start_now=False, start_on_login=False))
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["installed"], payload["enabled"]) == (True, False)

    real = gateway._run_systemctl
    for off_state in ("disabled", "masked", "masked-runtime", "static", "indirect", "not-found"):
        monkeypatch.setattr(
            gateway, "_run_systemctl",
            lambda args, *a, _s=off_state, **k: (
                subprocess.CompletedProcess(args, 1, stdout=f"{_s}\n", stderr="")
                if "is-enabled" in args else real(args, *a, **k)
            ),
        )
        assert setup_service.service_enabled("systemd") is False

    def bus_error(args, *a, **k):
        if "is-enabled" in args:
            return subprocess.CompletedProcess(
                args, 1, stdout="", stderr="Failed to connect to bus: No medium found\n",
            )
        return real(args, *a, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", bus_error)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "error"


@pytest.mark.platforms("posix")
def test_service_status_errors_on_nonzero_launchctl_print_disabled(tmp_path, monkeypatch, capsys):
    """A nonzero ``launchctl print-disabled`` with empty stdout must raise (exit 1 in
    ``service-status``), never report ``enabled: True``."""
    from argparse import Namespace
    import subprocess
    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status

    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<plist/>", encoding="utf-8")
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr(gateway, "_service_mgmt_blocked", lambda: False)
    monkeypatch.setattr(gateway, "_service_backend", lambda **kw: "launchd")
    monkeypatch.setattr(gateway, "_is_service_installed", lambda: True)
    monkeypatch.setattr(gateway, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gateway, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(setup_service, "_recorded_choice", lambda: None)
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, *a, **k: subprocess.CompletedProcess(
            cmd, 113, stdout="", stderr="Could not find domain for\n",
        ),
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "error"


@pytest.mark.platforms("linux")
def test_uninstall_decline_checks_only_targeted_scope_when_both_systemd_units_enabled(
    supervisor, monkeypatch, tmp_path
):
    """With both user and system systemd units enabled, ``uninstall --decline --keep-running``
    (and plain ``uninstall --decline``) disables/removes only the user unit, saves ``decline``,
    and exits 0 even though the system unit remains enabled."""
    from argparse import Namespace
    import subprocess

    _profile, _calls = supervisor
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    user_unit = gateway.get_systemd_unit_path(system=False)
    sys_unit = tmp_path / "etc-systemd" / user_unit.name
    sys_unit.parent.mkdir(parents=True)
    sys_unit.write_text(user_unit.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(
        gateway, "get_systemd_unit_path",
        lambda system=False: sys_unit if system else user_unit,
    )
    real = gateway._run_systemctl

    def scoped_systemctl(args, *a, system=False, **k):
        if system and "is-enabled" in args:
            return subprocess.CompletedProcess(args, 0, stdout="enabled\n", stderr="")
        return real(args, *a, system=system, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", scoped_systemctl)
    assert setup_service._systemd_unit_enabled(gateway, False) is True
    assert setup_service._systemd_unit_enabled(gateway, True) is True

    args = _parse(["gateway", "uninstall", "--decline", "--keep-running"],
                  lambda a: pytest.fail("--keep-running never runs the full uninstall"))
    args.func(args)
    assert setup_service._systemd_unit_enabled(gateway, False) is False
    assert setup_service._systemd_unit_enabled(gateway, True) is True
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"

    # Re-enable user unit and verify plain ``uninstall --decline`` (without --keep-running) too.
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    assert config_api.load_config()["gateway"]["service_install_choice"] == "install"
    args = _parse(["gateway", "uninstall", "--decline"], gateway._cmd_uninstall)
    args.func(args)
    assert not user_unit.exists()
    assert setup_service._systemd_unit_enabled(gateway, True) is True
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"


@pytest.mark.platforms("linux")
def test_install_decline_says_existing_enabled_service_stays_on(supervisor, capsys):
    """``gateway install --decline`` when a login service is already enabled saves the decline
    and tells the user plainly that their existing service stays on."""
    from argparse import Namespace

    _profile, _calls = supervisor
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    capsys.readouterr()

    args = _parse(["gateway", "install", "--decline"], gateway._cmd_install)
    args.func(args)
    out = capsys.readouterr().out
    assert "existing login service stays on" in out
    assert "hermes gateway uninstall --keep-running" in out
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"
    assert setup_service.service_enabled("systemd") is True


@pytest.mark.platforms("linux")
def test_install_decline_warns_when_existing_service_probe_fails(supervisor, monkeypatch, capsys):
    """If probing existing login state fails during ``install --decline``, save ``decline``
    and warn via ``_probe_login_enabled`` instead of printing the plain no-service message."""
    from argparse import Namespace
    import subprocess

    _profile, _calls = supervisor
    gateway._cmd_install(Namespace(start_now=False, start_on_login=True))
    capsys.readouterr()

    real = gateway._run_systemctl

    def timeout_on_is_enabled(args, *a, **k):
        if "is-enabled" in args:
            raise subprocess.TimeoutExpired(args, 10)
        return real(args, *a, **k)

    monkeypatch.setattr(gateway, "_run_systemctl", timeout_on_is_enabled)
    args = _parse(["gateway", "install", "--decline"], gateway._cmd_install)
    args.func(args)
    out = capsys.readouterr().out
    assert "could not confirm whether an existing login service is still enabled" in out
    assert "Gateway service declined. Install it any time" not in out
    assert config_api.load_config()["gateway"]["service_install_choice"] == "decline"


@pytest.mark.platforms("linux")
def test_unreadable_config_does_not_silently_drop_saved_decline_or_fake_null_status(supervisor, capsys):
    """A corrupt config.yaml must not turn into ``choice: null`` (which would make ``--if-missing``
    ignore a saved decline or make Desktop onboarding re-offer)."""
    from argparse import Namespace
    import json
    from hermes_cli.gateway_runtime_cli import cmd_gateway_service_status

    _profile, _calls = supervisor
    config_api.get_config_path().write_text("gateway:\n  service_install_choice: [unclosed\n", encoding="utf-8")

    # --if-missing warns and skips rather than treating unreadable config as unanswered.
    gateway._cmd_install(Namespace(
        if_missing=True, force=False, system=False, run_as_user=None,
        start_now=False, start_on_login=True,
    ))
    out = capsys.readouterr().out
    assert "Could not read saved gateway service choice" in out
    assert not gateway.get_systemd_unit_path().exists()

    # service-status --json exits 1 with reason:error so Desktop offers Retry instead of choice:null.
    with pytest.raises(SystemExit) as exc:
        cmd_gateway_service_status(Namespace(json=True))
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "error"
