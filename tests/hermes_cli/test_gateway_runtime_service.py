"""Installed identity proofs at inert native supervisor executable boundaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case,reason", [
    ("custom", "deadline"), ("named", "deadline"), ("alias", "deadline"),
    ("default", "deadline"),
    ("wrong_home", "profile_mismatch"), ("wrong_user", "service_account_mismatch"),
    ("missing_identity", "service_identity_unverified"),
    ("omitted_empty_exec_lists", "deadline"),
    ("env_file", "service_identity_unverified"), ("dynamic_user", "service_identity_unverified"),
    ("wrong_command", "service_identity_unverified"), ("command_profile", "profile_mismatch"),
    ("dropin_home", "profile_mismatch"), ("manager_home", "profile_mismatch"),
])
def test_ensure_checks_effective_service_binding_before_start(tmp_path, monkeypatch, case, reason):
    from hermes_cli import gateway_runtime as runtime
    from hermes_cli.gateway_runtime_service import service_suffix

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / (".hermes" if case == "default" else "custom root")
    if case == "named":
        home = home / "profiles" / "worker"
    home.mkdir(mode=0o700, parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    suffix = service_suffix(home)
    unit = tmp_path / ".config/systemd/user" / f"hermes-gateway{'-' + suffix if suffix else ''}.service"
    unit.parent.mkdir(parents=True)
    unit.write_text(f'[Service]\nExecStart={sys.executable} -m hermes_cli.main gateway run\nEnvironment="HERMES_HOME={home}"\n', encoding="utf-8")
    original = unit.read_bytes()
    configured = home
    if case in {"wrong_home", "dropin_home"}:
        configured = tmp_path / "unrequested"
    if case == "wrong_home":
        unit.write_text(f'[Service]\nEnvironment="HERMES_HOME={configured}"\n', encoding="utf-8")
        original = unit.read_bytes()
    if case == "dropin_home":
        override = unit.parent / (unit.name + '.d') / 'override.conf'
        override.parent.mkdir()
        override.write_text(f'[Service]\nEnvironment="HERMES_HOME={configured}"\n', encoding="utf-8")
    if case == "alias":
        configured = tmp_path / "alias"
        configured.symlink_to(home, target_is_directory=True)
    command = f'{sys.executable} -m hermes_cli.main gateway run'
    if case == "named":
        command += " --profile worker"
    if case == "command_profile":
        command += " --profile stranger"
    if case == "wrong_command":
        command = '/bin/echo hermes_cli.main gateway run'
    props = dict(LoadState="loaded", ActiveState="inactive", SubState="dead", UnitFileState="enabled",
                 User=str(os.getuid()), DynamicUser="no", Environment=f'"HERMES_HOME={configured}" "HERMES_SUPERVISED_CHILD=1"',
                 EnvironmentFiles="", PassEnvironment="", UnsetEnvironment="", PAMName="",
                 RootDirectory="", RootImage="", ExecStartPre="", ExecCondition="",
                 ExecStart=f'{{ path={command.split()[0]} ; argv[]={command} ; ignore_errors=no ; }}',
                 DropInPaths=str(unit.parent / (unit.name + '.d') / 'override.conf') if case == "dropin_home" else "")
    manager_env = ""
    if case == "wrong_user":
        props['User'] = str(os.getuid() + 1)
    if case == "missing_identity":
        props = {k: props[k] for k in ("LoadState", "ActiveState", "SubState", "UnitFileState")}
    if case == "omitted_empty_exec_lists":
        # systemd >= 25x prints nothing for empty exec-command lists and
        # EnvironmentFiles even under --all; absence there means empty, not unknown.
        for key in ("ExecStartPre", "ExecCondition", "EnvironmentFiles"):
            del props[key]
    if case == "env_file":
        env_file = tmp_path / "override.env"
        env_file.write_text(f'HERMES_HOME={tmp_path / "other"}\n', encoding="utf-8")
        props['EnvironmentFiles'] = f'{env_file} (ignore_errors=no)'
    if case == "dynamic_user":
        props['DynamicUser'] = 'yes'
    if case == "manager_home":
        props['Environment'] = 'HERMES_SUPERVISED_CHILD=1'
        manager_env = f'HERMES_HOME={tmp_path / "other"}\n'
    if case == "default":
        # An older default install may rely on the user manager's HOME.
        props['Environment'] = 'HERMES_SUPERVISED_CHILD=1'
        manager_env = f'HOME={tmp_path}\n'
    definition = tmp_path / "effective.json"
    definition.write_text(json.dumps({'props': props, 'system': False, 'env': manager_env}), encoding="utf-8")
    calls = tmp_path / 'calls.jsonl'
    executable = tmp_path / 'inert-supervisor'
    executable.write_text('#!' + sys.executable + '\nimport json,sys\nfrom pathlib import Path\n'
        + f'p=Path({str(tmp_path)!r})\nd=json.loads((p/"effective.json").read_text())\n'
        + 'with (p/"calls.jsonl").open("a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        + 'if "show-environment" in sys.argv: print(d["env"])\n'
        + 'elif "show" in sys.argv:\n'
        + ' if ("--user" not in sys.argv) == d["system"]: print("\\n".join(k+"="+v for k,v in d["props"].items()))\n'
        + ' else: print("LoadState=not-found")\n'
        + 'elif "start" not in sys.argv: sys.exit(91)\n', encoding='utf-8')
    executable.chmod(0o700)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    from hermes_cli import gateway as gw
    monkeypatch.setattr(gw, "_systemctl_cmd", lambda system=False: [str(executable)] + ([] if system else ["--user"]))
    result = runtime.ensure_gateway_runtime(home, timeout=3.0)
    assert result.reason_code == reason
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    starts = [cmd for cmd in commands if 'start' in cmd]
    assert len(starts) == (1 if reason == 'deadline' else 0)
    assert all('--no-ask-password' in cmd for cmd in starts)
    assert unit.read_bytes() == original
    assert not (home / 'logs').exists()


@pytest.mark.parametrize("configured,command,reason", [
    ("requested", "gateway", None), ("other", "gateway", "profile_mismatch"),
    ("requested", "echo", "service_identity_unverified"),
    (None, "gateway", "service_identity_unverified"),
    ("requested", "unsupervised", "service_identity_unverified"),
    ("requested", "wrong_account", "service_account_mismatch"),
])
def test_loaded_launchd_identity_is_independent_of_disk(configured, command, reason, tmp_path):
    from hermes_cli.gateway_runtime_service_identity import verify_launchd_loaded
    home = tmp_path / "requested"
    argv = [sys.executable, "-m", "hermes_cli.main", "gateway", "run"]
    if command == "echo":
        argv = ["/bin/echo", "hermes_cli.main", "gateway", "run"]
    environment = f"HERMES_HOME => {tmp_path / configured}" if configured else ""
    output = "gui/123/ai.hermes.gateway = {\n\tstate = not running\n\tprogram = " + argv[0] + "\n\targuments = {\n" + "\n".join("\t\t" + a for a in argv) + "\n\t}\n\tenvironment = {\n\t\t" + environment + "\n\t}\n}"
    if command != "unsupervised":
        output = output.replace("\n\tenvironment = {\n", "\n\tenvironment = {\n\t\tHERMES_SUPERVISED_CHILD => 1\n")
    if command == "wrong_account":
        output = output.replace("\n\tstate", "\n\tusername = other\n\tstate")
    if reason:
        with pytest.raises(ValueError, match=reason):
            verify_launchd_loaded(output, home, uid=123, username="owner")
    else:
        verify_launchd_loaded(output, home, uid=123, username="owner")


def _launchd_gateway_command(tmp_path, monkeypatch, *, store, profile=""):
    """The gateway command generate_launchd_plist persists, from a store Python or an external one."""
    from hermes_cli import _launchers, gateway as gw
    from hermes_cli.gateway_launchd import _timestamped_stderr_gateway_command
    monkeypatch.setattr(gw, "PROJECT_ROOT", tmp_path / "hermes-agent")
    monkeypatch.setattr(gw, "get_python_path", lambda: sys.executable)
    monkeypatch.setattr(gw, "_profile_arg", lambda *a, **k: profile)
    monkeypatch.setattr(_launchers, "resolve_store_python", lambda *a, **k: Path(sys.executable) if store else None)
    return _timestamped_stderr_gateway_command(tmp_path / "logs" / "gateway.error.log", external_supervisor=True)


@pytest.mark.platforms("linux", "macos")  # launchd ProgramArguments are POSIX shell-quoted
@pytest.mark.parametrize("case,reason", [
    ("store", None), ("inline", None), ("store_profile", "profile_mismatch"),
    ("chained_shell", "service_identity_unverified"), ("substituted_shell", "service_identity_unverified"),
    ("extra_jxa", "service_identity_unverified"), ("foreign_osascript", "service_identity_unverified"),
    ("tampered_bootstrap", "service_identity_unverified"), ("arbitrary_inline", "service_identity_unverified"),
    ("other_run_module", "service_identity_unverified"),
    ("foreign_root_store", "service_identity_unverified"), ("foreign_root_inline", "service_identity_unverified"),
    ("other_home", "foreign_root"), ("osascript_non_gateway", "service_identity_unverified"),
    ("own_wrapper_foreign_inner", "service_identity_unverified"),
    ("osascript_foreign_bare", "service_identity_unverified"),
    ("osascript_legacy_module", "service_identity_unverified"),
])
def test_launchd_verifies_the_osascript_wrapped_command_the_installer_writes(case, reason, tmp_path, monkeypatch):
    """The Local Network wrapper (#71206) is unwrapped only as its exact template, and the command inside
    is held to the same gateway identity as a bare ProgramArguments, on disk and as launchd loaded it."""
    import plistlib
    from hermes_cli.gateway_launchd import launchd_program_arguments
    from hermes_cli.gateway_runtime_service_identity import verify_launchd_loaded, verify_launchd_plist
    home = tmp_path / ".hermes"
    from hermes_cli import gateway as gw
    command = _launchd_gateway_command(tmp_path, monkeypatch,
                                       store=case not in {"inline", "tampered_bootstrap", "foreign_root_inline"},
                                       profile="--profile stranger" if case == "store_profile" else "")
    if case.startswith("foreign_root"):  # the installer's own output, written for another checkout
        from hermes_cli.gateway_launchd import _timestamped_stderr_gateway_command
        root = gw.PROJECT_ROOT
        monkeypatch.setattr(gw, "PROJECT_ROOT", tmp_path / "other-checkout")
        command = _timestamped_stderr_gateway_command(tmp_path / "logs" / "gateway.error.log", external_supervisor=True)
        monkeypatch.setattr(gw, "PROJECT_ROOT", root)
    if case in {"own_wrapper_foreign_inner", "osascript_foreign_bare"}:
        # The installer's own gateway command for ANOTHER checkout: inside OUR stderr wrapper, or bare
        # inside the Local Network wrapper. Neither is a launcher this install root writes.
        from hermes_cli._launchers import installation_command
        foreign = installation_command(tmp_path / "other-checkout", ["gateway", "run", "--external-supervisor"],
                                       python=sys.executable)
        assert Path(foreign[0]).name == "hermes"
        command = foreign if case == "osascript_foreign_bare" else installation_command(
            gw.PROJECT_ROOT, ["--error-log", str(tmp_path / "logs" / "gateway.error.log"), "--", *foreign],
            module="hermes_cli.stderr_timestamp", python=sys.executable)
    if case == "osascript_legacy_module":
        # The legacy ``python -m`` form from any interpreter: accepted unwrapped, never written inside osascript.
        command = [sys.executable, "-m", "hermes_cli.stderr_timestamp", "--error-log",
                   str(tmp_path / "logs" / "gateway.error.log"), "--",
                   sys.executable, "-m", "hermes_cli.main", "gateway", "run", "--external-supervisor"]
    if case == "osascript_non_gateway":
        command = ["/bin/sh", "-c", "id"]
    if case == "tampered_bootstrap":
        tampered = command[3].replace("import hermes_bootstrap; ", "import hermes_bootstrap; print('injected'); ")
        assert tampered != command[3]
        command[3] = tampered
    if case == "arbitrary_inline":
        command = [sys.executable, "-I", "-c", "print('injected')", *command[3:]]
    if case == "other_run_module":
        command[2] = "other_module"
    argv = launchd_program_arguments(command, tmp_path / "logs" / "gateway.log", tmp_path / "logs" / "gateway.error.log")
    shell_edits = {"chained_shell": (" >> ", "; id >> "), "substituted_shell": (" gateway run", " $(id) gateway run")}
    if case in shell_edits:
        edited = argv[4].replace(*shell_edits[case], 1)
        assert edited != argv[4]
        argv[4] = edited
    if case == "extra_jxa":
        argv[4] += ' $.system("id");'
    if case == "foreign_osascript":
        argv[0] = str(tmp_path / "osascript")
    env = dict(HERMES_HOME=str(home if case != "other_home" else tmp_path / "elsewhere" / ".hermes"),
               HERMES_SUPERVISED_CHILD="1")
    definition = plistlib.loads(plistlib.dumps(dict(Label="ai.hermes.gateway", ProgramArguments=argv, EnvironmentVariables=env)))
    output = ("gui/123/ai.hermes.gateway = {\n\tstate = not running\n\tprogram = " + argv[0] + "\n\targuments = {\n"
              + "\n".join("\t\t" + arg for arg in argv) + "\n\t}\n\tenvironment = {\n"
              + "".join(f"\t\t{key} => {value}\n" for key, value in env.items()) + "\t}\n}")
    for verify in (lambda: verify_launchd_plist(definition, "ai.hermes.gateway", home),
                   lambda: verify_launchd_loaded(output, home, uid=123, username="owner")):
        if reason:
            with pytest.raises(ValueError, match=reason):
                verify()
        else:
            verify()


def _installed_vbs(home, configured):
    """The current installed launcher grammar; no script is executed."""
    script = home / 'gateway.vbs'
    script.write_text("\n".join([
        "' Hermes Agent Gateway", "Option Explicit", "Dim sh, env, existing_pp",
        'Set sh = CreateObject("WScript.Shell")', 'Set env = sh.Environment("PROCESS")',
        f'env.Item("HERMES_HOME") = "{configured}"',
        'env.Item("HERMES_SUPERVISED_CHILD") = "1"',
        'env.Item("VIRTUAL_ENV") = "C:\\Hermes"',
        'existing_pp = env.Item("PYTHONPATH")', 'If Len(existing_pp) > 0 Then',
        '  env.Item("PYTHONPATH") = "C:\\Hermes;" & existing_pp', 'Else',
        '  env.Item("PYTHONPATH") = "C:\\Hermes"', 'End If',
        f'sh.CurrentDirectory = "{home}"',
        f'sh.Run "{sys.executable} -m hermes_cli.main gateway run", 0, False',
    ]) + "\n", encoding='utf-8')
    return script


def _as_schtasks_exports(xml):
    """``schtasks /Query /XML`` omits elements holding the Windows default (seen on a real host)."""
    return xml.replace('<RunLevel>LeastPrivilege</RunLevel>', '').replace('<Enabled>true</Enabled>\n    <Hidden>', '<Hidden>')


@pytest.mark.parametrize("case,reason", [
    ("bound", None), ("utf16", None), ("wrong_home", "profile_mismatch"),
    ("wrong_user", "service_account_mismatch"), ("missing_user", "service_identity_unverified"),
    ("extra_action", "service_identity_unverified"), ("disabled", "service_disabled"),
    ("unknown_script", "service_identity_unverified"), ("malformed_xml", "service_identity_unverified"),
    ("schtasks_export", None), ("elevated", "service_identity_unverified"),
    ("empty_run_level", "service_identity_unverified"), ("empty_enabled", "service_disabled"),
])
def test_task_xml_binds_actual_action_and_principal(case, reason, tmp_path):
    from hermes_cli.gateway_runtime_service_identity import verify_windows_task
    from hermes_cli.gateway_windows import _build_scheduled_task_xml
    home = tmp_path / 'requested'
    home.mkdir()
    script = _installed_vbs(home, str(home if case != 'wrong_home' else tmp_path / 'other'))
    user = 'DOMAIN\\owner'
    xml = _build_scheduled_task_xml('Hermes_Gateway', script, user)
    if case == 'schtasks_export':
        xml = _as_schtasks_exports(xml)
    if case == 'elevated':  # an explicit non-default value is still refused
        xml = xml.replace('<RunLevel>LeastPrivilege</RunLevel>', '<RunLevel>HighestAvailable</RunLevel>')
    if case == 'empty_run_level':  # present but empty is not "absent": still refused
        xml = xml.replace('<RunLevel>LeastPrivilege</RunLevel>', '<RunLevel></RunLevel>')
    if case == 'empty_enabled':
        xml = xml.replace('<Enabled>true</Enabled>\n    <Hidden>', '<Enabled></Enabled>\n    <Hidden>')
    if case == 'wrong_user':
        xml = xml.replace(user, 'DOMAIN\\other')
    if case == 'missing_user':
        xml = xml.replace(f'<UserId>{user}</UserId>', '')
    if case == 'extra_action':
        xml = xml.replace('</Actions>', '<Exec><Command>other.exe</Command></Exec></Actions>')
    if case == 'disabled':
        xml = xml.replace('<Enabled>true</Enabled>', '<Enabled>false</Enabled>')
    if case == 'utf16':
        xml = xml.encode('utf-16')
    if case == 'malformed_xml':
        xml = '<Task>'
    if case == 'unknown_script':
        script.write_text('MsgBox "not a gateway"', encoding='utf-8')
    if reason:
        with pytest.raises(ValueError, match=reason):
            verify_windows_task(xml, home, user, 'S-1-5-21-123')
    else:
        verify_windows_task(xml, home, user, 'S-1-5-21-123')


def test_task_launcher_for_a_non_ascii_home_is_utf16_and_still_verifies(tmp_path, monkeypatch):
    """wscript.exe reads a BOM-less .vbs in the ANSI code page, so a non-ASCII HERMES_HOME (any CJK or
    accented Windows username) reached python garbled and the gateway died before logging. The installed
    launcher is UTF-16 with a BOM; ensure must verify it, and a UTF-8 one an older version wrote."""
    import codecs
    from hermes_cli import gateway_windows
    from hermes_cli.gateway_runtime_service_identity import verify_windows_task

    home = tmp_path / 'Usuário 方舟'
    script = home / 'gateway-service' / 'Hermes_Gateway.cmd'
    script.parent.mkdir(parents=True)
    monkeypatch.setattr(gateway_windows, '_assert_windows', lambda: None)
    monkeypatch.setattr(gateway_windows, 'get_task_script_path', lambda: script)
    monkeypatch.setattr(gateway_windows, '_launcher_settings', lambda: (sys.executable, str(home), str(home), ''))
    launcher = gateway_windows._write_task_script().with_suffix('.vbs')
    raw = launcher.read_bytes()
    assert raw.startswith(codecs.BOM_UTF16_LE) and str(home) in raw.decode('utf-16')
    user = 'DOMAIN\\owner'
    xml = gateway_windows._build_scheduled_task_xml('Hermes_Gateway', launcher, user)
    verify_windows_task(xml, home, user, 'S-1-5-21-123')
    launcher.write_bytes(raw.decode('utf-16').encode('utf-8'))
    verify_windows_task(xml, home, user, 'S-1-5-21-123')


@pytest.mark.parametrize("installed", [True, False])
def test_task_discovery_skips_listing_lines_that_are_not_task_rows(tmp_path, monkeypatch, installed):
    """An orphaned TaskCache entry (OEM leftovers) makes ``schtasks /Query /FO CSV`` print a localized
    one-field diagnostic among the rows (#142140). That refused every cold start with
    service_state_unknown, task or not. Such lines are skipped; one naming our task still never counts."""
    from types import SimpleNamespace
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli.gateway_windows import _build_scheduled_task_xml

    home = tmp_path / "profile"
    home.mkdir()
    script = _installed_vbs(home, str(home))
    name = "Hermes_Gateway_" + service.service_suffix(home)
    account, sid = "DESKTOP-1\\owner", "S-1-5-21-123"
    listing = ('"\\Microsoft\\Windows\\Defrag\\ScheduledDefrag","N/A","Ready"\r\n'
               '错误: 任务映像已损坏或已篡改。\r\n'
               f'"\\{name}","N/A"\r\n')
    if installed:
        listing += f'"\\{name}","N/A","Ready"\r\n'
    # whoami first: it is queried with /FO CSV too.
    out = {"whoami.exe": f'"{account}","{sid}"\r\n', "/XML": _build_scheduled_task_xml(name, script, account),
           "/FO": listing}
    queries = []

    def run(argv, *_args, **_kwargs):
        queries.append(argv)
        return SimpleNamespace(returncode=0, stdout=next(text for key, text in out.items() if key in argv).encode())

    monkeypatch.setattr(service, "_run", run)
    found = service._windows(home, time.monotonic() + 5)
    if installed:
        assert found is not None and found.start_argv == ("schtasks.exe", "/Run", "/TN", name)
    else:
        assert found is None and len(queries) == 1


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("case,reason", [("loaded_good_disk_wrong", None), ("loaded_wrong_disk_good", "profile_mismatch"), ("bootstrap", None)])
def test_native_launchd_checks_loaded_job_before_disk(case, reason, tmp_path, monkeypatch):
    import plistlib
    import pwd
    from types import SimpleNamespace
    from hermes_cli import gateway_runtime_service as service
    home = tmp_path / 'profile'
    home.mkdir(mode=0o700)
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: SimpleNamespace(pw_dir=str(tmp_path), pw_name="owner"))
    label = 'ai.hermes.gateway' + ('-' + service.service_suffix(home) if service.service_suffix(home) else '')
    plist = tmp_path / 'Library/LaunchAgents' / (label + '.plist')
    plist.parent.mkdir(parents=True)
    argv = [sys.executable, '-m', 'hermes_cli.main', 'gateway', 'run']
    disk_home = tmp_path / 'wrong' if case == 'loaded_good_disk_wrong' else home
    plist.write_bytes(plistlib.dumps(dict(Label=label, ProgramArguments=argv,
        EnvironmentVariables=dict(HERMES_HOME=str(disk_home), HERMES_SUPERVISED_CHILD='1'))))
    original = plist.read_bytes()
    loaded_home = tmp_path / 'wrong' if case == 'loaded_wrong_disk_good' else home
    output = 'gui/' + str(os.getuid()) + '/' + label + ' = {\n\tstate = not running\n\tprogram = ' + argv[0] + '\n\targuments = {\n' + '\n'.join('\t\t' + arg for arg in argv) + '\n\t}\n\tenvironment = {\n\t\tHERMES_HOME => ' + str(loaded_home) + '\n\t\tHERMES_SUPERVISED_CHILD => 1\n\t}\n}'
    peer = tmp_path / 'supervisor.py'
    peer.write_text('import sys\n' + f'output={output!r}\nbootstrap={case == "bootstrap"!r}\n' +
        'if "print" in sys.argv:\n sys.exit(113) if bootstrap or any(a.startswith("user/") for a in sys.argv) else print(output)\n', encoding='utf-8')
    actual = subprocess.run
    calls = []
    def boundary(argv, **kw):
        assert argv[0] == 'launchctl'
        calls.append(argv)
        return actual([sys.executable, str(peer), *argv[1:]], **kw)
    monkeypatch.setattr(subprocess, 'run', boundary)
    if reason:
        with pytest.raises(service.RuntimeStartError, match=reason):
            service.discover_existing_gateway_service(home, deadline=time.monotonic()+5)
        assert all(a[1] == 'print' for a in calls)
    else:
        found = service.discover_existing_gateway_service(home, deadline=time.monotonic()+5)
        assert found is not None
        service.start_existing_gateway_service(found, deadline=time.monotonic()+5)
        assert calls[-1][1] == ('bootstrap' if case == 'bootstrap' else 'kickstart')
    assert plist.read_bytes() == original


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("wrong", [False, True])
def test_native_task_query_uses_installed_xml_and_vendor_launcher(wrong, tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli.gateway_windows import _build_gateway_vbs_script, _build_scheduled_task_xml
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    script = home / 'gateway.vbs'
    # newline='' mirrors the installer's _atomic_write: the template is already CRLF and
    # Windows text mode would otherwise double it to \r\r\n, which is not the vendor template.
    script.write_text(_build_gateway_vbs_script(sys.executable, str(home), str(home), ''), encoding='utf-8', newline='')
    original = script.read_bytes()
    # whoami is read-only native account evidence; no task-manager mutation.
    identity = subprocess.run(['whoami.exe', '/USER', '/FO', 'CSV', '/NH'], stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=False)
    from hermes_cli.gateway_windows import _schtasks_encoding
    import csv
    _account, sid = next(csv.reader(identity.stdout.decode(_schtasks_encoding()).splitlines()))
    suffix = service.service_suffix(home)
    name = 'Hermes_Gateway' + ('_' + suffix if suffix else '')
    xml = _build_scheduled_task_xml(name, script, 'S-1-5-18' if wrong else sid)
    # schtasks is a stand-in. Return its wire bytes directly instead of spending
    # the discovery budget starting a Python interpreter for each query.
    row = f'"\\{name}","N/A","Ready"\r\n'.encode('ascii')
    actual = subprocess.run
    calls = []

    def boundary(argv, **kw):
        if argv[0] == 'whoami.exe':
            return actual(argv, **kw)
        assert argv[0] == 'schtasks.exe'
        calls.append(argv)
        if '/XML' in argv:
            out = xml.encode('utf-16')
        elif '/Query' in argv:
            out = row
        else:
            assert '/Run' in argv
            out = b''
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr=b'')

    monkeypatch.setattr(subprocess, 'run', boundary)
    if wrong:
        with pytest.raises(service.RuntimeStartError, match='service_account_mismatch'):
            service.discover_existing_gateway_service(home, deadline=time.monotonic()+5)
        assert not any('/Run' in a for a in calls)
    else:
        found = service.discover_existing_gateway_service(home, deadline=time.monotonic()+5)
        assert found is not None
        service.start_existing_gateway_service(found, deadline=time.monotonic()+5)
        assert sum('/Run' in a for a in calls) == 1
    assert script.read_bytes() == original


@pytest.mark.platforms("linux")
def test_service_definition_reads_reject_fifo_without_waiting(tmp_path):
    from hermes_cli.gateway_runtime_service_identity import read_definition
    regular = tmp_path / 'regular'
    regular.write_bytes(b'installed definition')
    assert read_definition(regular) == regular.read_bytes()
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo, 0o600)
    with pytest.raises(ValueError, match='service_identity_unverified'):
        read_definition(fifo)


@pytest.mark.parametrize("outer", ["python", "echo"])
def test_gateway_wrapper_requires_actual_python_entrypoint(outer, tmp_path):
    from hermes_cli.gateway_runtime_service_identity import verify_gateway_argv
    argv = [sys.executable if outer == 'python' else '/bin/echo', '-m', 'hermes_cli.stderr_timestamp', '--error-log', str(tmp_path / 'error.log'), '--', sys.executable, '-m', 'hermes_cli.main', 'gateway', 'run']
    if outer == 'echo':
        with pytest.raises(ValueError, match='service_identity_unverified'):
            verify_gateway_argv(argv, tmp_path)
    else:
        verify_gateway_argv(argv, tmp_path)


def test_android_python_reaches_the_unmanaged_start(tmp_path, monkeypatch):
    """Termux is supported and has no service manager; Python 3.13+ there reports
    sys.platform == "android". Ensure must start the gateway unmanaged, not refuse the platform."""
    from hermes_cli import gateway_runtime as runtime, gateway_runtime_service as service, gateway_runtime_start as start

    home = tmp_path / "profile"
    home.mkdir(mode=0o700)
    spawned = []
    monkeypatch.setattr(service.sys, "platform", "android")
    monkeypatch.setattr(service, "_run", lambda *a, **k: pytest.fail("no supervisor to query on Android"))
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", lambda *a, **k: runtime.GatewayDiscovery("absent"))
    monkeypatch.setattr(start, "spawn_unmanaged_gateway", lambda target, **k: spawned.append(Path(target)))
    result = runtime.ensure_gateway_runtime(home, timeout=0.3)
    assert result.reason_code != "unsupported_supervisor_platform"
    assert spawned == [home.resolve()]


def test_s6_runtime_ensure_starts_the_registered_gateway_slot(tmp_path, monkeypatch):
    """A Docker TUI client starts its s6 gateway instead of probing systemd."""
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli import service_manager

    home = tmp_path / "data"
    home.mkdir()
    scandir = tmp_path / "run-service"
    (scandir / "gateway-default").mkdir(parents=True)
    started = []

    class FakeS6ServiceManager:
        def __init__(self):
            self.scandir = scandir

        def is_running(self, name):
            assert name == "gateway-default"
            return False

        def start(self, name):
            started.append(name)

    monkeypatch.setattr(service_manager, "_s6_running", lambda: True)
    monkeypatch.setattr(service_manager, "S6ServiceManager", FakeS6ServiceManager)
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs: (
        str(home) if str(path).replace("\\", "/") == "/run/s6/container_environment/HERMES_HOME"
        else read_text(path, *args, **kwargs)))
    monkeypatch.setattr(service, "_systemd", lambda *_args: pytest.fail("s6 must not probe systemd"))

    found = service.discover_existing_gateway_service(home, deadline=time.monotonic() + 5)

    assert found is not None and found.backend == "s6"
    service.start_existing_gateway_service(found, deadline=time.monotonic() + 5)
    assert started == ["gateway-default"]


def test_s6_command_timeout_ends_at_the_runtime_deadline(tmp_path, monkeypatch):
    """A hung s6-svstat or s6-svc reaches ensure as its deadline, not an uncaught TimeoutExpired."""
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli import service_manager

    home = tmp_path / "data"
    home.mkdir()
    scandir = tmp_path / "run-service"
    (scandir / "gateway-default").mkdir(parents=True)

    def hang(cmd, *_args, timeout=5, **_kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(service_manager, "_s6_running", lambda: True)
    monkeypatch.setattr(service_manager, "_s6_run", hang)
    monkeypatch.setattr(service_manager.S6ServiceManager, "__init__",
                        lambda self: setattr(self, "scandir", scandir))
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs: (
        str(home) if str(path).replace("\\", "/") == "/run/s6/container_environment/HERMES_HOME"
        else read_text(path, *args, **kwargs)))

    with pytest.raises(TimeoutError):
        service.discover_existing_gateway_service(home, deadline=time.monotonic() + 5)
    stopped = service.ExistingService("s6", ("gateway-default",), False)
    with pytest.raises(TimeoutError):
        service.start_existing_gateway_service(stopped, deadline=time.monotonic() + 5)


def test_windows_startup_folder_entry_still_restarts_a_stopped_owner(tmp_path, monkeypatch):
    """The Startup-folder fallback is login persistence only (no start verb, no identity): with it
    present and no Scheduled Task registered, ensure takes the same detached direct spawn manual
    `hermes gateway start` uses instead of refusing until the next login."""
    from types import SimpleNamespace
    from hermes_cli import gateway_runtime as runtime, gateway_runtime_service as service, gateway_runtime_start as start
    from hermes_cli import gateway_windows

    home = tmp_path / "profile"
    home.mkdir(mode=0o700)
    startup = tmp_path / "Startup"
    startup.mkdir()
    (startup / f"Hermes_Gateway_{service.service_suffix(home)}.vbs").write_text("' fallback\r\n")
    monkeypatch.setattr(gateway_windows, "_startup_dir", lambda: startup)
    queries, spawned = [], []
    monkeypatch.setattr(service, "_run", lambda argv, *a, **k: queries.append(argv) or SimpleNamespace(returncode=0, stdout=b""))
    monkeypatch.setattr(service.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "discover_gateway_endpoint", lambda *a, **k: runtime.GatewayDiscovery("absent"))
    monkeypatch.setattr(start, "spawn_unmanaged_gateway", lambda target, **k: spawned.append(Path(target)))
    result = runtime.ensure_gateway_runtime(home, timeout=0.3)
    assert result.reason_code != "startup_service_requires_login"
    assert spawned == [home.resolve()]
    assert all(argv[:2] == ["schtasks.exe", "/Query"] for argv in queries)  # nothing installed or run


@pytest.mark.platforms("windows")
def test_task_discovery_reads_localized_schtasks_output(tmp_path, monkeypatch):
    """A localized host (zh-CN, console cp936) with Python in UTF-8 mode: schtasks and whoami write
    cp936 bytes, and /XML declares UTF-16 over them with the defaults elided (#139083, #139013).
    The installed task must still be verified, not refused as service_identity_unverified."""
    from types import SimpleNamespace
    from hermes_cli import gateway_runtime_service as service, gateway_windows
    from hermes_cli.gateway_windows import _build_scheduled_task_xml

    home = tmp_path / "profile"
    home.mkdir()
    script = _installed_vbs(home, str(home))
    name = "Hermes_Gateway_" + service.service_suffix(home)
    account, sid = "DESKTOP-1\\\u65b9\u821f", "S-1-5-21-123"
    # whoami first: it is queried with /FO CSV too.
    out = {"whoami.exe": f'"{account}","{sid}"\r\n', "/XML": _as_schtasks_exports(
        _build_scheduled_task_xml(name, script, account)), "/FO": f'"\\{name}","N/A","\u5c31\u7eea"\r\n'}
    # The console code page this host would report; the bytes below are what such a console writes.
    monkeypatch.setattr(gateway_windows, "_windows_console_encodings", lambda: ["cp936"])

    def run(argv, *_args, encoding=None, **_kwargs):
        # Windows subprocess decodes text in a reader thread: a decode error there leaves stdout None
        # (main then read an empty task list and fell through to an unmanaged spawn), it does not raise.
        data = next(text for key, text in out.items() if key in argv).encode("cp936")
        if encoding:
            try:
                data = data.decode(encoding)
            except UnicodeDecodeError:
                data = None
        return SimpleNamespace(returncode=0, stdout=data)

    monkeypatch.setattr(service, "_run", run)
    found = service.discover_existing_gateway_service(home, deadline=time.monotonic() + 5)
    assert found is not None and found.start_argv == ("schtasks.exe", "/Run", "/TN", name)


@pytest.mark.parametrize("dump,expected", [
    # The user's exact reported case: fish exports MANPAGER set to a shell snippet,
    # start-umbriel re-imports it, ``show-environment`` returns it ANSI-C-quoted.
    # Before the fix this refused the whole environment with service_identity_unverified.
    ("MANPAGER=$'sh -c \\'col -bx | bat -l man -p\\''\nHOME=/home/b3low-z3r0\nPATH=/usr/bin",
     {"MANPAGER": "sh -c 'col -bx | bat -l man -p'",
      "HOME": "/home/b3low-z3r0",
      "PATH": "/usr/bin"}),
    # Simple un-quoted values still work.
    ("HOME=/home/b3low-z3r0\nPATH=/usr/bin",
     {"HOME": "/home/b3low-z3r0", "PATH": "/usr/bin"}),
    ("MANPAGER=bat", {"MANPAGER": "bat"}),
    # A leading ``HOME=/`` is fine even on a single-line input.
    ("HOME=/", {"HOME": "/"}),
    # Empty input yields an empty dict (no lines to parse).
    ("", {}),
    # ``$''`` is a valid ANSI-C empty value.
    ("FOO=$''", {"FOO": ""}),
    # Every C escape systemd's shell_maybe_quote actually emits.
    ("KEY=$'a\\tb'", {"KEY": "a\tb"}),
    ("KEY=$'a\\nb'", {"KEY": "a\nb"}),
    ("KEY=$'a\\rb'", {"KEY": "a\rb"}),
    ("KEY=$'a\\ab'", {"KEY": "a\ab"}),
    ("KEY=$'a\\bb'", {"KEY": "a\bb"}),
    ("KEY=$'a\\fb'", {"KEY": "a\fb"}),
    ("KEY=$'a\\vb'", {"KEY": "a\vb"}),
    # Octal escapes are ``\ooo`` and carry control bytes and DEL.
    ("KEY=$'a\\001b'", {"KEY": "a\x01b"}),
    ("KEY=$'a\\033b'", {"KEY": "a\x1bb"}),
    ("KEY=$'a\\177b'", {"KEY": "a\x7fb"}),
    # ``\\`` and ``\'`` are the only literal escapes, in that precedence order.
    ("KEY=$'bar\\\\baz'", {"KEY": "bar\\baz"}),
    ("KEY=$'it\\'s'", {"KEY": "it's"}),
    # A value that is itself ``$'x'`` round-trips, not re-decoded.
    ("KEY=$'$\\'x\\''", {"KEY": "$'x'"}),
    # Raw UTF-8 stays raw in systemd's output and must survive byte-exact:
    # quoting a value does not re-encode existing multibyte characters.
    ("KEY=café", {"KEY": "café"}),
    ("KEY=🎉", {"KEY": "🎉"}),
    ("KEY=$'café with space'", {"KEY": "café with space"}),
    ("KEY=$'🎉 party'", {"KEY": "🎉 party"}),
    ("PS1=$'/home/José Pérez/.hermes'", {"PS1": "/home/José Pérez/.hermes"}),
    # ``str.splitlines`` also breaks on these, but systemd emits them raw inside
    # a value: splitting on them would cut a KEY=VALUE pair in half.
    ("KEY=a\u0085b", {"KEY": "a\u0085b"}),
    ("KEY=a\u2028b", {"KEY": "a\u2028b"}),
    ("KEY=a\u2029b", {"KEY": "a\u2029b"}),
])
def test_manager_environment_pairs_decodes_show_environment(dump, expected):
    r"""``systemctl show-environment`` output decodes cleanly.

    Regression for the case where a fish-set ``MANPAGER="sh -c 'col -bx | bat -l man -p'"``
    reached the user manager via ``start-umbriel``'s ``import-environment`` and the strict
    ``if "\\" in value: _unverified()`` rejected the entire environment.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    assert manager_environment_pairs(dump) == expected


@pytest.mark.parametrize("dump", [
    # A quoted value means this is the v234+ dialect, so an unquoted backslash
    # elsewhere cannot come from the manager and the dump is refused.
    "OK=$'x y'\nFOO=bar\\baz",
    "OK=$'x y'\nFOO='hello world'",
    # A first line without ``=`` has no value to continue.
    "FOOBAR",
    # ``$'`` opened but never closed is malformed systemd output.
    "FOO=$'unterminated",
    # Bare opener with no body is also malformed.
    "FOO=$'",
    # Empty key (``=val``) is not a name we trust.
    "=val",
    # Escapes outside systemd's grammar are refused rather than guessed at:
    # ``\xHH`` and ``\uHHHH`` are bash forms that shell_maybe_quote never emits.
    "KEY=$'\\x41\\x42'",
    "KEY=$'\\u00e9'",
    # An unknown single-char escape is not a C escape we accept.
    "KEY=$'a\\zb'",
])
def test_manager_environment_pairs_rejects_malformed_output(dump):
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    with pytest.raises(ValueError, match="service_identity_unverified"):
        manager_environment_pairs(dump)


@pytest.mark.parametrize("payload,expected", [
    # The user's exact reported case: the value fish exports and start-umbriel
    # re-imports. The JSON form carries it unescaped, so nothing to decode.
    ('{"MANPAGER": "sh -c \'col -bx | bat -l man -p\'", "HOME": "/home/b3low-z3r0"}',
     {"MANPAGER": "sh -c 'col -bx | bat -l man -p'", "HOME": "/home/b3low-z3r0"}),
    # Raw UTF-8 needs no escaping and survives byte-exact.
    ('{"PS1": "/home/José Pérez/.hermes"}', {"PS1": "/home/José Pérez/.hermes"}),
    ('{"EMOJI": "🎉 party"}', {"EMOJI": "🎉 party"}),
    # U+0085 / U+2028 / U+2029 are line separators to str.splitlines but are
    # ordinary characters inside a JSON string.
    ('{"NEL": "ab"}', {"NEL": "ab"}),
    ('{"LSEP": "a b"}', {"LSEP": "a b"}),
    ('{"PSEP": "a b"}', {"PSEP": "a b"}),
    # A newline inside a value is a plain "\n" in JSON, not a line break.
    ('{"MULTI": "line1\\nline2"}', {"MULTI": "line1\nline2"}),
    # A tab likewise.
    ('{"TAB": "a\\tb"}', {"TAB": "a\tb"}),
    # Control characters are JSON-escaped by the printer and come back as-is.
    ('{"CTRL": "a\\u0001b"}', {"CTRL": "a\x01b"}),
    # DEL is a valid JSON character.
    ('{"DEL": "ab"}', {"DEL": "ab"}),
    # A '=' inside a value needs no escaping: the JSON keys are authoritative.
    ('{"EQ": "a=b=c"}', {"EQ": "a=b=c"}),
    # Backslash and single quote are ordinary JSON characters.
    ('{"BSL": "bar\\\\baz"}', {"BSL": "bar\\baz"}),
    ('{"SQ": "it\'s"}', {"SQ": "it's"}),
    # An empty value is an empty string, distinct from an absent key.
    ('{"EMPTY": ""}', {"EMPTY": ""}),
    # An empty object is an empty environment.
    ("{}", {}),
])
def test_manager_environment_pairs_json_decodes_show_environment(payload, expected):
    """The JSON form of ``show-environment`` needs no shell-quoting grammar at all.

    ``systemctl show-environment --output=json`` prints each value already
    unescaped, so the parser only has to read a JSON object.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs_json
    assert manager_environment_pairs_json(payload) == expected


@pytest.mark.parametrize("payload", [
    # Not JSON at all: the plain text form, which the text reader handles.
    "MANPAGER=$'sh -c \\'col -bx | bat -l man -p\\''",
    # Truncated JSON.
    '{"HOME": "/home/u"',
    # A JSON array is not the environment block shape.
    '["HOME=/home/u"]',
    # A JSON scalar is not either.
    '"HOME=/home/u"',
    # A non-string value cannot be an environment entry.
    '{"HOME": 42}',
    # A non-string key cannot name an environment entry.
    '{"HOME": "/home/u", 42: "x"}',
    # A JSON null is not an environment value.
    '{"HOME": null}',
])
def test_manager_environment_pairs_json_rejects_malformed_output(payload):
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs_json
    with pytest.raises(ValueError, match="service_identity_unverified"):
        manager_environment_pairs_json(payload)


@pytest.mark.parametrize("payload", [
    # systemd validates the environment names before they enter the manager
    # block: alphanumerics and "_", never a leading digit. A JSON key outside
    # that set cannot come from the manager, so it is refused rather than
    # read as a variable.
    '{"A B": "v"}',
    '{"A-B": "v"}',
    '{"A.B": "v"}',
    '{"A$B": "v"}',
    '{"A{B": "v"}',
    '{"A}B": "v"}',
    '{"A"B": "v"}',
    '{"1ABC": "v"}',
    '{"": "v"}',
])
def test_manager_environment_pairs_json_rejects_invalid_names(payload):
    """A JSON object whose keys are not valid environment names is refused.

    Without this, a malformed document read as text would yield a variable
    named ``{"A"`` and the identity check would compare against the wrong
    value instead of failing closed.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs_json
    with pytest.raises(ValueError, match="service_identity_unverified"):
        manager_environment_pairs_json(payload)


@pytest.mark.parametrize("dump", [
    # The same rule applies to the text form: a name systemd would never
    # store is refused instead of being taken for a variable.
    '{"A":"b=c"}',
    '{"A=b":"c"}',
    "A-B=v",
    "A.B=v",
    "1ABC=v",
    "{bad}=v",
])
def test_manager_environment_pairs_rejects_invalid_names(dump):
    """The text reader refuses names systemd cannot store.

    ``{"A":"b=c"}`` is what a malformed JSON document looks like to the text
    reader: a name of ``{"A":"b`` and a value of ``c"}``. Refusing the name
    keeps that from becoming an environment variable.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    with pytest.raises(ValueError, match="service_identity_unverified"):
        manager_environment_pairs(dump)


def test_environment_pairs_keeps_the_space_separated_environment_grammar():
    """The unit's ``Environment=`` is one space-separated line, not one pair per line.

    ``verify_systemd`` reads that property with ``environment_pairs``; keeping the
    two grammars in separate readers means ``HERMES_HOME`` is still found, so a
    unit bound to a named profile verifies against that profile.
    """
    from hermes_cli.gateway_runtime_service_identity import environment_pairs
    pairs = environment_pairs(
        "PATH=/usr/bin:/bin HERMES_HOME=/home/u/.hermes/profiles/work HERMES_SUPERVISED_CHILD=1"
    )
    assert pairs == {
        "PATH": "/usr/bin:/bin",
        "HERMES_HOME": "/home/u/.hermes/profiles/work",
        "HERMES_SUPERVISED_CHILD": "1",
    }


@pytest.mark.platforms("linux")
def test_manager_environment_pairs_end_to_end_against_systemd_quoted_dump():
    """A dump that mixes ANSI-C and plain values decodes cleanly.

    Mirrors the verifier's call site (``inherited = manager_environment_pairs(manager_env)``)
    and asserts nothing in ``MANPAGER``'s actual value trips the unverified branch.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    dump = (
        "HOME=/home/b3low-z3r0\n"
        "USER=b3low-z3r0\n"
        # The exact MANPAGER value fish exports; this round-trip was the original bug.
        "MANPAGER=$'sh -c \\'col -bx | bat -l man -p\\''\n"
        "PATH=/usr/local/bin:/usr/bin:/bin\n"
        # Octal escape via systemd's ANSI-C wrapper is also fine.
        "LANG=$'en\\n'\n"
        # A quoted value carrying raw UTF-8 must not be re-encoded.
        "DOCS=$'/home/José/Documents'\n"
    )
    pairs = manager_environment_pairs(dump)
    assert pairs["MANPAGER"] == "sh -c 'col -bx | bat -l man -p'"
    assert pairs["HOME"] == "/home/b3low-z3r0"
    assert pairs["LANG"] == "en\n"
    assert pairs["DOCS"] == "/home/José/Documents"
    assert pairs["PATH"].startswith("/usr/local/bin")


# Every escape generation ``systemctl show-environment`` has ever printed.
#
# ``shell_maybe_quote()`` changed twice, and both older forms still reach users
# on LTS hosts: Debian 10/11, Ubuntu 18.04-22.04, RHEL 8 and openSUSE 15 all
# predate v250, where the JSON form the JSON reader needs was introduced.
#
#   v233      ``puts()`` of the raw value: no quoting at all.
#   v234-248  ``$'...'`` escaping only ``\\``, ``\'``, ``\n`` and ``\t``; the others
#             control byte is written raw inside the quotes.
#   v249+     ``$'...'`` routing control bytes through ``cescape_char()``, which
#             emits ``\a \b \f \n \r \t \v`` and ``\ooo`` octal for the rest.
#
# The three forms below are the same value in each generation's dialect, so a
# single reader has to land on the same result for all of them.
@pytest.mark.parametrize("generation,escaped", [
    # v234-248: the vertical tab is raw inside the quotes, only \t is escaped.
    ("v234", "$'a\x0bb\\tc'"),
    # v249+: the vertical tab goes through cescape_char as \v.
    ("v249", "$'a\\vb\\tc'"),
    # Octal is how v249+ writes control bytes with no short escape.
    ("v249-octal", "$'a\\013b\\011c'"),
])
def test_manager_environment_pairs_reads_every_escape_generation(generation, escaped):
    """Each historical escape dialect decodes to the same value.

    A reader that only understands the current generation would either raise
    (failing the gateway closed on an LTS host) or, worse, keep the escape
    text as part of the value and compare against the wrong ``HERMES_HOME``.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    assert manager_environment_pairs(f"Z={escaped}")["Z"] == "a\x0bb\tc", generation


def test_manager_environment_pairs_reads_unquoted_values_verbatim():
    """v233 printed values raw; a plain value with no quoting decision round-trips.

    v233's ``show-environment`` wrote the block with ``puts()``, so anything
    that did not need quotes arrived unescaped. Such a value has to be taken
    literally rather than rejected.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    pairs = manager_environment_pairs("HOME=/home/u\nPATH=/usr/bin:/bin\nLANG=café\nEMPTY=\n")
    assert pairs == {"HOME": "/home/u", "PATH": "/usr/bin:/bin", "LANG": "café", "EMPTY": ""}


@pytest.mark.parametrize("dump,expected", [
    # Up to v233 the block was written with puts(), so a backslash and a quote
    # are ordinary characters rather than escapes.
    ("FOO=bar\\baz", {"FOO": "bar\\baz"}),
    ("FOO='hello world'", {"FOO": "'hello world'"}),
    ("MANPAGER=sh -c 'col -bx | bat -l man -p'",
     {"MANPAGER": "sh -c 'col -bx | bat -l man -p'"}),
    # Control bytes are literal too: nothing in that format escapes them.
    ("FOO=a\x01b", {"FOO": "a\x01b"}),
    ("FOO=a\x7fb", {"FOO": "a\x7fb"}),
    # The one thing puts() cannot say outright is a newline inside a value: it
    # was written as a line break. Every real assignment opens with KEY=, so a
    # line without one continues the value above.
    ("FOO=a\nb", {"FOO": "a\nb"}),
    ("A=x\ny z\nB=2", {"A": "x\ny z", "B": "2"}),
])
def test_manager_environment_pairs_reads_the_pre_v234_raw_dialect(dump, expected):
    """The pre-v234 dialect carries no escaping, so its bytes are taken verbatim.

    ``show-environment`` used ``puts()`` until v234, which means a value came
    out exactly as it went in. Refusing a backslash there would be wrong: it is
    a real character, not the start of an escape. The quoted dialect is still
    tried first, and the dump is only re-read raw when it holds no ``$'`` value,
    so a quoting host can never be mistaken for this one.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    assert manager_environment_pairs(dump) == expected


@pytest.mark.parametrize("dump", [
    # A quoting host would never emit an unquoted backslash, but a dump holding
    # $' values is a quoting host, so the raw re-read is off the table.
    "A=$'x y'\nB=raw\\backslash",
    "A=$'x y'\nB=bad'quote",
    "A=$'x y'\nNOEQUALS",
])
def test_manager_environment_pairs_keeps_the_raw_reread_off_a_quoting_dump(dump):
    r"""A dump with any ``$'`` value is a quoting host, so it fails closed.

    Without this the raw dialect's ``\`` acceptance would also swallow a
    malformed quoting dump, where an unquoted backslash means the text was not
    produced by systemd.
    """
    from hermes_cli.gateway_runtime_service_identity import manager_environment_pairs
    with pytest.raises(ValueError, match="service_identity_unverified"):
        manager_environment_pairs(dump)


def test_the_manager_environment_keeps_a_raw_cr(monkeypatch):
    """A value with a raw CR must survive the read whole.

    v234-248 wrote the control bytes raw inside the ``$'...'`` quotes, so a
    value can hold a CR that text mode would turn into a line break and split
    the value in two.
    """
    from types import SimpleNamespace

    from hermes_cli import gateway_runtime_service as service

    def run(argv, *_args, **_kwargs):
        return SimpleNamespace(returncode=0, stdout=b"MANPAGER=$'a\rb'\n", stderr=b"")

    monkeypatch.setattr(service, "_run", run)
    assert service._manager_environment(("systemctl", "--user"), 0) == {"MANPAGER": "a\rb"}


@pytest.mark.platforms("linux")
def test_verify_systemd_does_not_mutate_the_manager_environment(tmp_path):
    """The check reads the manager environment; it must not write to it.

    ``verify_systemd`` gets the caller's mapping and has to leave it as it
    found it: the caller reuses that mapping for the other scope, so a check
    that rewrote it would leak one scope's variables into the other.
    """
    import pwd

    from hermes_cli.gateway_runtime_service_identity import (
        SYSTEMD_IDENTITY_PROPERTIES,
        ForeignRoot,
        verify_systemd,
    )

    props = {name: "" for name in SYSTEMD_IDENTITY_PROPERTIES}
    props.update({
        "DynamicUser": "no",
        "User": pwd.getpwuid(os.getuid()).pw_name,
        "Environment": "HERMES_HOME=/does/not/exist",
        "PassEnvironment": "",
        "UnsetEnvironment": "",
        "ExecStart": "",
    })
    manager_env = {"HOME": "/home/u", "LANG": "C"}
    before = dict(manager_env)
    with pytest.raises(ForeignRoot):
        verify_systemd(props, manager_env, tmp_path, system=False)
    assert manager_env == before, "verify_systemd mutated the caller's manager environment"
