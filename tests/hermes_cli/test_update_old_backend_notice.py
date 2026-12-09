"""After ``hermes update``: a notice when this home still runs an old ``hermes dashboard`` / ``hermes serve``
backend, unless a backend migration retired it.

The notice looks only when the update's own inventory or restart phase saw such a backend, and then reuses
the ``hermes gateway migrate --backends`` report, so a real old backend is started in a temp home and the
notice is read from a child process of that home. It changes nothing, and a failing detection never fails
the update. (An update that saw no such backend: ``test_update_verify_without_old_backend.py``.)
"""
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hermes_cli.update_inventory import RuntimeRecord, UpdatePlan
from tests.gateway.fixtures.local_recovery_probe import child_env

REPO_ROOT = Path(__file__).resolve().parents[2]
PLAN = "gateway migrate --backends --apply --dry-run"  # after the profile-qualified `hermes`
# The child prints the notice for a plan that saw a manual serve. On stderr it lists every process it
# started and every file it opened for writing, renamed, removed or created (audit events).
_NOTICE = """
import json, os, sys
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITES = ("os.rename", "os.replace", "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "sqlite3.connect")
def _hook(event, args):
    if event == "subprocess.Popen":
        print("RUN " + json.dumps([str(a) for a in args[1]]), file=sys.stderr)
    elif event in _WRITES or (event == "open" and isinstance(args[2], int) and args[2] & _WRITE_FLAGS):
        print("WRITE " + json.dumps([event, str(args[0])]), file=sys.stderr)
sys.addaudithook(_hook)
from hermes_cli.update_backend_notice import print_old_backend_notice
from hermes_cli.update_inventory import RuntimeRecord, UpdatePlan
print_old_backend_notice(UpdatePlan(runtimes=[RuntimeRecord("serve", "default", int(sys.argv[1]),
                                                             "manual-serve")]), None)
"""
# The only systemctl verbs the report may use: it asks systemd, never tells it anything.
_SYSTEMCTL_READS = {"show", "show-environment", "list-unit-files"}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _home(tmp_path):
    home, user = tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()
    config = {"model": {"provider": "custom", "default": "no-inference", "base_url": "http://127.0.0.1:1/v1"}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(REPO_ROOT),
               PYTHONUNBUFFERED="1", HERMES_DISABLE_LAZY_INSTALLS="1",
               PYTHONDONTWRITEBYTECODE="1")  # the write audit below must see only what Hermes writes
    return home, env


def _notice(env, pid=0) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _NOTICE, str(pid)], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120, check=False)


def _audit(result, kind: str) -> list[list[str]]:
    return [json.loads(line.split(" ", 1)[1]) for line in result.stderr.splitlines() if line.startswith(kind + " ")]


@pytest.mark.platforms("linux")
def test_an_old_backend_of_this_home_gets_one_paragraph_with_the_plan_command_and_nothing_changes(tmp_path):
    home, env = _home(tmp_path)
    port = _free_port()
    backend = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", "serve", "--port", str(port)],
                               cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ready = threading.Event()

    def pump():
        for line in backend.stdout:
            if "HERMES_BACKEND_READY" in line:
                ready.set()

    threading.Thread(target=pump, daemon=True).start()
    try:
        assert ready.wait(120)
        config_before = (home / "config.yaml").read_bytes()
        result = _notice(env, backend.pid)
        assert backend.poll() is None  # nothing was stopped or restarted
        assert (home / "config.yaml").read_bytes() == config_before
    finally:
        backend.terminate()
        try:
            backend.wait(timeout=30)
        except subprocess.TimeoutExpired:
            backend.kill()
            backend.wait(timeout=5)
    out = result.stdout
    assert result.returncode == 0, out + result.stderr
    assert out.startswith("\nFound an old Hermes backend for this profile: `hermes serve` ("), out
    assert f"PID {backend.pid}" in out and f"port {port}" in out
    assert "already run in the gateway: this old backend only passes them through" in out  # the relay default
    # HERMES_HOME is a root of its own (not HOME's default), so the command pins it.
    assert out.endswith(f"would do (this changes nothing): HERMES_HOME={shlex.quote(str(home))} hermes -p default "
                        f"{PLAN}\n"), out
    assert len([line for line in out.splitlines() if line.strip()]) == 1  # one paragraph
    assert _audit(result, "WRITE") == []  # no file written, moved, removed or created
    started = _audit(result, "RUN")
    assert started  # the report ran
    for argv in started:
        name = os.path.basename(argv[0])
        assert name == "ps" or (name == "systemctl" and set(argv) & _SYSTEMCTL_READS), argv


@pytest.mark.platforms("linux")
def test_a_plan_that_saw_a_backend_of_another_home_prints_nothing(tmp_path):
    _, env = _home(tmp_path)
    result = _notice(env)
    assert (result.returncode, result.stdout) == (0, ""), result.stderr


@pytest.mark.parametrize("plan,restarted,saw", [
    (UpdatePlan(runtimes=[RuntimeRecord("dashboard", "default", 7, "systemd")]), [], True),
    (UpdatePlan(runtimes=[RuntimeRecord("serve", "work", 7, "manual-serve")]), [], True),
    (UpdatePlan(runtimes=[RuntimeRecord("serve", "default", 7, "desktop")]), [], False),
    (UpdatePlan(runtimes=[RuntimeRecord("serve", "default", 7, "desktop-ssh")]), [], False),
    (UpdatePlan(runtimes=[RuntimeRecord("gateway", "default", 7, "systemd")]), ["hermes-gateway"], False),
    (None, ["hermes-dashboard.service"], True),
    (None, ["user/hermes-serve-work"], True),  # no inventory: "work" is not known to be another profile
    (None, [], False),
    # This home is the default profile; "work" is a sibling the inventory knows.
    (UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord("serve", "work", 7, "manual-serve")]), [], False),
    (UpdatePlan(profiles=["default", "work"]), ["user/hermes-dashboard-work"], False),
    (UpdatePlan(profiles=["default", "work"]), ["hermes-dashboard"], True),
    (UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord("serve", "work", 7, "manual-serve"),
                                                        RuntimeRecord("dashboard", "default", 8, "systemd")]), [], True),
])
def test_only_an_update_that_met_a_backend_no_desktop_owns_looks_for_one(plan, restarted, saw):
    from hermes_cli.profiles import get_active_profile_name
    from hermes_cli.update_backend_notice import update_saw_old_backend
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    assert get_active_profile_name() == "default"  # the test home is the default profile
    restart = _GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[], restarted_services=restarted,
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set())
    assert update_saw_old_backend(plan, restart) is saw


def test_a_failing_detection_prints_nothing_and_never_raises(monkeypatch, capsys):
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.update_backend_notice import print_old_backend_notice

    def broken():
        raise OSError("scan failed")

    monkeypatch.setattr(backends, "collect_backends", broken)
    print_old_backend_notice(UpdatePlan(runtimes=[RuntimeRecord("serve", "default", 7, "manual-serve")]), None)
    assert capsys.readouterr().out == ""


def _notice_for(home, monkeypatch) -> str:
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(backends, "collect_backends", lambda: [
        BackendItem("manual", True, pid=7, argv=["hermes", "serve", "--port", "9119"], this_home=True)])
    notice = old_backend_notice(home)
    assert notice.count(PLAN) == 1 and notice.endswith(PLAN)
    return notice.split("would do (this changes nothing): ", 1)[1]


def _standard_root(tmp_path, monkeypatch):
    """Point HOME (and LOCALAPPDATA) at *tmp_path* and HERMES_HOME at its platform default root."""
    from hermes_constants import _get_platform_default_hermes_home
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path))
    root = _get_platform_default_hermes_home()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


@pytest.mark.parametrize("profile,command", [("default", "hermes -p default"), ("work", "hermes -p work")])
def test_the_plan_command_names_the_profile_the_way_the_migration_prints_its_steps(
        profile, command, tmp_path, monkeypatch):
    """A bare `hermes` would follow a sticky `hermes profile use` choice, not the profile that was updated."""
    root = _standard_root(tmp_path, monkeypatch)
    home = root if profile == "default" else root / "profiles" / profile
    assert _notice_for(home, monkeypatch) == f"{command} {PLAN}"


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("profile", ["default", "work"])
def test_a_root_other_than_the_default_is_pinned_and_the_printed_line_runs_as_one_command(
        profile, tmp_path, monkeypatch):
    """`hermes -p NAME` resolves against the shell's own HERMES_HOME (the platform default when unset): a home
    under another root (HERMES_HOME=/srv/team-hermes) is named with that root, quoted for the shell."""
    _standard_root(tmp_path / "account", monkeypatch)
    root = tmp_path / "srv" / "team hermes's root"
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").parent.mkdir(parents=True)
    (root / "config.yaml").write_text("{}", encoding="utf-8")
    line = _notice_for(root if profile == "default" else root / "profiles" / profile, monkeypatch)
    assert line.startswith("HERMES_HOME=") and line.endswith(f" hermes -p {profile} {PLAN}"), line
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "hermes"  # records what the shell hands `hermes`
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$HERMES_HOME" "$@"\n', encoding="utf-8")
    fake.chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}  # the shell that types it has no HERMES_HOME of its own
    ran = subprocess.run(["/bin/sh", "-c", line], env=env, capture_output=True, text=True, timeout=30, check=True)
    assert ran.stdout.splitlines() == [str(root), "-p", profile, *PLAN.split()]


@pytest.mark.platforms("windows")
def test_a_root_other_than_the_default_is_pinned_for_powershell(tmp_path, monkeypatch):
    _standard_root(tmp_path / "account", monkeypatch)
    root = tmp_path / "team hermes's root"
    monkeypatch.setenv("HERMES_HOME", str(root))
    root.mkdir()
    (root / "config.yaml").write_text("{}", encoding="utf-8")
    line = _notice_for(root, monkeypatch)
    assert line.startswith("$env:HERMES_HOME='") and line.endswith(f"'; hermes -p default {PLAN}"), line
    script = "function hermes { [Console]::Out.WriteLine($env:HERMES_HOME); $args | ForEach-Object { " \
             "[Console]::Out.WriteLine($_) } }; " + line
    ran = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                         capture_output=True, text=True, timeout=60, check=True)
    assert ran.stdout.splitlines() == [str(root), "-p", "default", *PLAN.split()]


@pytest.mark.parametrize("state,stopped_unit_named", [
    (None, True), ("running", False), ("done", False), ("failed", False), ("rolled_back", True), ("restored", True),
    ("unreadable", False),
])
def test_a_stopped_unit_a_migration_retired_is_not_named_but_a_running_backend_always_is(
        state, stopped_unit_named, tmp_path, monkeypatch):
    """The manifest is the one the migration writes: while it says the old backend stays down (or cannot be
    read), a stopped unit it left `static` is not a leftover; a running backend is named in every state."""
    import hermes_cli.gateway_migrate_backends as backends
    import hermes_cli.gateway_migrate_backends_host as backends_host
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.gateway_migrate_backends_apply import MANIFEST_NAME, write_manifest
    from hermes_cli.update_backend_notice import old_backend_notice
    if state == "unreadable":
        (tmp_path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    elif state is not None:
        write_manifest(tmp_path, {"state": state})
    stopped = BackendItem("systemd", False, unit="hermes-dashboard.service", scope="user", state="static",
                          argv=["hermes", "dashboard"], this_home=True)
    running = BackendItem("manual", True, pid=7, argv=["hermes", "serve", "--port", "9119"], this_home=True)
    monkeypatch.setattr(backends_host.SystemHost, "unit_environment",
                        lambda self, unit, scope: ({"HERMES_HOME": str(tmp_path)}, None))
    monkeypatch.setattr(backends_host.SystemHost, "unit_props", lambda self, unit, scope: {})  # its ExecStart
    monkeypatch.setattr(backends, "collect_backends", lambda: [stopped])
    assert (old_backend_notice(tmp_path) is not None) is stopped_unit_named
    monkeypatch.setattr(backends, "collect_backends", lambda: [stopped, running])
    assert "PID 7" in old_backend_notice(tmp_path)


@pytest.mark.parametrize("marked", [False, True])
def test_a_profile_a_plugin_runs_elsewhere_gets_no_notice_about_a_backend_of_its_home(tmp_path, monkeypatch,
                                                                                      marked):
    """The backend a plugin runs for a profile can be a ``serve`` process of this machine. The update that
    saw it offers no move for it: that move is blocked for the profile, and the backend is not an old one."""
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli import profiles_run_elsewhere as pre
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    if marked:
        pre.mark_profile_run_elsewhere("default", "sandbox-plugin", root=home)
    monkeypatch.setattr(backends, "collect_backends", lambda: [
        BackendItem("manual", True, pid=7, argv=["hermes", "serve", "--isolated", "--port", "47999"], this_home=True)])

    notice = old_backend_notice(home)

    assert notice is None if marked else ("PID 7" in notice and notice.endswith(PLAN)), notice


def test_an_update_with_no_serve_or_dashboard_candidate_resolves_nothing_else(monkeypatch):
    """The gate answers from the update's own lists first: with no candidate it never asks which profile
    is active (nor anything else)."""
    from hermes_cli import profiles
    from hermes_cli.update_backend_notice import update_saw_old_backend

    def unexpected():
        raise AssertionError("resolved the active profile without a candidate")

    monkeypatch.setattr(profiles, "get_active_profile_name", unexpected)
    plan = UpdatePlan(profiles=["default", "work"], runtimes=[RuntimeRecord("gateway", "default", 7, "systemd"),
                                                             RuntimeRecord("serve", "default", 8, "desktop")])
    assert update_saw_old_backend(plan, _restart(["hermes-gateway", "user/hermes-gateway-work"])) is False


def _restart(units):
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    return _GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[1234], restarted_services=units,
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set())


@pytest.mark.parametrize("broken", ["gate", "report"])
def test_a_notice_that_raises_never_fails_the_update(broken, monkeypatch, capsys):
    """The whole notice (the gate and the report) is optional: the post-update check still finishes,
    prints its fleet lines and clears the restart marker."""
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli import profiles
    from hermes_cli import update_cmd, update_cmd_fleet, update_cmd_maint, update_receipt
    from hermes_cli import update_cmd_fleet_verify as fleet_verify

    def boom(*args, **kwargs):
        raise RuntimeError(f"{broken} failed")

    monkeypatch.setattr(*((profiles, "get_active_profile_name", boom) if broken == "gate"
                          else (backends, "collect_backends", boom)))
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(update_cmd_maint, "_refresh_dashboard_after_update", lambda **kwargs: set())
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kwargs: {})
    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda: None)
    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", lambda outcome, rows_expected: [
        {"profile": "default", "pid": 1234, "state": "current"}])
    cleared = []
    monkeypatch.setattr(update_cmd_fleet, "_clear_fleet_restart_pending_marker", lambda: cleared.append(True))
    plan = UpdatePlan(profiles=["default"], runtimes=[RuntimeRecord("gateway", "default", 1234, "systemd"),
                                                      RuntimeRecord("serve", "default", 4321, "manual-serve")])
    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        fleet_verify._verify_fleet_after_update(
            _restart(["hermes-gateway"]), _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=True)
    out = capsys.readouterr().out
    assert "default (pid 1234)" in out and "old Hermes backend" not in out
    assert cleared == [True]


@pytest.mark.platforms("posix")  # the fake systemd reads POSIX unit paths
def test_stopped_sibling_user_unit_is_not_named_while_this_homes_unit_is(tmp_path, monkeypatch):
    """Stopped user units use the planner's ownership check: `-p/--profile` in ExecStart and a later
    `EnvironmentFile=` overriding `HERMES_HOME` exclude sibling units just as the dry run does."""
    import hermes_cli.gateway_migrate_backends as backends
    import hermes_cli.gateway_migrate_backends_host as backends_host
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice

    root = _standard_root(tmp_path, monkeypatch)
    work_home = root / "profiles" / "work"
    sibling_env = tmp_path / "work.env"
    sibling_env.write_text(f"HERMES_HOME={work_home}\n", encoding="utf-8")

    units = {
        "hermes-dashboard-work.service": (
            "Environment=\n"
            "EnvironmentFiles=\n"
            "ExecStart={ path=/usr/bin/hermes ; argv[]=hermes -p work dashboard --port 9119 ; }\n"
        ),
        "hermes-dashboard-envfile.service": (
            f"Environment=HERMES_HOME={root}\n"
            f"EnvironmentFiles={sibling_env} (ignore_errors=no)\n"
            "ExecStart={ path=/usr/bin/hermes ; argv[]=hermes dashboard --port 9120 ; }\n"
        ),
        "hermes-dashboard.service": (
            f"Environment=HERMES_HOME={root}\n"
            "EnvironmentFiles=\n"
            "ExecStart={ path=/usr/bin/hermes ; argv[]=hermes dashboard --port 9119 ; }\n"
        ),
    }

    def fake_systemctl(scope, args, **kwargs):
        if args[:1] == ["show-environment"]:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[:1] == ["show"] and len(args) >= 2 and args[1] in units:
            return subprocess.CompletedProcess(args, 0, stdout=units[args[1]], stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="not found")

    monkeypatch.setattr(backends_host, "_systemctl", fake_systemctl)

    sibling_profile = BackendItem("systemd", False, unit="hermes-dashboard-work.service", scope="user",
                                  state="enabled", hermes_home=None, this_home=None)
    sibling_envfile = BackendItem("systemd", False, unit="hermes-dashboard-envfile.service", scope="user",
                                  state="enabled", hermes_home=str(root), this_home=True)
    own_unit = BackendItem("systemd", False, unit="hermes-dashboard.service", scope="user",
                           state="enabled", hermes_home=str(root), this_home=True)

    monkeypatch.setattr(backends, "collect_backends", lambda: [sibling_profile])
    assert old_backend_notice(root) is None

    monkeypatch.setattr(backends, "collect_backends", lambda: [sibling_envfile])
    assert old_backend_notice(root) is None

    monkeypatch.setattr(backends, "collect_backends", lambda: [sibling_profile, sibling_envfile, own_unit])
    notice = old_backend_notice(root)
    assert notice is not None
    assert "hermes-dashboard.service" in notice
    assert "hermes-dashboard-work.service" not in notice
    assert "hermes-dashboard-envfile.service" not in notice


@pytest.mark.platforms("posix")  # the fake systemd reads POSIX unit paths
def test_a_stopped_system_unit_is_judged_by_the_planner_too(tmp_path, monkeypatch):
    """A stopped systemd system unit is named exactly when the dry run would move it: by its User= and the
    environment systemd gives it, so a later `EnvironmentFile=` that picks a sibling home excludes it."""
    import getpass
    import hermes_cli.gateway_migrate_backends as backends
    import hermes_cli.gateway_migrate_backends_host as backends_host
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice

    root = _standard_root(tmp_path, monkeypatch)
    sibling_env = tmp_path / "work.env"
    sibling_env.write_text(f"HERMES_HOME={root / 'profiles' / 'work'}\n", encoding="utf-8")
    unit = BackendItem("systemd", False, unit="hermes-dashboard.service", scope="system", state="enabled",
                       hermes_home=str(root), this_home=True)
    monkeypatch.setattr(backends, "collect_backends", lambda: [unit])
    for env_files, named in (("", True), (f"{sibling_env} (ignore_errors=no)", False)):
        show = (f"User={getpass.getuser()}\nEnvironment=HERMES_HOME={root}\nEnvironmentFiles={env_files}\n"
                "ExecStart={ path=/usr/bin/hermes ; argv[]=hermes dashboard --port 9119 ; }\n")
        monkeypatch.setattr(backends_host, "_systemctl", lambda scope, args, show=show, **kwargs: (
            subprocess.CompletedProcess(args, 0, stdout="" if args[:1] == ["show-environment"] else show, stderr="")))
        assert (old_backend_notice(root) is not None) is named


# A read-only `systemctl` for the system manager: it lists the `.service` files in $FAKE_SYSTEM_UNITS and
# answers `show` from them the way systemd prints them; the user manager has no units.
_FAKE_SYSTEMCTL = r'''
import os, shlex, sys
args = sys.argv[1:]
units = os.environ["FAKE_SYSTEM_UNITS"]
if "--user" in args:
    sys.exit(0 if args[-1:] == ["show-environment"] or "list-unit-files" in args else 1)
if args[:1] == ["list-unit-files"]:
    for name in sorted(os.listdir(units)):
        print(f"{name} enabled enabled")
    sys.exit(0)
if args[:1] == ["show-environment"]:
    sys.exit(0)
if args[:1] != ["show"] or not os.path.isfile(os.path.join(units, args[1])):
    sys.exit(1)
path = os.path.join(units, args[1])
props = {"FragmentPath": path, "UnitFileState": "enabled", "ActiveState": "inactive", "User": "",
         "Environment": [], "EnvironmentFiles": [], "ExecStart": ""}
for line in open(path, encoding="utf-8").read().splitlines():
    key, _, value = line.partition("=")
    if key == "Environment":
        props["Environment"].append(value)
    elif key == "EnvironmentFile":
        props["EnvironmentFiles"].append(f"{value} (ignore_errors=no)")
    elif key == "ExecStart":
        argv = shlex.split(value)
        props["ExecStart"] = f"{{ path={argv[0]} ; argv[]={value} ; }}"
    elif key == "User":
        props["User"] = value
for key in [a.split("=", 1)[1] for a in args if a.startswith("--property=")]:
    value = props.get(key, "")
    for one in (value or [""]) if key == "EnvironmentFiles" else [" ".join(value) if isinstance(value, list) else value]:
        print(f"{key}={one}")
'''


def _system_units_notice(tmp_path, monkeypatch, unit_body: str):
    """The notice for one stopped system unit, found by the real discovery from a real unit file."""
    import types
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.update_backend_notice import old_backend_notice

    root = _standard_root(tmp_path, monkeypatch)
    units, bin_dir = tmp_path / "system-units", tmp_path / "bin"
    units.mkdir()
    bin_dir.mkdir()
    (units / "hermes-dashboard.service").write_text(f"[Service]\n{unit_body}", encoding="utf-8")
    fake = bin_dir / "systemctl"
    fake.write_text(f"#!{sys.executable}\n{_FAKE_SYSTEMCTL}", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_SYSTEM_UNITS", str(units))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(backends, "_running_backends", list)  # this host's own processes stay out
    import pwd
    monkeypatch.setattr(pwd, "getpwnam", lambda _name: types.SimpleNamespace(pw_dir=str(tmp_path)))
    return root, old_backend_notice(root)


@pytest.mark.platforms("linux")
def test_a_stopped_system_unit_whose_env_launcher_picks_another_home_is_not_named(tmp_path, monkeypatch):
    """A stopped system unit that runs as this account but starts `env HERMES_HOME=<another home> hermes`
    serves that home: it sets no `Environment=HERMES_HOME`, so it is not named for this one."""
    import getpass
    _, notice = _system_units_notice(tmp_path, monkeypatch, (
        f"User={getpass.getuser()}\n"
        "ExecStart=/usr/bin/env HERMES_HOME=/srv/other /opt/hermes/bin/hermes dashboard\n"))
    assert notice is None


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("sibling_file,named", [(False, True), (True, False)])
def test_a_stopped_system_unit_is_named_only_for_its_own_inline_home_that_no_file_overrides(
        sibling_file, named, tmp_path, monkeypatch):
    """A stopped system unit running as this account with `Environment=HERMES_HOME=<this home>` is named;
    the same unit with a later `EnvironmentFile=` that picks a sibling profile's home is not."""
    import getpass
    root = _standard_root(tmp_path, monkeypatch)
    sibling_env = tmp_path / "work.env"
    sibling_env.write_text(f"HERMES_HOME={root / 'profiles' / 'work'}\n", encoding="utf-8")
    _, notice = _system_units_notice(tmp_path, monkeypatch, (
        f"User={getpass.getuser()}\nEnvironment=HERMES_HOME={root}\n"
        "ExecStart=/opt/hermes/bin/hermes dashboard --port 9119\n"
        + (f"EnvironmentFile={sibling_env}\n" if sibling_file else "")))
    if named:
        assert notice is not None and "systemd system unit hermes-dashboard.service" in notice
    else:
        assert notice is None


def _stopped_unit_and_running_backend(tmp_path, monkeypatch, probes):
    """A stopped user unit of this home whose ownership probe raises, beside a running hand-started backend."""
    import hermes_cli.gateway_migrate_backends as backends
    import hermes_cli.gateway_migrate_backends_host as backends_host
    from hermes_cli.gateway_migrate_backends import BackendItem

    root = _standard_root(tmp_path, monkeypatch)
    unit = BackendItem("systemd", False, unit="hermes-dashboard.service", scope="user", state="enabled",
                       hermes_home=str(root), this_home=True)
    manual = BackendItem("manual", True, pid=434, argv=["hermes", "serve", "--port", "9119"],
                         hermes_home=str(root), this_home=True)
    monkeypatch.setattr(backends, "collect_backends", lambda: [unit, manual])

    def unit_environment(self, unit, scope):
        probes.append(unit)
        raise OSError("systemctl show failed")

    monkeypatch.setattr(backends_host.SystemHost, "unit_environment", unit_environment)
    return root


def test_a_stopped_unit_the_migration_retired_is_not_probed_and_a_running_backend_is_still_named(
        tmp_path, monkeypatch):
    """Retirement is checked before ownership: a stopped unit a migration retired is not asked about, so a
    failing `systemctl show` for it cannot hide the running backend the notice must name."""
    from hermes_cli.backend_migration_marker import MANIFEST_NAME
    from hermes_cli.update_backend_notice import old_backend_notice

    probes: list[str] = []
    root = _stopped_unit_and_running_backend(tmp_path, monkeypatch, probes)
    root.mkdir(parents=True)
    (root / MANIFEST_NAME).write_text(json.dumps({"state": "done"}), encoding="utf-8")
    notice = old_backend_notice(root)
    assert notice is not None and "PID 434" in notice and "hermes-dashboard.service" not in notice
    assert probes == []


def test_a_unit_whose_ownership_probe_fails_does_not_hide_a_running_backend(tmp_path, monkeypatch):
    """Each backend's ownership is read on its own: a stopped unit whose probe raises is left out (the dry
    run reports it), and the running backend is still named."""
    from hermes_cli.update_backend_notice import old_backend_notice

    probes: list[str] = []
    root = _stopped_unit_and_running_backend(tmp_path, monkeypatch, probes)
    notice = old_backend_notice(root)
    assert probes == ["hermes-dashboard.service"]
    assert notice is not None and "PID 434" in notice and "hermes-dashboard.service" not in notice


def test_stopped_system_launchd_daemon_without_hermes_home_is_not_named(tmp_path, monkeypatch):
    """Only stopped systemd units use the planner's `_for_this_home`; a stopped system-scope
    launchd daemon with no HERMES_HOME must not be attributed to this user's default home."""
    import types
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice

    root = _standard_root(tmp_path, monkeypatch)
    try:
        import pwd
        monkeypatch.setattr(pwd, "getpwnam", lambda _user: types.SimpleNamespace(pw_dir=str(tmp_path)))
    except ImportError:
        pass
    daemon = BackendItem("launchd", False, unit="com.example.hermes-dashboard", scope="system",
                         hermes_home=None, this_home=None)
    monkeypatch.setattr(backends, "collect_backends", lambda: [daemon])
    assert old_backend_notice(root) is None


def test_notice_runs_after_clearing_restart_marker_and_still_prints_when_restart_incomplete(monkeypatch, capsys):
    """On a complete restart the notice runs only after `_clear_fleet_restart_pending_marker()`; on an
    incomplete restart the marker stays armed and the notice still prints before returning."""
    from hermes_cli import (
        update_backend_notice,
        update_cmd,
        update_cmd_fleet,
        update_cmd_fleet_verify as fleet_verify,
        update_cmd_maint,
        update_receipt,
    )
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome

    order: list[str] = []
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(update_cmd_maint, "_refresh_dashboard_after_update", lambda **kwargs: set())
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kwargs: {})
    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda: order.append("migrate"))
    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", lambda outcome, rows_expected: [
        {"profile": "default", "pid": 1234, "state": "current"}])
    monkeypatch.setattr(update_cmd_fleet, "_clear_fleet_restart_pending_marker", lambda: order.append("clear"))

    def fake_notice():
        order.append("notice")
        return "Found an old Hermes backend for this profile: stub."

    monkeypatch.setattr(update_backend_notice, "old_backend_notice", fake_notice)
    plan = UpdatePlan(profiles=["default"], runtimes=[RuntimeRecord("gateway", "default", 1234, "systemd"),
                                                      RuntimeRecord("serve", "default", 4321, "manual-serve")])

    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        fleet_verify._verify_fleet_after_update(
            _restart(["hermes-gateway"]), _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=True)
    out = capsys.readouterr().out
    assert order == ["clear", "migrate", "notice"]
    assert "Found an old Hermes backend for this profile: stub." in out

    order.clear()
    incomplete = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[1234], restarted_services=["hermes-gateway"],
        failed_or_stale_units=["hermes-dashboard"], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids=set())
    monkeypatch.setattr(fleet_verify, "_record_owed_gateway_inventory", lambda *args, **kwargs: None)
    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        fleet_verify._verify_fleet_after_update(
            incomplete, _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=True)
    out = capsys.readouterr().out
    assert order == ["notice"]
    assert "Found an old Hermes backend for this profile: stub." in out


def test_keyboard_interrupt_in_notice_leaves_every_required_step_done(monkeypatch):
    """Ctrl-C during the notice wait cannot skip any required post-update step on either path."""
    from hermes_cli import (
        update_backend_notice,
        update_cmd,
        update_cmd_fleet,
        update_cmd_fleet_verify as fleet_verify,
        update_cmd_maint,
        update_receipt,
    )
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome

    steps: list[str] = []
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(update_cmd_maint, "_refresh_dashboard_after_update", lambda **kwargs: set())
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kwargs: {})
    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", lambda outcome, rows_expected: [
        {"profile": "default", "pid": 1234, "state": "current"}])
    monkeypatch.setattr(update_receipt, "finalize_update_receipt", lambda *args, **kwargs: steps.append("receipt"))
    monkeypatch.setattr(update_cmd_fleet, "_clear_fleet_restart_pending_marker", lambda: steps.append("clear"))
    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda: steps.append("migrate"))

    def interrupt_notice(*args, **kwargs):
        steps.append("notice")
        raise KeyboardInterrupt

    monkeypatch.setattr(update_backend_notice, "print_old_backend_notice", interrupt_notice)
    plan = UpdatePlan(profiles=["default"], runtimes=[RuntimeRecord("gateway", "default", 1234, "systemd"),
                                                      RuntimeRecord("serve", "default", 4321, "manual-serve")])

    with pytest.raises(KeyboardInterrupt):
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            fleet_verify._verify_fleet_after_update(
                _restart(["hermes-gateway"]), _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=True)
    assert steps == ["receipt", "clear", "migrate", "notice"]

    steps.clear()
    incomplete = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[1234], restarted_services=["hermes-gateway"],
        failed_or_stale_units=["hermes-dashboard"], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids=set())
    monkeypatch.setattr(fleet_verify, "_record_owed_gateway_inventory", lambda *args, **kwargs: steps.append("owed"))
    with pytest.raises(KeyboardInterrupt):
        with update_receipt.update_receipt_scope():
            update_receipt.begin_update_receipt()
            fleet_verify._verify_fleet_after_update(
                incomplete, _pre_update_plan=plan, _windows_gateway_resume=None, update_complete=True)
    assert steps == ["owed", "receipt", "notice"]


def test_a_hanging_scan_times_out_at_the_deadline_and_prints_nothing(monkeypatch, capsys):
    """The caller waits at most the deadline for a hanging backend scan and prints nothing on timeout."""
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.update_backend_notice import print_old_backend_notice

    started = threading.Event()
    release = threading.Event()

    def hanging_scan():
        started.set()
        release.wait(30)
        return []

    monkeypatch.setattr(backends, "collect_backends", hanging_scan)
    plan = UpdatePlan(runtimes=[RuntimeRecord("serve", "default", 7, "manual-serve")])
    deadline = 0.2
    t0 = time.monotonic()
    try:
        print_old_backend_notice(plan, None, timeout=deadline)
        elapsed = time.monotonic() - t0
        assert started.is_set()
        assert not release.is_set()
        assert deadline * 0.8 <= elapsed < 2.0
        assert capsys.readouterr().out == ""
    finally:
        release.set()


def test_the_notice_says_the_moved_address_serves_the_webapp_and_points_at_the_dry_run(tmp_path, monkeypatch):
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice
    running = BackendItem("manual", True, pid=7, argv=["hermes", "dashboard", "--port", "9119"], this_home=True)
    monkeypatch.setattr(backends, "collect_backends", lambda: [running])
    notice = old_backend_notice(tmp_path)
    assert ("Moving it to the gateway makes its address serve the Webapp (the browser version of Hermes Desktop); "
            "the Web Dashboard's pages are not served at that address. The dry run lists what changes. "
            "To see what moving it") in notice
    assert "no longer" not in notice and "put it back" not in notice


_OWN_CHATS = ("Phones and browsers connected to it use a second copy of Hermes that runs its own chats, apart "
              "from the gateway. Moving it to the gateway makes its address serve the Webapp")
_RELAYED_CHATS = ("Chats from phones and browsers connected to it already run in the gateway: this old backend "
                  "only passes them through, so moving it mainly changes which address serves what. Moving it to "
                  "the gateway makes its address serve the Webapp")


def _notice_of_home_with_config(tmp_path, monkeypatch, config_text) -> str:
    """The notice for a backend home other than the active one, whose own config.yaml is *config_text*
    (None: no file). The active home says the opposite, so only the backend home's value can answer."""
    import hermes_cli.gateway_migrate_backends as backends
    from hermes_cli.gateway_migrate_backends import BackendItem
    from hermes_cli.update_backend_notice import old_backend_notice
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    active, home = tmp_path / "active", tmp_path / "backend-home"
    active.mkdir()
    home.mkdir()
    opposite = "gateway" if config_text and "legacy" in config_text else "legacy"
    (active / "config.yaml").write_text(f"dashboard:\n  sessions: {opposite}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(active))
    if config_text is not None:
        (home / "config.yaml").write_text(config_text, encoding="utf-8")
    monkeypatch.setattr(backends, "collect_backends", lambda: [
        BackendItem("manual", True, pid=7, argv=["hermes", "dashboard", "--port", "9119"], this_home=True)])
    notice = old_backend_notice(home)
    assert notice.startswith("Found an old Hermes backend for this profile: `hermes dashboard` (") and PLAN in notice
    return notice


@pytest.mark.real_sessions_mode  # the suite's stub answers legacy for every home
@pytest.mark.parametrize("config_text", [
    "dashboard:\n  sessions: legacy\n",
    "dashboard:\n  sessions: off\n",  # YAML false: the way a person turns the relay off
    "dashboard:\n  sessions: something-else\n",  # the relay treats an unknown value as legacy
    "dashboard: [unclosed\n",  # a file that does not parse: the mode is not known, today's wording stays
    "- a\n- b\n",  # a YAML root that is not a mapping: not a config the relay could read either
])
def test_a_backend_whose_home_keeps_chats_in_the_dashboard_is_called_a_second_copy(
        config_text, tmp_path, monkeypatch):
    """`dashboard.sessions: legacy` (or a value the relay reads as legacy): the backend runs its own chats."""
    notice = _notice_of_home_with_config(tmp_path, monkeypatch, config_text)
    assert sorted(path.name for path in (tmp_path / "backend-home").iterdir()) == ["config.yaml"]  # only read
    assert _OWN_CHATS in notice and "already run in the gateway" not in notice, notice


@pytest.mark.real_sessions_mode  # the suite's stub answers legacy for every home
@pytest.mark.parametrize("config_text", [
    "dashboard:\n  sessions: gateway\n",
    "model:\n  default: no-inference\n",  # unset: the relay's default
    None,  # no config.yaml: the relay's default
])
def test_a_backend_whose_home_relays_chats_to_the_gateway_is_not_called_a_second_copy(
        config_text, tmp_path, monkeypatch):
    """`dashboard.sessions: gateway` (the default): the backend's chats already run in the gateway, so the
    notice does not say it runs its own."""
    notice = _notice_of_home_with_config(tmp_path, monkeypatch, config_text)
    assert _RELAYED_CHATS in notice, notice
    assert "second copy" not in notice and "runs its own chats" not in notice, notice


@pytest.mark.real_sessions_mode
def test_a_config_backend_that_is_unavailable_keeps_the_second_copy_wording_and_raises_nothing(
        tmp_path, monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: it must not escape the notice (and end the update's
    report with a traceback). The mode is not known, so today's wording stays."""
    from hermes_cli.config_backend import BACKEND_ENV, ConfigBackendUnavailable, get_config_backend
    monkeypatch.setenv(BACKEND_ENV, "a-backend-this-build-does-not-provide")
    with pytest.raises(ConfigBackendUnavailable):  # the precondition: a config read raises it
        get_config_backend()
    notice = _notice_of_home_with_config(tmp_path, monkeypatch, "dashboard:\n  sessions: gateway\n")
    assert _OWN_CHATS in notice and "already run in the gateway" not in notice, notice


_ACTIVE_HOME_NOTICE = """
import json, os, sys
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITES = ("os.rename", "os.replace", "os.remove", "os.rmdir", "os.mkdir", "os.truncate", "sqlite3.connect")
watching = []
def _hook(event, args):
    if watching and (event in _WRITES
                     or (event == "open" and isinstance(args[2], int) and args[2] & _WRITE_FLAGS)):
        print("WRITE " + json.dumps([event, str(args[0])]), file=sys.stderr)
sys.addaudithook(_hook)
import hermes_cli.gateway_migrate_backends as backends
from hermes_cli.gateway_migrate_backends import BackendItem
from hermes_cli.update_backend_notice import old_backend_notice
backends.collect_backends = lambda: [
    BackendItem("manual", True, pid=7, argv=["hermes", "dashboard", "--port", "9119"], this_home=True)]
watching.append(True)
print(old_backend_notice())
"""


def test_reading_the_mode_of_the_active_home_writes_nothing(tmp_path):
    """The active home is the one whose config loaders keep a last-good copy: the notice's read of
    ``dashboard.sessions`` must not (a child process, so the suite's stub of the switch is not in it)."""
    home, env = _home(tmp_path)
    env.pop("HERMES_HOSTING", None)
    result = subprocess.run([sys.executable, "-c", _ACTIVE_HOME_NOTICE], cwd=REPO_ROOT, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already run in the gateway: this old backend only passes them through" in result.stdout  # it was read
    assert _audit(result, "WRITE") == []
    assert sorted(path.name for path in home.iterdir()) == ["config.yaml"]
