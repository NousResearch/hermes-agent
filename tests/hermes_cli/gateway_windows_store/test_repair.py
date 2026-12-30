"""An install the old build broke heals after the Store update; a script install is left alone (#154335)."""
import json
import time

import pytest

from hermes_cli import gateway, gateway_windows, gateway_windows_store
from hermes_cli import gateway_migrate_backends_windows as migrate_win
from hermes_cli import gateway_runtime_service as service
from hermes_cli import gateway_runtime_service_identity as identity
from hermes_cli.gateway_runtime_service_identity import launcher_spec_identity
from tests.hermes_cli.gateway_windows_store.packaged import (
    ALIASES,
    PER_PACKAGE,
    PER_PACKAGE_GATEWAY,
    PYTHON,
    SHARED_GATEWAY,
    as_unpackaged,
)
from tests.hermes_cli.test_gateway_windows_dead_launcher import _fake_schtasks

pytestmark = pytest.mark.platforms("any")


def _program(spec):
    return launcher_spec_identity(spec.read_bytes())[1][0]


def _requires(spec):
    return launcher_spec_identity(spec.read_bytes())[2]


def test_the_repair_replaces_a_launcher_that_runs_python_inside_the_package(broken):
    broken.present.add(PER_PACKAGE_GATEWAY)
    startup = broken.startup.read_bytes()

    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert _program(broken.spec) == PER_PACKAGE
    assert _requires(broken.spec) == PER_PACKAGE_GATEWAY
    assert f"{PER_PACKAGE} gateway run" in broken.cmd.read_text(encoding="utf-8").splitlines()
    # Non-destructive ensure contract: refresh_dead_launcher rewrites only the launcher files;
    # reconcile_autostart_launchers / install updates the Startup shortcut.
    assert broken.startup.read_bytes() == startup
    # The alias path does not move with package updates: the next ensure leaves it alone.
    healed = broken.spec.read_bytes()
    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert broken.spec.read_bytes() == healed


def test_store_reconcile_preserves_working_unpackaged_legacy_vbs_without_spec(store, monkeypatch, tmp_path, drifted):
    """A Store install must not replace a working script install's legacy .vbs task or Startup
    entry before a .launcher.json exists for it (otherwise it would register the Store alias
    pointing at a nonexistent spec and delete the working legacy .vbs)."""
    from tests.hermes_cli.test_gateway_runtime_service_detail import _installed_vbs

    script_python = tmp_path / "hermes-agent" / "venv" / "Scripts" / "python.exe"
    script_python.parent.mkdir(parents=True)
    script_python.write_bytes(b"")
    store.present.add(PER_PACKAGE_GATEWAY)
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    svc = store.home / "gateway-service"
    svc.mkdir(exist_ok=True)
    legacy_vbs = svc / f"{name}.vbs"
    tmp_vbs = _installed_vbs(svc, str(store.home))
    legacy_vbs.write_text(
        tmp_vbs.read_text(encoding="utf-8").replace(
            f'"{__import__("sys").executable}', f'"{script_python}'
        ),
        encoding="utf-16",
    )
    tmp_vbs.unlink()
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: svc / f"{name}.cmd")

    assert gateway_windows_store.task_launcher_script() is None
    assert gateway_windows.reconcile_scheduled_task(name) is False
    assert drifted == [] and legacy_vbs.is_file()

    startup = tmp_path / "Startup"
    startup.mkdir()
    startup_vbs = startup / f"{name}.vbs"
    startup_vbs.write_text(f'target = "{legacy_vbs}"\r\n', encoding="utf-16")
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: False)
    monkeypatch.setattr(gateway_windows, "get_startup_entry_path", lambda: startup / f"{name}.lnk")
    monkeypatch.setattr(gateway_windows, "_legacy_startup_entry_path", lambda: startup / f"{name}.cmd")
    assert gateway_windows.reconcile_autostart_launchers() == ([], [])
    assert startup_vbs.is_file() and legacy_vbs.is_file()


@pytest.mark.parametrize("legacy", [False, True], ids=["spec", "vbs"])
@pytest.mark.parametrize("described", [True, False], ids=["described", "undescribed"])
@pytest.mark.parametrize("alias_on", [True, False])
def test_a_script_update_leaves_the_store_apps_working_login_item_alone(store, monkeypatch, tmp_path, legacy, alias_on, described):
    """A script install and the Store app share one home: a script update used to rewrite the Store app's
    launcher files and then replace its task."""
    from hermes_cli import update_launch_files
    from tests.hermes_cli.test_gateway_migrate_backends_windows import _lnk

    store.present.add(PER_PACKAGE_GATEWAY)
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir(exist_ok=True)
    gateway_windows._write_launcher_scripts(gateway_windows._render_launchers(gateway_windows._launcher_settings(store.home), cmd))
    launcher = gateway_windows.launcher_spec_path(cmd)
    xml = gateway_windows._build_scheduled_task_xml(name, launcher, "DESKTOP-1\\owner")
    if legacy:
        launcher.unlink()
        launcher = cmd.with_suffix(".vbs")
        launcher.write_text(f'env.Item("HERMES_HOME") = "{store.home}"\r\nIf Not CreateObject("Scripting.FileSystemObject").FileExists("{PER_PACKAGE}") '
                            "Then WScript.Quit 0\r\n", encoding="utf-16")
        store.present.add(PER_PACKAGE)
        command, arguments = (xml.split(f"<{tag}>")[1].split(f"</{tag}>")[0] for tag in ("Command", "Arguments"))
        xml = xml.replace(command, "wscript.exe", 1).replace(f"<Arguments>{arguments}", f'<Arguments>//B //Nologo "{launcher}"')
    if not alias_on:
        store.present.clear()
    before = {path.name: path.read_bytes() for path in cmd.parent.iterdir()}

    monkeypatch.setattr(gateway, "get_python_path", lambda: str(tmp_path / "hermes-agent" / "venv" / "Scripts" / "python.exe"))
    monkeypatch.setattr(gateway_windows, "is_installed", lambda: True)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _name: xml if described else None)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: cmd)
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    # A leftover Startup entry, here one of another home, must not stand in for the undescribed task.
    startup = tmp_path / "Startup"
    startup.mkdir()
    (startup / f"{name}.lnk").write_bytes(_lnk(r"C:\other\pythonw.exe", r'--startup "C:\other\Hermes_Gateway.launcher.json"'))
    monkeypatch.setattr(gateway_windows, "get_startup_entry_path", lambda: startup / f"{name}.lnk")
    monkeypatch.setattr(gateway_windows, "_legacy_startup_entry_path", lambda: startup / f"{name}.cmd")
    replaced = []
    monkeypatch.setattr(gateway_windows, "reconcile_scheduled_task", replaced.append)
    monkeypatch.setattr(migrate_win, "task_state", lambda _name: "enabled")
    monkeypatch.setattr(gateway_windows, "reconcile_autostart_launchers", lambda: ([], []))

    update_launch_files._refresh_windows_launcher_scripts()

    after = {path.name: path.read_bytes() for path in cmd.parent.iterdir()}
    assert (after == before) is alias_on
    assert replaced == ([] if alias_on or not described else [name])


@pytest.mark.parametrize("alias_on", [True, False])
def test_one_packages_repair_leaves_another_packages_working_task_alone(store, monkeypatch, drifted, alias_on):
    """The Store and the direct-download package can share one home. Each registers its own alias, so to
    either one the other's task looks outdated."""
    other = PER_PACKAGE_GATEWAY.replace("sznbd6dv1j3v4", "0123456789abc")
    store.present.update({PER_PACKAGE_GATEWAY, other} if alias_on else {PER_PACKAGE_GATEWAY})
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir(exist_ok=True)
    gateway_windows._write_launcher_scripts(gateway_windows._render_launchers(gateway_windows._launcher_settings(store.home), cmd))
    spec = gateway_windows.launcher_spec_path(cmd)
    data = json.loads(spec.read_text(encoding="utf-8"))
    data["requires"] = other
    data["argv"][0] = data["argv"][0].replace("sznbd6dv1j3v4", "0123456789abc")
    spec.write_text(json.dumps(data), encoding="utf-8")
    before = spec.read_bytes()
    xml = gateway_windows._build_scheduled_task_xml(name, spec, "DESKTOP-1\\owner").replace(PER_PACKAGE_GATEWAY, other)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: cmd)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _name: xml)

    assert gateway_windows.reconcile_scheduled_task(name) is not alias_on
    assert (spec.read_bytes() == before) is alias_on
    assert bool(drifted) is not alias_on


@pytest.mark.parametrize("program, kept", [
    (r"C:\hermes\venv\Scripts\python.exe", True), (rf"{ALIASES}\python.exe", True), (PYTHON, False), (PER_PACKAGE, False)])
def test_a_store_repair_keeps_a_script_installs_cmd_task(store, monkeypatch, drifted, program, kept):
    """The oldest script installs registered the ``.cmd`` itself, so rewriting it changes what sign-in starts
    even when Windows then refuses the new task."""
    from tests.hermes_cli.test_gateway_runtime_service_legacy_task import _legacy_task_xml

    store.present.add(PER_PACKAGE_GATEWAY)
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir(exist_ok=True)
    cmd.write_text(f'@echo off\r\n"{program}" -m hermes_cli.main gateway run\r\n', encoding="utf-8")
    before = cmd.read_bytes()
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: cmd)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _name: _legacy_task_xml(str(cmd)))

    assert gateway_windows.reconcile_scheduled_task(name) is not kept
    assert (cmd.read_bytes() == before) is kept


@pytest.mark.parametrize("gui_python", [True, False])
def test_a_task_is_not_pointed_at_a_missing_pythonw(store, monkeypatch, tmp_path, gui_python):
    """The spec's python.exe can outlive its pythonw.exe; comparing the task with that dead command found
    nothing to repair."""
    as_unpackaged(monkeypatch)
    _name, spec, python = _script_install(store, monkeypatch, tmp_path)
    recorded = gateway_windows.gui_python_for(python)
    if gui_python:
        (tmp_path / "hermes-agent" / "venv" / "Scripts" / "pythonw.exe").touch()
    current = str(tmp_path / "new" / "python.exe")
    monkeypatch.setattr(gateway, "get_python_path", lambda: current)

    command, _arguments = gateway_windows._task_action_for(spec)

    assert command == (recorded if gui_python else gateway_windows.gui_python_for(current))


@pytest.mark.parametrize("vbscript, python_exists, verified, starts", [
    (True, True, True, True), (True, False, True, False), (False, True, True, False), (True, True, False, False)])
def test_a_legacy_task_not_known_to_run_is_not_a_working_login_item(
        store, monkeypatch, tmp_path, vbscript, python_exists, verified, starts):
    """An update removes Startup entries beside a task only when that task reaches the gateway."""
    as_unpackaged(monkeypatch)
    python = tmp_path / "venv" / "python.exe"
    python.parent.mkdir()
    if python_exists:
        python.touch()
    vbs = tmp_path / "Hermes_Gateway.vbs"
    monkeypatch.setattr(gateway_windows, "_hermes_home", lambda: store.home)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(gateway_windows_store, "vbs_runtime_available", lambda: vbscript)
    monkeypatch.setattr(gateway_windows_store, "_registered_launcher_info", lambda _home, _name: (vbs, "wscript.exe"))
    monkeypatch.setattr(gateway_windows_store, "_read_launcher_file",
                        lambda path: (path, str(store.home), str(python)) if verified else None)

    assert gateway_windows_store.registered_task_can_start(store.home, "Hermes_Gateway") is starts


def _script_install(store, monkeypatch, tmp_path, python_exists=True):
    """A script install's launcher in the shared home, as its own ``gateway install`` wrote it."""
    script_python = tmp_path / "hermes-agent" / "venv" / "Scripts" / "python.exe"
    if python_exists:
        script_python.parent.mkdir(parents=True)
        script_python.write_bytes(b"")
    name = f"Hermes_Gateway_{service.service_suffix(store.home)}"
    cmd = store.home / "gateway-service" / f"{name}.cmd"
    cmd.parent.mkdir(exist_ok=True)
    with monkeypatch.context() as script_install:
        script_install.setattr(gateway, "get_python_path", lambda: str(script_python))
        gateway_windows._write_launcher_scripts(gateway_windows._render_launchers(gateway_windows._launcher_settings(store.home), cmd))
    return name, gateway_windows.launcher_spec_path(cmd), str(script_python)


def test_store_ensure_leaves_a_shared_source_task_to_its_owner(store, monkeypatch, tmp_path):
    """Store ensure cold-starting against a shared home with a live source-install task must
    fall back to unmanaged startup (None) without running or modifying the source task, while
    still rejecting a task whose launcher script does not live under spec.pythonpath[0]."""
    store.name, store.spec, python = _script_install(store, monkeypatch, tmp_path)
    (tmp_path / "hermes-agent" / "venv" / "Scripts" / "pythonw.exe").touch()
    with monkeypatch.context() as source:
        from hermes_cli.gateway_windows_spec import launcher_script_path

        source.setattr(gateway, "get_python_path", lambda: python)
        real_launcher = launcher_script_path()
        store.frozen_xml = gateway_windows._build_scheduled_task_xml(store.name, store.spec, "DESKTOP-1\\owner")
        xml = _fake_schtasks(monkeypatch, task=store, use_frozen=True, allow_reregister=False)
        assert service._windows(store.home, time.monotonic() + 5) is not None

    before = store.spec.read_bytes()
    monkeypatch.setattr(gateway, "PROJECT_ROOT", tmp_path / "store-payload" / "repo")
    assert service._windows(store.home, time.monotonic() + 5) is None
    assert store.spec.read_bytes() == before and xml[0] == store.frozen_xml

    # A script outside spec.pythonpath[0] stays refused even under a Store install.
    rogue = tmp_path / "rogue" / "gateway_windows_launcher.py"
    rogue.parent.mkdir()
    rogue.write_text("# rogue\n", encoding="utf-8")
    assert real_launcher in store.frozen_xml
    xml[0] = store.frozen_xml.replace(real_launcher, str(rogue))
    with pytest.raises(service.RuntimeStartError):
        service._windows(store.home, time.monotonic() + 5)


@pytest.mark.parametrize("python_exists", [True, False])
def test_a_store_install_leaves_a_script_install_s_launcher_alone(store, monkeypatch, tmp_path, python_exists):
    """Script install and Store app share one home: the script install's launcher is its own business."""
    store.present.add(PER_PACKAGE_GATEWAY)
    name, spec, _python = _script_install(store, monkeypatch, tmp_path, python_exists)
    before = spec.read_bytes()

    assert not gateway_windows_store.refresh_dead_launcher(store.home, name)
    assert spec.read_bytes() == before


@pytest.fixture
def drifted(store, monkeypatch):
    """A registered task whose XML predates the template: ``gateway start`` re-registers it."""
    registered = []
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    monkeypatch.setattr(gateway_windows, "scheduled_task_drift", lambda _name: ["LogonTrigger Delay differs"])
    monkeypatch.setattr(migrate_win, "foreign_task", lambda _home: None)
    monkeypatch.setattr(migrate_win, "task_state", lambda _name: "enabled")
    monkeypatch.setattr(gateway_windows, "_install_scheduled_task", lambda name, script: registered.append(script) or (True, "ok"))
    return registered


def test_a_task_drift_repair_keeps_a_script_install_s_working_launcher(store, monkeypatch, tmp_path, drifted):
    """A Store install must leave a shared script install's working task registration untouched
    instead of re-registering it against a versioned Store gateway_windows_launcher.py."""
    store.present.add(PER_PACKAGE_GATEWAY)
    name, spec, script_python = _script_install(store, monkeypatch, tmp_path)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    before = spec.read_bytes()

    assert gateway_windows.reconcile_scheduled_task(name) is False
    assert spec.read_bytes() == before and drifted == []

    # Even if task_action_for is called directly under a Store package, it must never pair the
    # script install's pythonw.exe with a WindowsApps gateway_windows_launcher.py.
    from tests.hermes_cli.gateway_windows_store.packaged import FULL_NAME

    packaged_root = rf"C:\Program Files\WindowsApps\{FULL_NAME}\app\resources\agent-payload\repo"
    monkeypatch.setattr(gateway_windows, "project_root_str", lambda: packaged_root)
    assert gateway_windows_store.is_packaged_program(packaged_root)
    cmd, args = gateway_windows._task_action_for(spec)
    assert not (
        cmd.lower() == gateway_windows.gui_python_for(script_python).lower()
        and "windowsapps" in args.lower()
    )


@pytest.mark.parametrize("packaged", [True, False])
def test_a_task_drift_repair_renders_a_launcher_that_cannot_run(store, monkeypatch, tmp_path, drifted, packaged):
    """A script install's launcher whose python is gone is re-rendered; so is everything off a Store
    install, exactly as before."""
    store.present.add(PER_PACKAGE_GATEWAY)
    name, spec, _python = _script_install(store, monkeypatch, tmp_path, python_exists=not packaged)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    if not packaged:
        as_unpackaged(monkeypatch)
    monkeypatch.setattr(gateway, "get_python_path", lambda: PYTHON)

    assert gateway_windows.reconcile_scheduled_task(name)

    assert _program(spec) == (PER_PACKAGE if packaged else PYTHON)
    assert _requires(spec) == (PER_PACKAGE_GATEWAY if packaged else None)


def test_a_home_that_cannot_be_resolved_leaves_the_launcher(broken, monkeypatch):
    broken.present.add(PER_PACKAGE_GATEWAY)
    before = broken.spec.read_bytes()

    def denied(self, strict=False):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(type(broken.home), "resolve", denied)

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert broken.spec.read_bytes() == before


def test_a_gone_alias_is_never_swapped_for_the_shared_one(broken):
    """Package uninstalled, another build still declares the name: the launcher keeps this package's
    alias and ends at its alias check, instead of starting the other build with this home."""
    broken.present.add(PER_PACKAGE_GATEWAY)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    healed = broken.spec.read_bytes()
    broken.present.discard(PER_PACKAGE_GATEWAY)
    broken.present.add(SHARED_GATEWAY)

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert broken.spec.read_bytes() == healed and _requires(broken.spec) == PER_PACKAGE_GATEWAY
    assert gateway_windows_store.launcher_blocked(broken.home, broken.name)


def test_with_the_alias_off_the_repair_leaves_the_launcher(broken, caplog):
    before = broken.spec.read_bytes()

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert broken.spec.read_bytes() == before
    assert "App execution aliases" in caplog.text


def test_ensure_heals_the_task_launcher_then_falls_back_until_task_xml_updates(broken, monkeypatch):
    broken.present.add(PER_PACKAGE_GATEWAY)
    with monkeypatch.context() as old_build:
        as_unpackaged(old_build)
        broken.frozen_xml = gateway_windows._build_scheduled_task_xml(broken.name, broken.spec, "DESKTOP-1\\owner")
    assert gateway_windows.gui_python_for(PYTHON) in broken.frozen_xml
    xml_box = _fake_schtasks(monkeypatch, task=broken, use_frozen=True, allow_reregister=False)

    # Spec is repaired to the alias; ensure leaves the frozen task untouched and falls back unmanaged.
    assert service._windows(broken.home, time.monotonic() + 5) is None
    assert _program(broken.spec) == PER_PACKAGE and _requires(broken.spec) == PER_PACKAGE_GATEWAY
    assert gateway_windows.gui_python_for(PYTHON) in xml_box[0]

    # Once registered on the version-independent GUI alias, ensure runs the task directly.
    xml_box[0] = gateway_windows._build_scheduled_task_xml(broken.name, broken.spec, "DESKTOP-1\\owner")
    found = service._windows(broken.home, time.monotonic() + 5)
    assert found is not None and found.start_argv == ("schtasks.exe", "/Run", "/TN", broken.name)


def test_ensure_skips_a_task_that_cannot_start_while_the_alias_is_off(broken, monkeypatch):
    """The task would end at once with no gateway; the ensure's own start runs inside
    the package (the desktop app), so the gateway still starts when the app opens."""
    monkeypatch.setattr(gateway_windows, "_build_scheduled_task_xml", lambda name, _p, user: (
        f'<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        f'<Principals><Principal id="Author"><UserId>{user}</UserId></Principal></Principals>'
        f'<Actions Context="Author"><Exec><Command>{gateway_windows.gui_python_for(PYTHON)}</Command>'
        f'<Arguments>-I "x" "{broken.spec}"</Arguments></Exec></Actions></Task>'
    ))
    _fake_schtasks(monkeypatch, task=broken)
    monkeypatch.setattr(identity, "verify_windows_task", lambda *a, **k: None)
    assert service._windows(broken.home, time.monotonic() + 5) is None


def test_ensure_skips_the_task_when_the_alias_is_turned_off_after_install(broken, monkeypatch):
    """The launcher would end quietly at its alias check and the gateway would never start: ensure
    starts it itself instead."""
    broken.present.add(PER_PACKAGE_GATEWAY)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    broken.present.clear()
    _fake_schtasks(monkeypatch, task=broken)

    assert gateway_windows_store.launcher_blocked(broken.home, broken.name)
    assert service._windows(broken.home, time.monotonic() + 5) is None
