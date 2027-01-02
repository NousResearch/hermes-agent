"""An install the old build broke heals after the Store update; a script install is left alone (#154335)."""
import time

import pytest

from hermes_cli import gateway, gateway_windows, gateway_windows_store
from hermes_cli import gateway_runtime_service as service
from hermes_cli import gateway_runtime_service_identity as identity
from hermes_cli.gateway_runtime_service_identity import _vbs_identity, launcher_text
from tests.hermes_cli.gateway_windows_store.packaged import FULL_NAME, PER_PACKAGE, PYTHON, SHARED, as_unpackaged
from tests.hermes_cli.test_gateway_windows_dead_launcher import _fake_schtasks

pytestmark = pytest.mark.platforms("any")

# The same package family after a Store update: a new versioned folder, the same per-package alias.
UPDATED = FULL_NAME.replace("2026.7946.591.0", "2026.8001.12.0")


def _program(vbs):
    return _vbs_identity(launcher_text(vbs.read_bytes()))[1][0]


def _payload_root(monkeypatch, full_name):
    """The checkout the launcher's PYTHONPATH names lives in the versioned package folder too."""
    root = rf"C:\Program Files\WindowsApps\{full_name}\app\resources\agent-payload\hermes-agent"
    monkeypatch.setattr(gateway_windows, "project_root_str", lambda: root)


def test_the_repair_replaces_a_launcher_that_runs_python_inside_the_package(broken):
    broken.present.add(PER_PACKAGE)
    startup = broken.startup.read_bytes()

    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert _program(broken.vbs) == PER_PACKAGE
    assert f"{PER_PACKAGE} gateway run" in broken.cmd.read_text(encoding="utf-8").splitlines()
    # The Startup entry only chains to the launcher by path: it is healed without being touched.
    assert broken.startup.read_bytes() == startup and str(broken.vbs) in startup.decode("utf-16")
    # The alias path does not move with package updates: the next ensure leaves it alone.
    healed = broken.vbs.read_bytes()
    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert broken.vbs.read_bytes() == healed


def test_ensure_moves_an_alias_launcher_to_the_updated_package_folder(broken, monkeypatch):
    """The alias path survives a Store update, but the launcher's VIRTUAL_ENV and PYTHONPATH named the
    versioned folder the update deletes (#172497): ensure re-renders it for the updated package."""
    broken.present.add(PER_PACKAGE)
    _payload_root(monkeypatch, FULL_NAME)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert FULL_NAME in broken.vbs.read_text(encoding="utf-16")
    monkeypatch.setattr(gateway, "get_python_path", lambda: PYTHON.replace(FULL_NAME, UPDATED))
    _payload_root(monkeypatch, UPDATED)
    _fake_schtasks(monkeypatch, task=broken)

    found = service._windows(broken.home, time.monotonic() + 5)

    assert found is not None and found.start_argv == ("schtasks.exe", "/Run", "/TN", broken.name)
    rendered = gateway_windows._render_launchers(gateway_windows._launcher_settings(broken.home), broken.cmd)
    assert [path.read_bytes() for path, _, _ in rendered] == [text.encode(enc) for _, text, enc in rendered]
    assert _program(broken.vbs) == PER_PACKAGE and FULL_NAME not in broken.vbs.read_text(encoding="utf-16")
    # Current again: the next ensure leaves it alone.
    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)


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
    return name, cmd.with_suffix(".vbs"), str(script_python)


@pytest.mark.parametrize("python_exists", [True, False])
def test_a_store_install_leaves_a_script_install_s_launcher_alone(store, monkeypatch, tmp_path, python_exists):
    """Script install and Store app share one home: the script install's launcher is its own business."""
    store.present.add(PER_PACKAGE)
    name, vbs, _python = _script_install(store, monkeypatch, tmp_path, python_exists)
    before = vbs.read_bytes()

    assert not gateway_windows_store.refresh_dead_launcher(store.home, name)
    assert vbs.read_bytes() == before


@pytest.fixture
def drifted(store, monkeypatch):
    """A registered task whose XML predates the template: ``gateway start`` re-registers it."""
    registered = []
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    monkeypatch.setattr(gateway_windows, "scheduled_task_drift", lambda _name: ["LogonTrigger Delay differs"])
    monkeypatch.setattr(gateway_windows, "_install_scheduled_task", lambda name, script: registered.append(script) or (True, "ok"))
    return registered


def test_a_task_drift_repair_keeps_a_script_install_s_working_launcher(store, monkeypatch, tmp_path, drifted):
    store.present.add(PER_PACKAGE)
    name, vbs, _python = _script_install(store, monkeypatch, tmp_path)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    before = vbs.read_bytes()

    assert gateway_windows.reconcile_scheduled_task(name)

    assert vbs.read_bytes() == before and drifted == [vbs.with_suffix(".cmd")]


@pytest.mark.parametrize("packaged", [True, False])
def test_a_task_drift_repair_renders_a_launcher_that_cannot_run(store, monkeypatch, tmp_path, drifted, packaged):
    """A script install's launcher whose python is gone is re-rendered; so is everything off a Store
    install, exactly as before."""
    store.present.add(PER_PACKAGE)
    name, vbs, _python = _script_install(store, monkeypatch, tmp_path, python_exists=not packaged)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    if not packaged:
        as_unpackaged(monkeypatch)
    monkeypatch.setattr(gateway, "get_python_path", lambda: PYTHON)

    assert gateway_windows.reconcile_scheduled_task(name)

    assert _program(vbs) == (PER_PACKAGE if packaged else PYTHON)


def test_a_home_that_cannot_be_resolved_leaves_the_launcher(broken, monkeypatch):
    broken.present.add(PER_PACKAGE)
    before = broken.vbs.read_bytes()

    def denied(self, strict=False):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(type(broken.home), "resolve", denied)

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert broken.vbs.read_bytes() == before


def test_a_gone_alias_is_never_swapped_for_the_shared_one(broken):
    """Package uninstalled, another build still declares the name: the launcher keeps this package's
    alias and ends at its alias check, instead of starting the other build with this home."""
    broken.present.add(PER_PACKAGE)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    healed = broken.vbs.read_bytes()
    broken.present.discard(PER_PACKAGE)
    broken.present.add(SHARED)

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert broken.vbs.read_bytes() == healed and _program(broken.vbs) == PER_PACKAGE
    assert gateway_windows_store.launcher_blocked(broken.home, broken.name)


def test_with_the_alias_off_the_repair_leaves_the_launcher(broken, caplog):
    before = broken.vbs.read_bytes()

    assert not gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)

    assert broken.vbs.read_bytes() == before
    assert "App execution aliases" in caplog.text


def test_ensure_heals_the_task_launcher_then_runs_the_task(broken, monkeypatch):
    broken.present.add(PER_PACKAGE)
    _fake_schtasks(monkeypatch, task=broken)

    found = service._windows(broken.home, time.monotonic() + 5)

    assert found is not None and found.start_argv == ("schtasks.exe", "/Run", "/TN", broken.name)
    assert _program(broken.vbs) == PER_PACKAGE


def test_ensure_skips_a_task_that_cannot_start_while_the_alias_is_off(broken, monkeypatch):
    """The task would end at once with result 0 and no gateway; the ensure's own start runs inside
    the package (the desktop app), so the gateway still starts when the app opens."""
    _fake_schtasks(monkeypatch, task=broken)
    # Off Windows a ``C:\\...\\python.exe`` path has no basename to verify by; the binding is proved above.
    monkeypatch.setattr(identity, "verify_windows_task", lambda *a, **k: None)
    assert service._windows(broken.home, time.monotonic() + 5) is None


def test_ensure_skips_the_task_when_the_alias_is_turned_off_after_install(broken, monkeypatch):
    """The launcher would end quietly at its alias check and the gateway would never start: ensure
    starts it itself instead."""
    broken.present.add(PER_PACKAGE)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    broken.present.clear()
    _fake_schtasks(monkeypatch, task=broken)

    assert gateway_windows_store.launcher_blocked(broken.home, broken.name)
    assert service._windows(broken.home, time.monotonic() + 5) is None
