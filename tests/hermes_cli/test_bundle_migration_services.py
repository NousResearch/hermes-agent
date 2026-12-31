"""Service ownership and pending re-registration tests for bundle migration (HACORE-860)."""

from __future__ import annotations

from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

import pytest

from hermes_cli import gateway
from hermes_cli.bundle_migration import inspect_source_install, migrate_from_source
import hermes_cli.bundle_migration.service_handoff as handoff_mod
import hermes_cli.bundle_migration.services as services_mod
from hermes_cli.bundle_migration.models import SourceServiceRef
from hermes_cli.bundle_migration.pending_state import (
    load_pending_reregister_services,
    save_pending_reregister_services,
)
from hermes_cli.gateway_migrate_backends_host import unit_text_environment
from hermes_cli.gateway_windows import _build_scheduled_task_xml, launcher_spec_path

from tests.hermes_cli.bundle_migration_test_support import _fake_bundle_root, _init_source_repo, _seed_hermes_home


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("installed", [True, False], ids=["live", "dangling"])
def test_desktop_switch_defers_before_stopping_dashboard_launchagent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed: bool,
) -> None:
    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    if installed:
        _init_source_repo(root)
    plist = fake_home / "Library" / "LaunchAgents" / "local.hermes.personal.plist"
    plist.parent.mkdir(parents=True)
    original = plistlib.dumps({
        "Label": plist.stem,
        "ProgramArguments": [str(root / "venv/bin/hermes"), "serve"],
        "EnvironmentVariables": {"HERMES_HOME": str(home)},
    })
    plist.write_bytes(original)
    inspection = inspect_source_install(home, platform="darwin")
    assert [service.kind for service in inspection.services] == ["launchd_dashboard"]

    def unexpected(*args, **kwargs):
        pytest.fail(f"Unexpected service or PID handoff: {args}, {kwargs}")

    result = migrate_from_source(
        hermes_home=home, source_root=root if installed else None, platform="darwin",
        delete_checkout=False, require_compatible=True,
        force_stop=True, stop_pids_fn=unexpected, remove_service_fn=unexpected, reregister_service_fn=unexpected,
    )
    assert result.status == "deferred"
    assert plist.read_bytes() == original


def test_pending_reregister_refuses_foreign_owned_service_and_never_passes_force_unit_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    other_home = tmp_path / "other-hermes-home"
    other_home.mkdir()

    # 1. _default_reregister_service must explicitly pass --profile default (even with sticky active_profile),
    #    use --force, and NEVER pass --force-unit-path.
    (hermes_home / "active_profile").write_text("sticky-other\n", encoding="utf-8")
    captured_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd, **_kw):
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    orig_subproc_run = handoff_mod.subprocess.run
    monkeypatch.setattr(handoff_mod.subprocess, "run", _fake_subproc_run)
    assert handoff_mod._default_reregister_service("default", system=False, hermes_home=hermes_home) is True
    monkeypatch.setattr(handoff_mod.subprocess, "run", orig_subproc_run)
    assert len(captured_cmds) == 1
    assert "--profile" in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index("--profile") + 1] == "default"
    assert "--force" in captured_cmds[0]
    assert "--force-unit-path" not in captured_cmds[0]

    # 2. Linux systemd: foreign-owned unit at target path blocks pending replay & keeps pending entry.
    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    target_unit = unit_dir / "hermes-gateway.service"
    original_unit_text = (
        f"[Service]\nEnvironment=\"HERMES_HOME={other_home}\"\nExecStart=/opt/other/hermes gateway run\n"
    )
    target_unit.write_text(original_unit_text, encoding="utf-8")
    assert save_pending_reregister_services(hermes_home, [("default", False)]) is True

    rereg_called = False

    def _should_not_overwrite(_prof: str, _sys: bool, _h: Path) -> bool:
        nonlocal rereg_called
        rereg_called = True
        return True

    res_linux = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        reregister_service_fn=_should_not_overwrite,
    )
    assert res_linux.ok is False
    assert res_linux.status == "failed"
    assert rereg_called is False
    assert target_unit.read_text(encoding="utf-8") == original_unit_text
    assert len(load_pending_reregister_services(hermes_home)) == 1

    # 3. macOS launchd: foreign-owned plist at target path also blocks pending replay & keeps pending entry.
    agents_dir = fake_home / "Library" / "LaunchAgents"
    agents_dir.mkdir(parents=True)
    target_plist = agents_dir / "ai.hermes.gateway.plist"
    target_plist.write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway",
                "ProgramArguments": ["/opt/other/hermes", "gateway", "run"],
                "EnvironmentVariables": {"HERMES_HOME": str(other_home)},
            }
        )
    )
    res_mac = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="darwin",
        reregister_service_fn=_should_not_overwrite,
    )
    assert res_mac.ok is False
    assert res_mac.status == "failed"
    assert rereg_called is False
    assert len(load_pending_reregister_services(hermes_home)) == 1

    # 3b. Windows native %LOCALAPPDATA%\hermes root + UTF-16 BOM rendered Startup VBS +
    #     USERPROFILE fallback when APPDATA is unset.
    win_user = tmp_path / "win-user"
    win_local = win_user / "AppData" / "Local"
    win_native_home = win_local / "hermes"
    win_native_home.mkdir(parents=True)
    win_startup_fallback = (
        win_user / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    )
    win_startup_fallback.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(win_local))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setenv("USERPROFILE", str(win_user))
    assert save_pending_reregister_services(win_native_home, [("default", False)]) is True

    foreign_chain = f'target = "{other_home / "gateway-service" / "Hermes_Gateway.vbs"}"\r\n'
    (win_startup_fallback / "Hermes_Gateway.vbs").write_bytes(foreign_chain.encode("utf-16"))
    res_win = migrate_from_source(
        hermes_home=win_native_home,
        running_bundle_root=bundle_root,
        platform="win32",
        reregister_service_fn=_should_not_overwrite,
    )
    assert res_win.ok is False
    assert res_win.status == "failed"
    assert rereg_called is False
    assert len(load_pending_reregister_services(win_native_home)) == 1

    work_home = win_native_home / "profiles" / "work"
    work_home.mkdir(parents=True)
    (work_home / "profile.yaml").write_text("name: work\n", encoding="utf-8")
    own_work_chain = f'target = "{work_home / "gateway-service" / "Hermes_Gateway_work.vbs"}"\r\n'
    (win_startup_fallback / "Hermes_Gateway_work.vbs").write_bytes(own_work_chain.encode("utf-16"))
    assert save_pending_reregister_services(win_native_home, [("work", False)]) is True
    win_rereg_calls: list[tuple[str, bool]] = []
    res_win_own = migrate_from_source(
        hermes_home=win_native_home,
        running_bundle_root=bundle_root,
        platform="win32",
        reregister_service_fn=lambda prof, is_sys, _h: (win_rereg_calls.append((prof, is_sys)) or True),
    )
    assert res_win_own.ok is True
    assert win_rereg_calls == [("work", False)]
    assert load_pending_reregister_services(win_native_home) == []

    # 3c. Existing Windows Scheduled Task XML pointing into another home's gateway-service blocks replay.
    (win_startup_fallback / "Hermes_Gateway.vbs").unlink()
    foreign_task_xml = _build_scheduled_task_xml(
        "Hermes_Gateway",
        other_home / "gateway-service" / "Hermes_Gateway.vbs",
        None,
    )
    monkeypatch.setattr(
        services_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout=foreign_task_xml.encode("utf-16"), stderr=b""
        ),
    )
    assert save_pending_reregister_services(win_native_home, [("default", False)]) is True
    res_task_foreign = migrate_from_source(
        hermes_home=win_native_home,
        running_bundle_root=bundle_root,
        platform="win32",
        reregister_service_fn=_should_not_overwrite,
    )
    assert res_task_foreign.ok is False
    assert res_task_foreign.status == "failed"
    assert rereg_called is False
    assert len(load_pending_reregister_services(win_native_home)) == 1

    # 3d. Isolated process HOME does not shadow real account service dirs.
    isolated_home = tmp_path / "isolated-proc-home"
    iso_unit_dir = isolated_home / ".config" / "systemd" / "user"
    iso_unit_dir.mkdir(parents=True)
    (iso_unit_dir / "hermes-gateway.service").write_text(
        f"[Service]\nEnvironment=\"HERMES_HOME={other_home}\"\nExecStart=/opt/other/hermes gateway run\n",
        encoding="utf-8",
    )
    target_unit.unlink()
    monkeypatch.setattr(Path, "home", lambda: isolated_home)
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setenv("HERMES_REAL_HOME", str(fake_home))
    assert save_pending_reregister_services(hermes_home, [("default", False)]) is True
    iso_calls: list[tuple[str, bool]] = []
    res_iso_ok = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        reregister_service_fn=lambda prof, is_sys, _h: (iso_calls.append((prof, is_sys)) or True),
    )
    assert res_iso_ok.ok is True
    assert iso_calls == [("default", False)]
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))

    # 4. Once unit belongs to THIS hermes_home, pending replay proceeds and clears the pending entry.
    assert save_pending_reregister_services(hermes_home, [("default", False)]) is True
    target_unit.write_text(
        f"[Service]\nEnvironment=\"HERMES_HOME={hermes_home}\"\nExecStart=/opt/own/hermes gateway run\n",
        encoding="utf-8",
    )
    rereg_calls: list[tuple[str, bool]] = []
    res_own = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        reregister_service_fn=lambda prof, is_sys, _h: (rereg_calls.append((prof, is_sys)) or True),
    )
    assert res_own.ok is True
    assert res_own.status == "cleaned_dangling_shims"
    assert rereg_calls == [("default", False)]
    assert load_pending_reregister_services(hermes_home) == []


def test_windows_task_removal_checks_live_owner_macos_pwd_order_non_english_absence_spaces_and_apostrophe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    _fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    other_home = tmp_path / "other-win-home"
    other_home.mkdir()

    # _remove_windows_service must not /End or /Delete a task whose live XML points to another home.
    stale_vbs = hermes_home / "gateway-service" / "Hermes_Gateway.vbs"
    stale_vbs.parent.mkdir(parents=True)
    stale_vbs.write_bytes(f'env.Item("HERMES_HOME") = "{hermes_home}"\r\n'.encode("utf-16"))
    foreign_xml = _build_scheduled_task_xml("Hermes_Gateway", other_home / "gateway-service" / "Hermes_Gateway.vbs", None)
    schtasks_calls: list[list[str]] = []

    def _fake_schtasks_foreign(cmd, **_kw):
        schtasks_calls.append(list(cmd))
        if "/XML" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=foreign_xml.encode("utf-16"), stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(services_mod.subprocess, "run", _fake_schtasks_foreign)
    monkeypatch.setattr(handoff_mod.subprocess, "run", _fake_schtasks_foreign)
    svc = SourceServiceRef(
        kind="windows_task",
        profile="default",
        identifier="Hermes_Gateway",
        path=str(stale_vbs),
        hermes_home=str(hermes_home),
    )
    assert handoff_mod._remove_windows_service(svc, []) is False
    assert not any("/End" in c or "/Delete" in c for c in schtasks_calls)
    assert stale_vbs.exists()

    # On macOS, _service_account_home must prefer pwd.getpwuid over HERMES_REAL_HOME (matching get_launchd_plist_path).
    if sys.platform != "win32":
        import pwd

        pwd_home = tmp_path / "pwd-mac-home"
        real_env_home = tmp_path / "env-real-home"
        (pwd_home / "Library" / "LaunchAgents").mkdir(parents=True)
        (real_env_home / "Library" / "LaunchAgents").mkdir(parents=True)
        (pwd_home / "Library" / "LaunchAgents" / "ai.hermes.gateway.plist").write_bytes(
            plistlib.dumps(
                {
                    "Label": "ai.hermes.gateway",
                    "ProgramArguments": ["/opt/other/hermes", "gateway", "run"],
                    "EnvironmentVariables": {"HERMES_HOME": str(other_home)},
                }
            )
        )
        monkeypatch.setattr(pwd, "getpwuid", lambda _uid: SimpleNamespace(pw_dir=str(pwd_home)))
        monkeypatch.setenv("HERMES_REAL_HOME", str(real_env_home))
        pwd_hermes = pwd_home / ".hermes"
        pwd_hermes.mkdir()
        conflict = services_mod.find_foreign_target_service("default", system=False, home=pwd_hermes, platform="darwin")
        assert conflict is not None
        assert conflict[0] == pwd_home / "Library" / "LaunchAgents" / "ai.hermes.gateway.plist"

    # Non-English Windows schtasks /Query error must still recognize an absent task via /Query /FO CSV /NH.
    def _fake_non_english_absent(cmd, **_kw):
        if "/XML" in cmd:
            return subprocess.CompletedProcess(
                cmd, 1, stdout=b"", stderr=b"FEHLER: Das System kann die angegebene Datei nicht finden."
            )
        if "/CSV" in cmd or "CSV" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=b'"\\OtherTask","N/A","Ready"\r\n', stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(services_mod.subprocess, "run", _fake_non_english_absent)
    xml_out, unreadable = services_mod._query_windows_task_xml("Hermes_Gateway")
    assert xml_out is None
    assert unreadable is False

    # Unquoted Exec/Command path with spaces (legacy .cmd task) must parse as one full path.
    legacy_cmd_xml = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        "<Actions><Exec>"
        "<Command>C:\\Users\\Jane Doe\\AppData\\Local\\hermes\\gateway-service\\Hermes_Gateway.cmd</Command>"
        "</Exec></Actions></Task>"
    )
    ref = services_mod._launcher_ref_from_task_xml(legacy_cmd_xml)
    assert ref == "C:\\Users\\Jane Doe\\AppData\\Local\\hermes\\gateway-service\\Hermes_Gateway.cmd"
    assert services_mod._home_from_gateway_service_path(ref) == Path("C:\\Users\\Jane Doe\\AppData\\Local\\hermes")

    # Apostrophe inside double-quoted VBS HERMES_HOME (e.g. C:\Users\O'Brien) must not truncate.
    vbs_obrien = 'env.Item("HERMES_HOME") = "C:\\Users\\O\'Brien\\AppData\\Local\\hermes"\r\n'
    assert services_mod._parse_windows_script_hermes_home(vbs_obrien) == Path(
        "C:\\Users\\O'Brien\\AppData\\Local\\hermes"
    )


def test_windows_scheduled_task_xml_wscript_flags_accepts_own_home_and_rejects_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    own_home = tmp_path / "Users" / "Jane Doe" / "AppData" / "Local" / "hermes"
    foreign_home = tmp_path / "Users" / "Jane Doe" / "AppData" / "Local" / "other-hermes"
    own_spec = own_home / "gateway-service" / "Hermes_Gateway.launcher.json"
    foreign_spec = foreign_home / "gateway-service" / "Hermes_Gateway.launcher.json"
    own_spec.parent.mkdir(parents=True)
    foreign_spec.parent.mkdir(parents=True)
    own_spec.write_text(
        json.dumps({
            "version": 1,
            "hermes_home": str(own_home),
            "working_dir": str(own_home),
            "env": {"HERMES_HOME": str(own_home), "HERMES_SUPERVISED_CHILD": "1"},
            "pythonpath": [],
            "argv": [r"C:\venv\Scripts\python.exe", "-m", "hermes_cli.main", "gateway", "run"],
        }),
        encoding="utf-8",
    )
    foreign_spec.write_text(
        json.dumps({
            "version": 1,
            "hermes_home": str(foreign_home),
            "working_dir": str(foreign_home),
            "env": {"HERMES_HOME": str(foreign_home), "HERMES_SUPERVISED_CHILD": "1"},
            "pythonpath": [],
            "argv": [r"C:\venv\Scripts\python.exe", "-m", "hermes_cli.main", "gateway", "run"],
        }),
        encoding="utf-8",
    )

    own_xml = _build_scheduled_task_xml("Hermes_Gateway", own_spec, None)
    foreign_xml = _build_scheduled_task_xml("Hermes_Gateway", foreign_spec, None)

    assert services_mod._launcher_ref_from_task_xml(own_xml) == str(own_spec)
    assert services_mod._launcher_ref_from_task_xml(foreign_xml) == str(foreign_spec)

    monkeypatch.setattr(
        services_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=own_xml.encode("utf-16"), stderr=b""),
    )
    assert services_mod.check_windows_task_ownership("Hermes_Gateway", own_home) is None

    monkeypatch.setattr(
        services_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=foreign_xml.encode("utf-16"), stderr=b""),
    )
    conflict = services_mod.check_windows_task_ownership("Hermes_Gateway", own_home)
    assert conflict is not None
    assert conflict[1] == foreign_home

    # Legacy wscript UNC paths with spaces (in share or subdir) stay intact while `//B //Nologo` stays excluded.
    unc_xml = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        "<Actions><Exec><Command>wscript.exe</Command>"
        "<Arguments>//server/Team Share/Jane Doe/gateway-service/Hermes_Gateway.vbs</Arguments>"
        "</Exec></Actions></Task>"
    )
    assert (
        services_mod._launcher_ref_from_task_xml(unc_xml)
        == "//server/Team Share/Jane Doe/gateway-service/Hermes_Gateway.vbs"
    )


def test_windows_startup_discovery_follows_chained_target_for_foreign_and_own_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from tests.hermes_cli.test_gateway_migrate_backends_windows import _lnk

    appdata = tmp_path / "Roaming"
    startup_dir = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    startup_dir.mkdir(parents=True)
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))

    active_home = tmp_path / "active-hermes"
    foreign_home = tmp_path / "foreign-hermes"
    (active_home / "gateway-service").mkdir(parents=True)
    (foreign_home / "gateway-service").mkdir(parents=True)
    source_root = active_home / "hermes-agent"
    source_root.mkdir()

    # Foreign-home Startup .lnk chains to foreign_home/gateway-service/*.launcher.json.
    foreign_spec = launcher_spec_path(foreign_home / "gateway-service" / "Hermes_Gateway_deadbeef.cmd")
    foreign_spec.write_text(
        json.dumps({
            "version": 1,
            "hermes_home": str(foreign_home),
            "working_dir": str(foreign_home),
            "env": {"HERMES_HOME": str(foreign_home), "HERMES_SUPERVISED_CHILD": "1"},
            "pythonpath": [],
            "argv": [f"{source_root}/.venv/Scripts/python.exe", "-m", "hermes_cli.main", "gateway", "run"],
        }),
        encoding="utf-8",
    )
    (startup_dir / "Hermes_Gateway_deadbeef.lnk").write_bytes(
        _lnk(f"{source_root}/.venv/Scripts/pythonw.exe", f'--startup "{foreign_spec}"')
    )

    # Active-home Startup .lnk chains to active_home/gateway-service/*.launcher.json.
    own_spec = launcher_spec_path(active_home / "gateway-service" / "Hermes_Gateway.cmd")
    own_spec.write_text(
        json.dumps({
            "version": 1,
            "hermes_home": str(active_home),
            "working_dir": str(active_home),
            "env": {"HERMES_HOME": str(active_home), "HERMES_SUPERVISED_CHILD": "1"},
            "pythonpath": [],
            "argv": [f"{source_root}/.venv/Scripts/python.exe", "-m", "hermes_cli.main", "gateway", "run"],
        }),
        encoding="utf-8",
    )
    (startup_dir / "Hermes_Gateway.lnk").write_bytes(
        _lnk(f"{source_root}/.venv/Scripts/pythonw.exe", f'--startup "{own_spec}"')
    )

    owned, has_foreign = services_mod.discover_source_services_with_foreign(
        source_root, active_home, platform="win32"
    )
    assert has_foreign is True
    assert any(svc.kind == "windows_startup" and svc.identifier == "Hermes_Gateway" for svc in owned)


def test_dangling_source_service_blocks_on_live_work_until_force_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.bundle_migration import inspect_source_install

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"  # Deleted on disk while gateway still runs.

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=\"HERMES_HOME={hermes_home}\"\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "hermes_cli.gateway_runtime_discovery.query_identify",
        lambda _h, timeout=1.5: {"pid": 77123},
    )
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._process_argv",
        lambda _pid, _plat: [str(missing_checkout / "venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
    )
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.inspect.collect_live_work_units",
        lambda _h, profiles=None: ["telegram: active turn"] if (profiles is None or "default" in profiles) else [],
    )
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])
    monkeypatch.setattr(
        "hermes_cli.dashboard_procs._hermes_home_for_pid",
        lambda _pid, require_launch_identity=False: str(hermes_home),
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp.found is False
    assert insp.running_gateway_pids == (77123,)
    assert insp.live_work_units == ("telegram: active turn",)

    events: list[str] = []

    def _remove_unit(svc, _plat, _w) -> bool:
        events.append(f"remove:{svc.identifier}")
        if svc.path:
            Path(svc.path).unlink(missing_ok=True)
        return True

    def _reregister(prof, _s, _h) -> bool:
        events.append(f"reregister:{prof}")
        return True

    # Without force_stop, active live work MUST block before removing the leftover service.
    blocked = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        force_stop=False,
        platform="linux",
        remove_service_fn=_remove_unit,
        reregister_service_fn=_reregister,
    )
    assert blocked.ok is False
    assert blocked.status == "live_work_blocked"
    assert blocked.live_work_units == ("telegram: active turn",)
    assert events == []
    assert stale_unit.exists()

    # A1: If stopping the surviving PID fails, cleanup MUST fail WITHOUT removing the unit or re-registering.
    stop_failed = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        force_stop=True,
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: (events.append(f"stop_fail:{pids}") or []),
        remove_service_fn=_remove_unit,
        reregister_service_fn=_reregister,
    )
    assert stop_failed.ok is False
    assert stop_failed.status == "failed"
    assert events == ["stop_fail:(77123,)"]
    assert stale_unit.exists()

    # A1: With force_stop=True and successful stop, surviving gateway PID is stopped BEFORE unit removal.
    events.clear()
    forced = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        force_stop=True,
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: (events.append(f"stop:{pids}") or list(pids)),
        remove_service_fn=_remove_unit,
        reregister_service_fn=_reregister,
    )
    assert forced.ok is True
    assert forced.status == "cleaned_dangling_shims"
    assert events == ["stop:(77123,)", "remove:hermes-gateway", "reregister:default"]
    assert forced.stopped_pids == (77123,)
    assert not stale_unit.exists()


# Simulates a Linux host end to end (systemd units, /proc fallback, POSIX-absolute PID homes), so
# the host's tmp paths must be POSIX: on Windows `C:\...` is never a Linux-absolute HERMES_HOME.
@pytest.mark.platforms("linux", "macos")
def test_dangling_gateway_scoping_socket_fallback_pid_reuse_and_default_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.bundle_migration import inspect_source_install
    from hermes_cli.bundle_migration.launchers import find_surviving_dangling_gateway_pids
    from hermes_cli.gateway_runtime_discovery import DiscoveryError
    from tests.hermes_cli.bundle_migration_test_support import _init_source_repo

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"

    # Seed a live named profile "work" with its OWN independent gateway (must NOT be touched by default's dangling unit).
    work_home = hermes_home / "profiles" / "work"
    work_home.mkdir(parents=True)
    (work_home / "config.yaml").write_text("model: test\n", encoding="utf-8")

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=\"HERMES_HOME={hermes_home}\"\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    # A3: Default profile has NO live gateway; work profile has an unrelated non-bundled gateway + active work.
    #     Dangling default unit MUST NOT include work's PID or work's live_work_units.
    other_checkout = tmp_path / "other-checkout"
    other_checkout.mkdir()

    def _identify(home: Path, timeout: float = 1.5):
        if home.resolve() == work_home.resolve():
            return {"pid": 88002}
        raise DiscoveryError("socket unavailable")

    def _argv(pid: int, _plat: str):
        if pid == 88002:
            return [str(other_checkout / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"]
        if pid == 88001:
            return [str(missing_checkout / "venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"]
        if pid == 88099:
            return ["/usr/bin/sleep", "60"]
        return []

    monkeypatch.setattr("hermes_cli.gateway_runtime_discovery.query_identify", _identify)
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_argv", _argv)
    monkeypatch.setattr("hermes_cli.bundle_migration.service_handoff._process_argv", _argv)
    monkeypatch.setattr(
        "hermes_cli.gateway_lifecycle_guards.live_work",
        lambda h: {"active_agents": 1} if h.resolve() == work_home.resolve() else {},
    )
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [88002])
    monkeypatch.setattr(
        "hermes_cli.dashboard_procs._hermes_home_for_pid",
        lambda pid, require_launch_identity=False: str(work_home) if pid == 88002 else str(hermes_home),
    )

    insp_scoped = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp_scoped.running_gateway_pids == ()
    assert insp_scoped.live_work_units == ()
    # A11: internal source_root must never leak into serialized SourceServiceRef JSON.
    assert "source_root" not in insp_scoped.services[0].to_dict()

    # A3: Never pool missing roots across homes — a gateway in default running from work's missing root
    #     must NOT match at discovery OR at stop time when argv was unreadable during discovery.
    work_missing = tmp_path / "work-missing-checkout"
    work_unit = unit_dir / "hermes-gateway-work.service"
    work_unit.write_text(
        f"[Service]\nEnvironment=\"HERMES_HOME={work_home}\"\nExecStart={work_missing}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )
    cross_services = (
        insp_scoped.services[0],
        SourceServiceRef(
            kind="systemd_user",
            profile="work",
            identifier="hermes-gateway-work",
            path=str(work_unit),
            hermes_home=str(work_home),
            source_root=str(work_missing),
        ),
    )
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._process_argv",
        lambda pid, plat: (
            [str(work_missing / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"]
            if pid == 88003
            else _argv(pid, plat)
        ),
    )
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [88003])
    assert (
        find_surviving_dangling_gateway_pids(
            hermes_home,
            dangling_services=cross_services,
            running_bundle_root=bundle_root,
            platform="linux",
        )
        == []
    )
    # A3 stop-time proof: home A's PID has unreadable argv at discovery, then at stop time argv becomes
    # readable and matches ONLY home B's missing root -> must NOT be signaled!
    from hermes_cli.bundle_migration.launchers import find_surviving_dangling_gateway_targets

    monkeypatch.setattr(
        "hermes_cli.gateway_runtime_discovery.query_identify",
        lambda h, timeout=1.5: {"pid": 88004} if h.resolve() == hermes_home.resolve() else (_ for _ in ()).throw(DiscoveryError("no")),
    )
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_argv", lambda _pid, _plat: [])
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_cmdline", lambda _pid, _plat: "")
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])
    targets_unreadable = find_surviving_dangling_gateway_targets(
        hermes_home,
        dangling_services=cross_services,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert targets_unreadable == {88004: (missing_checkout,)}
    sig_cross: list[int] = []
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: pid == 88004)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda _pid: 1000.0)
    monkeypatch.setattr("gateway.status.terminate_pid", lambda pid, expected_start_time=None: sig_cross.append(pid))
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.service_handoff._process_argv",
        lambda pid, _plat: (
            [str(work_missing / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"]
            if pid == 88004
            else []
        ),
    )
    stopped_cross = handoff_mod._stop_source_gateway_pids(
        (88004,),
        hermes_home,
        [],
        source_root=None,
        allowed_roots_by_pid=targets_unreadable,
        expected_start_times={88004: 1000.0},
        platform="linux",
    )
    assert stopped_cross == [88004]
    assert sig_cross == []
    work_unit.unlink(missing_ok=True)
    monkeypatch.setattr("hermes_cli.gateway_runtime_discovery.query_identify", _identify)
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_argv", _argv)
    monkeypatch.setattr("hermes_cli.bundle_migration.service_handoff._process_argv", _argv)

    # A4: Even when identify socket fails, find_gateway_pids fallback finds the surviving source gateway
    #     attributed to the dangling unit's home & missing checkout.
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [88001, 88002])
    assert find_surviving_dangling_gateway_pids(
        hermes_home,
        dangling_services=insp_scoped.services,
        running_bundle_root=bundle_root,
        platform="linux",
    ) == [88001]

    # A2 + A4 + A12: With socket unavailable AND find_gateway_pids returning [], a bare legacy integer
    #                gateway.pid pointing to a LIVE non-gateway process using the missing checkout's Python
    #                MUST be rejected, whereas a real JSON gateway.pid record verified via
    #                gateway.status.live_gateway_pid_for_home finds PID 88001.
    import json
    import gateway.status as gw_status

    non_gw_checkout_argv = [str(missing_checkout / "venv" / "bin" / "python"), "-c", "import time; time.sleep(60)"]
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._process_argv",
        lambda pid, plat: non_gw_checkout_argv if pid == 88099 else _argv(pid, plat),
    )
    monkeypatch.setattr(gw_status, "is_gateway_runtime_lock_active", lambda _p=None: True)
    monkeypatch.setattr(gw_status, "_pid_exists", lambda pid: pid in {88001, 88099})
    monkeypatch.setattr(gw_status, "get_process_start_time", lambda pid: 1000.0 if pid in {88001, 88099} else None)
    monkeypatch.setattr(gw_status, "_get_process_start_time", lambda pid: 1000.0 if pid in {88001, 88099} else None)
    monkeypatch.setattr(
        gw_status,
        "_read_process_cmdline",
        lambda pid: " ".join(non_gw_checkout_argv if pid == 88099 else _argv(pid, "linux")),
    )
    monkeypatch.setattr(gw_status, "_process_is_stopped", lambda _pid: False)
    (hermes_home / "gateway.pid").write_text("88099\n", encoding="utf-8")
    gw_status._clear_running_pid_cache()
    assert (
        find_surviving_dangling_gateway_pids(
            hermes_home,
            dangling_services=insp_scoped.services,
            running_bundle_root=bundle_root,
            platform="linux",
        )
        == []
    )
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_argv", _argv)
    (hermes_home / "gateway.pid").write_text(
        json.dumps(
            {
                "pid": 88001,
                "start_time": 1000.0,
                "kind": gw_status._GATEWAY_KIND,
                "argv": _argv(88001, "linux"),
                "hermes_home": str(hermes_home.resolve()),
            }
        ),
        encoding="utf-8",
    )
    gw_status._clear_running_pid_cache()
    assert find_surviving_dangling_gateway_pids(
        hermes_home,
        dangling_services=insp_scoped.services,
        running_bundle_root=bundle_root,
        platform="linux",
    ) == [88001]
    (hermes_home / "gateway.pid").unlink(missing_ok=True)
    gw_status._clear_running_pid_cache()

    # A2: PID reuse safety when stopping dangling gateway (source_root=None):
    #     if PID 88001 was recycled to a different process (different start_time or unrelated argv),
    #     _stop_source_gateway_pids MUST NOT signal it!
    terminated: list[int] = []
    monkeypatch.setattr("gateway.status._pid_exists", lambda _pid: True)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: 2000.0 if pid == 88001 else 1000.0)
    monkeypatch.setattr(
        "gateway.status.terminate_pid",
        lambda pid, expected_start_time=None: terminated.append(pid),
    )
    warnings: list[str] = []
    stopped = handoff_mod._stop_source_gateway_pids(
        (88001,),
        hermes_home,
        warnings,
        source_root=None,
        allowed_source_roots=(missing_checkout,),
        expected_start_times={88001: 1000.0},
        platform="linux",
    )
    assert stopped == [88001]
    assert terminated == []

    # A2 fail-closed: with neither allowed_source_roots nor expected_start_times, refuse to signal.
    warnings2: list[str] = []
    stopped_unverified = handoff_mod._stop_source_gateway_pids(
        (88099,),
        hermes_home,
        warnings2,
        source_root=None,
        platform="linux",
    )
    assert stopped_unverified == []
    assert terminated == []

    # A5: When HERMES_PROFILE=work is active and hermes_home=None, migrate_from_source must resolve
    #     the same default root (~/.hermes) as inspect_source_install(None), not ~/.hermes/profiles/work.
    stale_unit.unlink(missing_ok=True)
    _init_source_repo(missing_checkout)
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])
    monkeypatch.setattr("hermes_cli.gateway_lifecycle_guards.live_work", lambda _h: {})
    monkeypatch.setenv("HERMES_PROFILE", "work")
    monkeypatch.setenv("HERMES_HOME", str(work_home))
    insp_default = inspect_source_install(None, running_bundle_root=bundle_root, platform="linux")
    assert insp_default.found is True
    assert Path(insp_default.hermes_home).resolve() == hermes_home.resolve()
    res_default = migrate_from_source(
        hermes_home=None,
        delete_checkout=True,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert res_default.ok is True
    assert res_default.status == "migrated"
    assert res_default.deleted_checkout is True
    assert not missing_checkout.exists()


def test_bundle_migration_lock_serializes_concurrent_pending_writes_and_migrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from hermes_cli.bundle_migration.pending_state import (
        bundle_migration_lock,
        clear_pending_reregister_service,
        record_pending_reregister_service,
    )

    _fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)

    # 1. Concurrent record_pending_reregister_service calls from multiple threads must never drop entries.
    profiles = [f"prof{i}" for i in range(8)]
    start_barrier = threading.Barrier(len(profiles))
    errors: list[Exception] = []

    def _worker(prof: str) -> None:
        try:
            start_barrier.wait(timeout=5.0)
            ok, _ = record_pending_reregister_service(hermes_home, (prof, False))
            assert ok is True
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(p,)) for p in profiles]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert errors == []
    loaded = {ref.profile for ref in load_pending_reregister_services(hermes_home)}
    assert loaded == set(profiles)
    for p in profiles:
        assert clear_pending_reregister_service(hermes_home, (p, False)) is True
    assert load_pending_reregister_services(hermes_home) == []

    # 2. Holding bundle_migration_lock serializes a second thread's migrate_from_source until released,
    #    and same-thread nested acquisition is re-entrant.
    held = threading.Event()
    release = threading.Event()
    second_done = threading.Event()
    order: list[str] = []

    def _holder() -> None:
        with bundle_migration_lock(hermes_home):
            # Re-entrant acquisition on same thread must not deadlock.
            with bundle_migration_lock(hermes_home):
                order.append("holder_acquired")
                held.set()
                assert release.wait(timeout=5.0)
                order.append("holder_releasing")

    def _second_migration() -> None:
        assert held.wait(timeout=5.0)
        res = migrate_from_source(
            hermes_home=hermes_home,
            running_bundle_root=bundle_root,
            platform="linux",
        )
        assert res.ok is True
        order.append("second_finished")
        second_done.set()

    t1 = threading.Thread(target=_holder)
    t2 = threading.Thread(target=_second_migration)
    t1.start()
    t2.start()
    assert held.wait(timeout=5.0)
    # Wait briefly via Event (not sleep) to ensure t2 cannot complete while t1 holds the lock.
    assert not second_done.wait(timeout=0.05)
    release.set()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert order == ["holder_acquired", "holder_releasing", "second_finished"]

    # 3. Lock contention timeout surfaces cleanly as status="failed" rather than raising.
    import hermes_cli.bundle_migration.cleanup as cleanup_mod
    from contextlib import contextmanager

    @contextmanager
    def _busy_lock(_home: Path, **_kw):
        raise TimeoutError("busy")
        yield

    monkeypatch.setattr(cleanup_mod, "bundle_migration_lock", _busy_lock)
    res_busy = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert res_busy.ok is False
    assert res_busy.status == "failed"
    assert "already in progress" in (res_busy.error or "")


@pytest.mark.platforms("linux")
def test_unremovable_systemd_system_service_refuses_before_stopping_live_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from tests.hermes_cli.bundle_migration_test_support import _init_source_repo

    _fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"
    sys_unit_path = tmp_path / "etc-systemd-system" / "hermes-gateway.service"
    sys_unit_path.parent.mkdir(parents=True)
    sys_unit_path.write_text("[Service]\nExecStart=/tmp/missing\n", encoding="utf-8")

    sys_service = SourceServiceRef(
        kind="systemd_system",
        profile="default",
        identifier="hermes-gateway",
        path=str(sys_unit_path),
        hermes_home=str(hermes_home),
        source_root=str(missing_checkout),
    )

    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.inspect.discover_dangling_source_services",
        lambda _h, platform=None: [sys_service],
    )
    monkeypatch.setattr(
        "hermes_cli.gateway_runtime_discovery.query_identify",
        lambda _h, timeout=1.5: {"pid": 77555},
    )
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._process_argv",
        lambda _pid, _plat: [str(missing_checkout / "venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
    )
    monkeypatch.setattr(
        "hermes_cli.dashboard_procs._hermes_home_for_pid",
        lambda _pid, require_launch_identity=False: str(hermes_home),
    )
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])
    monkeypatch.setattr("hermes_cli.gateway_lifecycle_guards.live_work", lambda _h: {})

    stop_called: list[tuple[int, ...]] = []

    # 1. Dangling systemd_system service + live user-owned gateway: MUST refuse BEFORE calling stop_pids_fn.
    res_dangling = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        force_stop=True,
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: (stop_called.append(pids) or list(pids)),
    )
    assert res_dangling.ok is False
    assert res_dangling.status == "failed"
    assert stop_called == []
    assert sys_unit_path.exists()

    # 2. Sibling full-checkout path: live checkout + systemd_system service + running gateway PID:
    #    MUST refuse BEFORE stopping the gateway or deleting the checkout.
    _init_source_repo(missing_checkout)
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.inspect.discover_source_services_with_foreign",
        lambda _sr, _hh, platform=None: ([sys_service], False),
    )
    res_full = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        force_stop=True,
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: (stop_called.append(pids) or list(pids)),
    )
    assert res_full.ok is False
    assert res_full.status == "refused"
    assert stop_called == []
    assert sys_unit_path.exists()
    assert missing_checkout.exists()

    # 3. A3 + A4: Even as root (euid == 0), a read-only unit directory MUST refuse BEFORE stopping live gateways
    #    for both systemd_system and systemd_user units; delegate all other os.access calls to real os.access so
    #    git discovery stays intact and verify the refusal cites the exact unremovable service.
    real_access = os.access
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    user_unit_path = tmp_path / "ro-user-units" / "hermes-gateway.service"
    user_unit_path.parent.mkdir(parents=True)
    user_unit_path.write_text("[Service]\nExecStart=/tmp/missing\n", encoding="utf-8")
    user_service = SourceServiceRef(
        kind="systemd_user",
        profile="default",
        identifier="hermes-gateway",
        path=str(user_unit_path),
        hermes_home=str(hermes_home),
        source_root=str(missing_checkout),
    )
    for ro_svc, ro_parent in ((sys_service, sys_unit_path.parent), (user_service, user_unit_path.parent)):
        ro_parent_resolved = ro_parent.resolve()

        def _scoped_access(p, mode, _ro=ro_parent_resolved):
            if mode == os.W_OK and Path(p).resolve() == _ro:
                return False
            return real_access(p, mode)

        monkeypatch.setattr(os, "access", _scoped_access)
        monkeypatch.setattr(
            "hermes_cli.bundle_migration.inspect.discover_source_services_with_foreign",
            lambda _sr, _hh, platform=None, _s=ro_svc: ([_s], False),
        )
        res_ro = migrate_from_source(
            hermes_home=hermes_home,
            running_bundle_root=bundle_root,
            delete_checkout=True,
            force_stop=True,
            platform="linux",
            stop_pids_fn=lambda pids, _h, _w: (stop_called.append(pids) or list(pids)),
        )
        assert res_ro.ok is False
        assert res_ro.status == "refused"
        assert f"{ro_svc.kind}:{ro_svc.identifier}" in (res_ro.error or "")
        assert any("read-only or unwritable directory" in w for w in res_ro.warnings)
        assert stop_called == []


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("older_release", [False, True], ids=["current_unit", "older_release_unit"])
@pytest.mark.parametrize("folder", ["100%", "100%%", 'my "work"', "back\\slash", "a$b $$c", "plain folder"])
def test_generated_unit_is_found_by_its_checkout_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, older_release: bool,
) -> None:
    """The unit names the checkout in systemd's quoting; discovery compares it with the real path."""
    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    root = tmp_path / folder / "hermes-agent"
    (root / "node_modules" / ".bin").mkdir(parents=True)
    monkeypatch.setattr(gateway, "PROJECT_ROOT", root)
    monkeypatch.setattr(gateway, "get_python_path", lambda: str(root / "venv" / "bin" / "python"))
    text = gateway.generate_systemd_unit()
    bin_dir = f"{root}/node_modules/.bin"
    assert bin_dir in unit_text_environment(text)[0]["PATH"]
    if older_release:  # it wrote PATH as it is and quoted only the commands
        text = "".join(
            f'Environment="PATH={bin_dir}:/usr/bin"\n' if line.startswith('Environment="PATH=') else line
            for line in text.splitlines(keepends=True)
        )
    unit = fake_home / ".config" / "systemd" / "user" / "hermes-gateway.service"
    unit.parent.mkdir(parents=True)
    unit.write_text(text, encoding="utf-8")

    found = services_mod.discover_source_services(root, home, platform="linux")
    assert [(service.path, service.hermes_home) for service in found] == [(str(unit), str(home))]
    assert services_mod.discover_source_services(tmp_path / "other" / "hermes-agent", home, platform="linux") == []
    assert services_mod.discover_dangling_source_services(home, platform="linux") == []

    shutil.rmtree(root)
    removed = services_mod.discover_dangling_source_services(home, platform="linux")
    assert [(service.path, service.source_root) for service in removed] == [(str(unit), str(root))]
