"""Behavior tests for bundled desktop source-to-bundle migration (HACORE-860): service handoff and WAL retries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli.bundle_migration import inspect_source_install, migrate_from_source
from tests.hermes_cli.bundle_migration_test_support import (
    _fake_bundle_root,
    _init_source_repo,
    _seed_hermes_home,
)


def test_failed_service_removal_or_reregister_preserves_checkout_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    unit_file = unit_dir / "hermes-gateway.service"
    unit_file.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={source_root}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    # 1. Service removal fails -> checkout MUST be preserved.
    res_rm_fail = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
        remove_service_fn=lambda _svc, _plat, _w: False,
    )
    assert res_rm_fail.ok is False
    assert res_rm_fail.status == "refused"
    assert res_rm_fail.deleted_checkout is False
    assert source_root.exists()

    # 2. Replacement service re-registration fails -> checkout MUST still be preserved.
    res_rereg_fail = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
        remove_service_fn=lambda _svc, _plat, _w: True,
        reregister_service_fn=lambda _prof, _sys, _h: False,
    )
    assert res_rereg_fail.ok is False
    assert res_rereg_fail.status == "refused"
    assert res_rereg_fail.deleted_checkout is False
    assert source_root.exists()



def test_foreign_hermes_home_service_is_not_stopped_and_blocks_checkout_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    other_home = tmp_path / "other-hermes-home"
    other_home.mkdir()
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    foreign_unit = unit_dir / "hermes-gateway-other.service"
    foreign_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={other_home}\nExecStart={source_root}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )
    own_unit = unit_dir / "hermes-gateway.service"
    own_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={source_root}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert [s.identifier for s in insp.services] == ["hermes-gateway"]
    assert insp.can_delete_checkout is False
    assert insp.git is not None
    assert "foreign_home_service" in insp.git.keep_reasons



def test_dangling_source_service_detected_and_cleaned_after_checkout_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp.found is False
    assert [s.identifier for s in insp.services] == ["hermes-gateway"]

    removed: list[str] = []
    reregistered: list[str] = []
    res = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=lambda svc, _plat, _w: (removed.append(svc.identifier) or True),
        reregister_service_fn=lambda prof, _sys, _h: (reregistered.append(prof) or True),
    )
    assert res.ok is True
    assert res.status == "cleaned_dangling_shims"
    assert removed == ["hermes-gateway"]
    assert reregistered == ["default"]



def test_custom_home_hashed_unit_name_maps_to_default_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    hashed_unit = unit_dir / "hermes-gateway-a1b2c3d4.service"
    hashed_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={source_root}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert len(insp.services) == 1
    assert insp.services[0].profile == "default"



def test_macos_launchd_osascript_jxa_wrapper_is_discovered_and_respects_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plistlib
    import shutil
    from hermes_cli.gateway_launchd import launchd_program_arguments

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    agents_dir = fake_home / "Library" / "LaunchAgents"
    agents_dir.mkdir(parents=True)

    # 1. Real macOS LaunchAgent generated by launchd_program_arguments (osascript JXA $.system wrapper)
    own_args = launchd_program_arguments(
        [str(source_root / "venv" / "bin" / "python"), "-m", "gateway.run", "--external-supervisor"],
        hermes_home / "logs" / "gateway.log",
        hermes_home / "logs" / "gateway.error.log",
    )
    (agents_dir / "ai.hermes.gateway.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway",
                "ProgramArguments": own_args,
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )

    # 2. Live sibling checkout with space MUST NOT falsely match source_root (or dangling check)
    sibling_root = Path(f"{source_root} dev")
    sibling_root.mkdir()
    sibling_args = launchd_program_arguments(
        [str(sibling_root / "venv" / "bin" / "python"), "-m", "gateway.run"],
        hermes_home / "logs" / "dev.log",
        hermes_home / "logs" / "dev.err",
    )
    (agents_dir / "ai.hermes.gateway.dev.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway.dev",
                "ProgramArguments": sibling_args,
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )

    # 3. Bundled LaunchAgent MUST NOT be treated as a source service
    bundled_args = launchd_program_arguments(
        [str(bundle_root / "venv" / "bin" / "python"), "-m", "gateway.run"],
        hermes_home / "logs" / "bundled.log",
        hermes_home / "logs" / "bundled.err",
    )
    (agents_dir / "ai.hermes.gateway.bundled.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway.bundled",
                "ProgramArguments": bundled_args,
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="darwin")
    assert [s.identifier for s in insp.services] == ["ai.hermes.gateway"]

    # 4. Dangling checkout (removed source_root) MUST still discover the JXA-wrapped LaunchAgent
    shutil.rmtree(source_root)
    insp_dangling = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="darwin")
    assert [s.identifier for s in insp_dangling.services] == ["ai.hermes.gateway"]



def test_dangling_service_cleanup_failure_is_not_marked_complete_and_retries_reregistration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    # 1. Service removal fails -> MUST return ok=False (not cleaned_dangling_shims).
    res_rm_fail = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=lambda _svc, _plat, _w: False,
    )
    assert res_rm_fail.ok is False
    assert res_rm_fail.status == "failed"
    assert res_rm_fail.error

    # 2. Removal succeeds (unit deleted!), then bundled re-registration fails -> MUST return ok=False
    #    AND retain pending re-registration state for the next launch!
    def _delete_unit(svc, _plat, _w) -> bool:
        if svc.path:
            Path(svc.path).unlink(missing_ok=True)
        return True

    res_rereg_fail = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=_delete_unit,
        reregister_service_fn=lambda _prof, _sys, _h: False,
    )
    assert res_rereg_fail.ok is False
    assert res_rereg_fail.status == "failed"
    assert not stale_unit.exists()

    # Next launch MUST still detect pending service registration even though the old unit is gone!
    insp_retry = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert len(insp_retry.services) == 1
    assert insp_retry.services[0].kind == "pending_reregister"
    assert insp_retry.services[0].profile == "default"

    # Retrying with working re-registration succeeds and clears the pending marker!
    rereg_calls: list[tuple[str, bool]] = []
    res_retry = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        reregister_service_fn=lambda prof, is_sys, _h: (rereg_calls.append((prof, is_sys)) or True),
    )
    assert res_retry.ok is True
    assert res_retry.status == "cleaned_dangling_shims"
    assert rereg_calls == [("default", False)]

    insp_done = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp_done.services == ()



def test_write_ahead_pending_reregister_persists_before_removal_and_aborts_on_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.bundle_migration.service_handoff as handoff_mod
    from hermes_cli.bundle_migration.pending_state import pending_reregister_path

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    # 1. If write-ahead persistence fails, removal MUST be aborted so the old unit stays intact.
    removed_called = False
    orig_record = handoff_mod.record_pending_reregister_service
    monkeypatch.setattr(handoff_mod, "record_pending_reregister_service", lambda _h, _e: (False, False))

    def _should_not_run(_svc, _plat, _w) -> bool:
        nonlocal removed_called
        removed_called = True
        return True

    res_abort = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=_should_not_run,
    )
    assert res_abort.ok is False
    assert removed_called is False
    assert stale_unit.exists()

    # 2. With normal persistence restored, the pending marker MUST already exist BEFORE removal runs.
    monkeypatch.setattr(handoff_mod, "record_pending_reregister_service", orig_record)

    saw_wal_before_delete = False

    def _delete_and_check_wal(svc, _plat, _w) -> bool:
        nonlocal saw_wal_before_delete
        saw_wal_before_delete = pending_reregister_path(hermes_home).is_file()
        if svc.path:
            Path(svc.path).unlink(missing_ok=True)
        return True

    res_ok = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=_delete_and_check_wal,
        reregister_service_fn=lambda _p, _s, _h: True,
    )
    assert res_ok.ok is True
    assert saw_wal_before_delete is True
    assert not pending_reregister_path(hermes_home).exists()

    # 3. If a Windows Scheduled Task is unreadable/foreign before delete, pre-delete refusal rolls back fresh WAL
    #    even when a follow-up existence query is inconclusive (None); post-delete inconclusive retains WAL (A3).
    win_vbs = hermes_home / "gateway-service" / "Hermes_Gateway.vbs"
    win_vbs.parent.mkdir(parents=True, exist_ok=True)
    win_vbs.write_bytes(f'env.Item("HERMES_HOME") = "{hermes_home}"\r\n'.encode("utf-16"))
    win_ref = handoff_mod.SourceServiceRef(
        kind="windows_task",
        profile="default",
        identifier="Hermes_Gateway",
        path=str(win_vbs),
        hermes_home=str(hermes_home),
    )
    monkeypatch.setattr(
        handoff_mod,
        "check_windows_task_ownership",
        lambda _name, _h: (Path("schtasks:Hermes_Gateway"), Path("<unreadable>")),
    )
    monkeypatch.setattr(handoff_mod, "_windows_task_exists", lambda _name: None)
    warnings_win: list[str] = []
    removed_win, to_rereg_win = handoff_mod._remove_source_services(
        (win_ref,),
        home=hermes_home,
        platform="win32",
        re_register_service=True,
        remove_service_fn=None,
        warnings=warnings_win,
    )
    assert removed_win == []
    assert to_rereg_win == []
    assert win_vbs.exists()
    assert not pending_reregister_path(hermes_home).exists()

    # 4. If deletion WAS attempted and failed with an inconclusive existence query (None), retain WAL (A3).
    import subprocess as _subproc

    monkeypatch.setattr(handoff_mod, "check_windows_task_ownership", lambda _name, _h: None)
    monkeypatch.setattr(
        handoff_mod.subprocess,
        "run",
        lambda cmd, **_kw: _subproc.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Access is denied."),
    )
    removed_win2, to_rereg_win2 = handoff_mod._remove_source_services(
        (win_ref,),
        home=hermes_home,
        platform="win32",
        re_register_service=True,
        remove_service_fn=None,
        warnings=[],
    )
    assert removed_win2 == []
    assert to_rereg_win2 == []
    assert pending_reregister_path(hermes_home).exists()
    pending_reregister_path(hermes_home).unlink()

    # 5. If `schtasks /End` itself times out before `/Delete` is ever invoked, roll back fresh WAL even
    #    when existence probe is inconclusive (A8).
    def _timeout_on_end(cmd, **_kw):
        if "/End" in cmd:
            raise _subproc.TimeoutExpired(cmd, 30.0)
        raise AssertionError("/Delete must not run after /End timed out")

    monkeypatch.setattr(handoff_mod.subprocess, "run", _timeout_on_end)
    removed_win3, to_rereg_win3 = handoff_mod._remove_source_services(
        (win_ref,),
        home=hermes_home,
        platform="win32",
        re_register_service=True,
        remove_service_fn=None,
        warnings=[],
    )
    assert removed_win3 == []
    assert to_rereg_win3 == []
    assert not pending_reregister_path(hermes_home).exists()



@pytest.mark.platforms("linux")
def test_non_root_systemd_system_refusal_rolls_back_fresh_wal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.bundle_migration.service_handoff as handoff_mod
    from hermes_cli.bundle_migration.pending_state import pending_reregister_path

    _fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    sys_unit = tmp_path / "hermes-gateway-system.service"
    sys_unit.write_text(f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\n", encoding="utf-8")
    sys_ref = handoff_mod.SourceServiceRef(
        kind="systemd_system",
        profile="default",
        identifier="hermes-gateway",
        path=str(sys_unit),
        hermes_home=str(hermes_home),
    )
    monkeypatch.setattr(handoff_mod.os, "geteuid", lambda: 1000)
    warnings_sys: list[str] = []
    removed_sys, to_rereg_sys = handoff_mod._remove_source_services(
        (sys_ref,),
        home=hermes_home,
        platform="linux",
        re_register_service=True,
        remove_service_fn=None,
        warnings=warnings_sys,
    )
    assert removed_sys == []
    assert to_rereg_sys == []
    assert sys_unit.exists()
    assert not pending_reregister_path(hermes_home).exists()



def test_windows_service_removal_fails_honestly_and_retains_launcher_on_task_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import hermes_cli.bundle_migration.service_handoff as handoff_mod
    from hermes_cli.bundle_migration.models import SourceServiceRef

    launcher = tmp_path / "Hermes_Gateway.vbs"
    launcher.write_text("WScript.Quit 0\n", encoding="utf-8")
    svc = SourceServiceRef(kind="windows_task", profile="default", identifier="Hermes_Gateway", path=str(launcher))

    # 1. Task deletion fails AND task still exists -> returns False, keeps launcher for rediscovery.
    def _fake_run_still_exists(cmd, **_kw):
        if "/Delete" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Access is denied.")
        if "/Query" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="Hermes_Gateway", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(handoff_mod.subprocess, "run", _fake_run_still_exists)
    warnings: list[str] = []
    assert handoff_mod._remove_windows_service(svc, warnings) is False
    assert launcher.exists()
    assert any("Access is denied" in w for w in warnings)

    # 2. Task deletion returns non-zero ONLY because task is already absent -> deletes launcher and returns True.
    def _fake_run_already_absent(cmd, **_kw):
        if "/Delete" in cmd or "/Query" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: The system cannot find the file.")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(handoff_mod.subprocess, "run", _fake_run_already_absent)
    warnings2: list[str] = []
    assert handoff_mod._remove_windows_service(svc, warnings2) is True
    assert not launcher.exists()

    # 3. Startup launcher unlink failure -> returns False.
    startup_script = tmp_path / "Hermes_Gateway_Startup.vbs"
    startup_script.write_text("WScript.Quit 0\n", encoding="utf-8")
    startup_svc = SourceServiceRef(
        kind="windows_startup", profile="default", identifier="Hermes_Gateway_Startup", path=str(startup_script)
    )
    orig_unlink = Path.unlink

    def _fail_unlink(self: Path, *args, **kwargs):
        if self == startup_script:
            raise PermissionError("locked")
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    warnings3: list[str] = []
    assert handoff_mod._remove_windows_service(startup_svc, warnings3) is False



def test_launchd_dashboard_does_not_suppress_pending_gateway_and_sh_c_forwards_positional_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plistlib
    from hermes_cli.bundle_migration.pending_state import save_pending_reregister_services

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    spaced_checkout = tmp_path / "my hermes checkout"
    _init_source_repo(spaced_checkout)

    agents_dir = fake_home / "Library" / "LaunchAgents"
    agents_dir.mkdir(parents=True)

    # 1. `/bin/sh -c 'exec "$@"' sh <spaced checkout>/venv/bin/python ...` MUST resolve positional argv (A4).
    (agents_dir / "ai.hermes.gateway.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway",
                "ProgramArguments": [
                    "/bin/sh",
                    "-c",
                    'exec "$@"',
                    "sh",
                    str(spaced_checkout / "venv" / "bin" / "python"),
                    "-m",
                    "gateway.run",
                ],
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )
    insp_sh = inspect_source_install(
        hermes_home, explicit_source_root=spaced_checkout, running_bundle_root=bundle_root, platform="darwin"
    )
    assert [s.identifier for s in insp_sh.services] == ["ai.hermes.gateway"]

    # 2. A remaining launchd_dashboard MUST NOT suppress a pending gateway registration for default (A3).
    (agents_dir / "ai.hermes.gateway.plist").unlink()
    missing_checkout = hermes_home / "hermes-agent"
    (agents_dir / "ai.hermes.dashboard.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.dashboard",
                "ProgramArguments": [str(missing_checkout / "venv" / "bin" / "hermes"), "dashboard"],
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )
    assert save_pending_reregister_services(hermes_home, [("default", False)]) is True

    insp_dangling = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="darwin")
    kinds = {s.kind for s in insp_dangling.services}
    assert kinds == {"launchd_dashboard", "pending_reregister"}

    # Also verify live-checkout branch keeps pending_reregister alongside launchd_dashboard!
    _init_source_repo(missing_checkout)
    insp_live = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="darwin")
    assert {s.kind for s in insp_live.services} == {"launchd_dashboard", "pending_reregister"}



def test_astra_r2_partial_removal_retains_wal_query_access_denied_preserves_launcher_sh_quoting_and_clear_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import plistlib
    import subprocess
    import hermes_cli.bundle_migration.service_handoff as handoff_mod
    from hermes_cli.bundle_migration.models import SourceServiceRef
    from hermes_cli.bundle_migration.pending_state import (
        load_pending_reregister_services,
        save_pending_reregister_services,
    )
    from hermes_cli.bundle_migration.services import _extract_launchd_command

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"

    # A1: Partial removal failure MUST retain the WAL pending entry (never roll it back).
    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    stale_unit = unit_dir / "hermes-gateway.service"
    stale_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={missing_checkout}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    def _partial_remove_fail(svc, _plat, _w) -> bool:
        if svc.path:
            Path(svc.path).unlink(missing_ok=True)
        return False

    res_partial = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        platform="linux",
        remove_service_fn=_partial_remove_fail,
    )
    assert res_partial.ok is False
    assert len(load_pending_reregister_services(hermes_home)) == 1

    # A2: When both schtasks /Delete and /Query fail with Access is denied, preserve launcher & return False.
    launcher = tmp_path / "Hermes_Gateway_Denied.vbs"
    launcher.write_text("WScript.Quit 0\n", encoding="utf-8")
    win_svc = SourceServiceRef(
        kind="windows_task", profile="default", identifier="Hermes_Gateway_Denied", path=str(launcher)
    )

    def _fake_access_denied(cmd, **_kw):
        if "/Delete" in cmd or "/Query" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ERROR: Access is denied.")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(handoff_mod.subprocess, "run", _fake_access_denied)
    assert handoff_mod._remove_windows_service(win_svc, []) is False
    assert launcher.exists(), "inconclusive /Query (Access denied) must preserve launcher"

    # A6: Single-quoted '$1' and joined "$*" MUST NOT match checkout path in sh -c wrapper.
    spaced_checkout = tmp_path / "quoted check"
    _init_source_repo(spaced_checkout)
    agents_dir = fake_home / "Library" / "LaunchAgents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "ai.hermes.gateway.literal.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway.literal",
                "ProgramArguments": [
                    "/bin/sh",
                    "-c",
                    "exec '$1'",
                    "sh",
                    str(spaced_checkout / "venv" / "bin" / "python"),
                ],
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )
    (agents_dir / "ai.hermes.gateway.star.plist").write_bytes(
        plistlib.dumps(
            {
                "Label": "ai.hermes.gateway.star",
                "ProgramArguments": [
                    "/bin/sh",
                    "-c",
                    'exec "$*"',
                    "sh",
                    str(spaced_checkout / "venv" / "bin" / "python"),
                    "-m",
                    "gateway.run",
                ],
                "EnvironmentVariables": {"HERMES_HOME": str(hermes_home)},
            }
        )
    )
    insp_quoted = inspect_source_install(
        hermes_home, explicit_source_root=spaced_checkout, running_bundle_root=bundle_root, platform="darwin"
    )
    assert [s.identifier for s in insp_quoted.services if s.kind == "launchd_gateway"] == []
    # Sanity check direct helper preserves literal '$1'
    argv_lit, _ = _extract_launchd_command(["/bin/sh", "-c", "exec '$1'", "sh", "/tmp/x/venv/bin/python"])
    assert argv_lit == ["$1"]

    # A7: Failing to clear the pending marker MUST fail cleanup (both --no-reregister and post-reregister).
    assert save_pending_reregister_services(hermes_home, [("default", False)]) is True
    monkeypatch.setattr(handoff_mod, "clear_pending_reregister_service", lambda _h, _e: False)

    res_clear_fail_no_rereg = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        re_register_service=False,
        platform="linux",
    )
    assert res_clear_fail_no_rereg.ok is False
    assert res_clear_fail_no_rereg.status == "failed"

    res_clear_fail_rereg = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        re_register_service=True,
        platform="linux",
        reregister_service_fn=lambda _p, _s, _h: True,
    )
    assert res_clear_fail_rereg.ok is False
    assert res_clear_fail_rereg.status == "failed"

