"""Behavior tests for bundled desktop source-to-bundle migration (HACORE-860): gateway process discovery and matching."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.bundle_migration import inspect_source_install, migrate_from_source
from tests.hermes_cli.bundle_migration_test_support import (
    _fake_bundle_root,
    _init_source_repo,
    _seed_hermes_home,
)


def test_live_work_blocks_migration_until_force_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    import hermes_cli.bundle_migration.inspect as inspect_mod

    monkeypatch.setattr(inspect_mod, "find_running_source_gateway_pids", lambda *a, **kw: [424242])
    monkeypatch.setattr(inspect_mod, "collect_live_work_units", lambda _home: ["active chat turn in session #1"])

    blocked = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        force_stop=False,
        platform="linux",
    )
    assert blocked.ok is False
    assert blocked.status == "live_work_blocked"
    assert blocked.live_work_units == ("active chat turn in session #1",)
    assert source_root.exists()

    stopped: list[int] = []
    forced = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        force_stop=True,
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: (stopped.extend(pids) or list(pids)),
    )
    assert forced.ok is True
    assert forced.status == "migrated"
    assert stopped == [424242]
    assert not source_root.exists()



def test_already_exited_pid_counts_as_stopped_after_service_stop(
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

    import hermes_cli.bundle_migration.inspect as inspect_mod
    import gateway.status as status_mod

    # Simulate a PID that was alive at inspection time, then exited when systemctl stop ran.
    monkeypatch.setattr(inspect_mod, "find_running_source_gateway_pids", lambda *a, **kw: [999991])
    monkeypatch.setattr(inspect_mod, "collect_live_work_units", lambda _home: [])
    monkeypatch.setattr(status_mod, "_pid_exists", lambda _pid: False)

    res = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
        remove_service_fn=lambda _svc, _plat, _w: True,
        reregister_service_fn=lambda _prof, _sys, _h: True,
    )
    assert res.ok is True
    assert res.status == "migrated"
    assert res.stopped_pids == (999991,)
    assert not source_root.exists()



def test_sibling_checkout_prefix_does_not_match_source_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    sibling_root = hermes_home / "hermes-agent-dev"
    _init_source_repo(source_root)
    _init_source_repo(sibling_root)

    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    sibling_unit = unit_dir / "hermes-gateway.service"
    sibling_unit.write_text(
        f"[Service]\nEnvironment=HERMES_HOME={hermes_home}\nExecStart={sibling_root}/venv/bin/hermes gateway run\n",
        encoding="utf-8",
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp.services == ()



def test_live_pid_with_unreadable_cmdline_is_not_counted_as_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    import gateway.status as status_mod
    import hermes_cli.bundle_migration.inspect as inspect_mod
    import hermes_cli.bundle_migration.service_handoff as handoff_mod

    monkeypatch.setattr(inspect_mod, "find_running_source_gateway_pids", lambda *a, **kw: [777777])
    monkeypatch.setattr(inspect_mod, "collect_live_work_units", lambda _home: [])
    monkeypatch.setattr(status_mod, "_pid_exists", lambda _pid: True)
    monkeypatch.setattr(handoff_mod, "_process_cmdline", lambda _pid, _plat: "")

    res = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
    )
    assert res.ok is False
    assert res.status == "refused"
    assert res.stopped_pids == ()
    assert source_root.exists()



def test_quoted_space_sibling_and_absolute_pm_install_key_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.bundle_migration._paths import _text_references_source
    from pm.environments import install_key

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    sha16 = install_key(source_root)

    # Quoted path with a space after "hermes-agent" MUST NOT match source_root (A8).
    quoted_sibling = f'ExecStart="{source_root} dev/venv/bin/hermes" gateway run\n'
    assert _text_references_source(quoted_sibling, source_root, hermes_home, platform="linux") is False

    # Absolute PM interpreter path referencing only installs/<sha16> (no literal checkout path) MUST match (A15).
    pm_unit = f"ExecStart={hermes_home}/installs/{sha16}/env/bin/python -m gateway.run\n"
    assert _text_references_source(pm_unit, source_root, hermes_home, platform="linux") is True

    # Prefix collision on install key MUST NOT match.
    wrong_key_unit = f"ExecStart={hermes_home}/installs/{sha16}x/env/bin/python -m gateway.run\n"
    assert _text_references_source(wrong_key_unit, source_root, hermes_home, platform="linux") is False



def test_linux_process_argv_preserves_spaces_and_windows_normcase_matches_descendants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from hermes_cli.bundle_migration import _paths as paths_mod
    from hermes_cli.bundle_migration import launchers as launchers_mod
    from pm.environments import install_key

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    sha16 = install_key(source_root)

    # Linux NUL-separated argv with space in sibling checkout path MUST NOT match source_root (A8).
    monkeypatch.setattr(
        launchers_mod,
        "_process_argv",
        lambda _pid, _plat: [f"{source_root} dev/venv/bin/python", "-m", "gateway.run"],
    )
    assert launchers_mod._process_matches_source(12345, source_root, hermes_home, "linux") is False

    # Linux NUL-separated argv pointing inside source_root MUST match.
    monkeypatch.setattr(
        launchers_mod,
        "_process_argv",
        lambda _pid, _plat: [f"{source_root}/venv/bin/python", "-m", "gateway.run"],
    )
    assert launchers_mod._process_matches_source(12345, source_root, hermes_home, "linux") is True

    # Simulate native Windows os.path.normcase (converts '/' back to '\\' and lowercases) (A15).
    monkeypatch.setattr(os.path, "normcase", lambda p: str(p).replace("/", "\\").lower())
    win_descendant = f'"{source_root}\\venv\\Scripts\\python.exe" -m gateway.run\n'
    win_pm = f'"{hermes_home}\\installs\\{sha16}\\env\\Scripts\\python.exe" -m gateway.run\n'
    assert paths_mod._text_references_source(win_descendant, source_root, hermes_home, platform="win32") is True
    assert paths_mod._text_references_source(win_pm, source_root, hermes_home, platform="win32") is True



def test_find_running_source_gateway_pids_excludes_foreign_and_unverifiable_homes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psutil
    from hermes_cli.bundle_migration.launchers import (
        _argv_hermes_home,
        _is_absolute_target_path,
        find_running_source_gateway_pids,
    )

    active_home = tmp_path / "ActiveHermes"
    foreign_home = tmp_path / "ForeignHermes"
    active_home.mkdir()
    foreign_home.mkdir()
    source_root = active_home / "hermes-agent"
    source_root.mkdir()

    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._source_root_from_active_gateways", lambda *_a, **_kw: (None, [])
    )
    monkeypatch.setattr(
        "hermes_cli.gateway.find_gateway_pids", lambda **_kw: [81001, 81002, 81003, 81004, 81005, 81006]
    )
    argv_map = {
        81001: [str(source_root / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
        81002: [str(source_root / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
        81003: [str(source_root / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
        # A2/A7: Discrete argv token with mixed-case explicit HERMES_HOME= when env probes return None.
        81004: [
            f"HERMES_HOME={active_home}",
            str(source_root / ".venv" / "bin" / "python"),
            "-m",
            "hermes_cli.main",
            "gateway",
            "run",
        ],
        # A1: Relative / tilde path must NOT expand using inspector's HOME.
        81005: [
            "HERMES_HOME=~/ActiveHermes",
            str(source_root / ".venv" / "bin" / "python"),
            "-m",
            "hermes_cli.main",
            "gateway",
            "run",
        ],
        # A6: Vanished PID raising psutil.NoSuchProcess must skip cleanly without aborting remaining PIDs.
        81006: [str(source_root / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"],
    }
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._process_argv", lambda pid, _plat: argv_map[pid])
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._process_cmdline",
        lambda pid, _plat: " ".join(argv_map[pid]),
    )
    monkeypatch.setattr("hermes_cli.bundle_migration.launchers._linux_pid_hermes_home", lambda _pid: None)
    require_flags: list[bool] = []

    def _fake_home_for_pid(pid: int, *, require_launch_identity: bool = False):
        require_flags.append(require_launch_identity)
        if pid == 81006:
            raise psutil.NoSuchProcess(pid)
        if pid == 81001:
            return str(active_home)
        if pid == 81002:
            return str(foreign_home)
        return None

    monkeypatch.setattr("hermes_cli.dashboard_procs._hermes_home_for_pid", _fake_home_for_pid)

    assert find_running_source_gateway_pids(source_root, active_home, platform="darwin") == [81001, 81004]
    assert find_running_source_gateway_pids(source_root, active_home, platform="linux") == [81001, 81004]
    assert require_flags and all(require_flags)

    # A1: Drive-less POSIX path `/Users/Jane/Hermes` must NOT count as absolute on win32.
    assert _is_absolute_target_path("/Users/Jane/Hermes", "win32") is False
    assert _is_absolute_target_path("C:\\Hermes", "win32") is True
    assert _is_absolute_target_path("\\\\server\\share\\hermes", "win32") is True

    # A7: Discrete Windows argv token `HERMES_HOME=C:\Hermes Team` keeps full space-containing value
    #     so it never truncates to `C:\Hermes`; empty/flattened argv returns None.
    assert _argv_hermes_home(["HERMES_HOME=C:\\Hermes Team", "python.exe"], "win32") == Path("C:\\Hermes Team")
    assert _argv_hermes_home([], "win32") is None

    # Exact _process_argv must be used on Windows/macOS too (not only Linux) so spaced paths match
    # both discovery (_process_matches_source) and stop-time checks (_verify_live_pid_matches_source).
    import hermes_cli.bundle_migration.launchers as launchers_mod
    import hermes_cli.bundle_migration.service_handoff as handoff_mod

    spaced_home = tmp_path / "Users" / "Jane Doe" / "AppData" / "Local" / "hermes"
    spaced_source = spaced_home / "hermes-agent"
    spaced_source.mkdir(parents=True)
    win_argv = [str(spaced_source / ".venv" / "Scripts" / "python.exe"), "-m", "hermes_cli.main", "gateway", "run"]
    monkeypatch.setattr(launchers_mod, "_process_argv", lambda _pid, _plat: win_argv)
    monkeypatch.setattr(launchers_mod, "_process_cmdline", lambda _pid, _plat: " ".join(win_argv))
    monkeypatch.setattr(handoff_mod, "_process_argv", lambda _pid, _plat: win_argv)
    monkeypatch.setattr(handoff_mod, "_process_cmdline", lambda _pid, _plat: " ".join(win_argv))
    assert launchers_mod._process_matches_source(99123, spaced_source, spaced_home, "win32") is True
    assert handoff_mod._verify_live_pid_matches_any_source(99123, (spaced_source,), spaced_home, "win32") is True


def test_active_gateway_discovery_preserves_posix_spaces_without_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.bundle_migration.launchers as launchers_mod

    _fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    posix_spaced_checkout = tmp_path / "Users" / "Jane Doe" / "my hermes src"
    _init_source_repo(posix_spaced_checkout)
    posix_argv = [str(posix_spaced_checkout / ".venv" / "bin" / "python"), "-m", "hermes_cli.main", "gateway", "run"]
    monkeypatch.setattr(
        "hermes_cli.gateway_runtime_discovery.query_identify",
        lambda _h, timeout=1.5: {"pid": 99456},
    )
    monkeypatch.setattr(launchers_mod, "_process_argv", lambda _pid, _plat: posix_argv)
    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda all_profiles=True: [])

    found_root, active_pids = launchers_mod._source_root_from_active_gateways(hermes_home, "darwin")
    assert found_root == posix_spaced_checkout
    assert active_pids == [99456]

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="darwin")
    assert insp.found is True
    assert insp.source_root == str(posix_spaced_checkout.resolve())
    assert "active-gateway" in insp.detected_via

