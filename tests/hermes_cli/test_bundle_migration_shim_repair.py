"""Targeted retry of stale source CLI launchers (``migrate --repair-dangling-shims``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.hermes_cli.bundle_migration_test_support import _fake_bundle_root, _seed_hermes_home


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import hermes_cli.bundle_migration.launchers as launchers_mod
    import hermes_cli.bundle_migration.shim_repair as repair_mod

    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    original = launchers_mod._candidate_shim_paths
    # Only ever look at launcher locations inside this test's scratch home.
    monkeypatch.setattr(
        repair_mod,
        "_candidate_shim_paths",
        lambda h, p: [c for c in original(h, p) if str(c).startswith(str(tmp_path))],
    )
    return tmp_path, fake_home, home


def _win_cmd(home: Path, name: str, checkout: Path) -> Path:
    shim = home / "bin" / name
    shim.parent.mkdir(exist_ok=True)
    shim.write_text(
        f"@echo off\r\n\"C:\\python.exe\" -I -c \"sys.path.insert(0, '{checkout}')\" %*\r\n", encoding="utf-8"
    )
    return shim


def _available(_platform: str, _shim: Path) -> None:
    return None


def _repair(home: Path, platform: str, fn=_available):
    from hermes_cli.bundle_migration.shim_repair import repair_dangling_source_shims

    return repair_dangling_source_shims(hermes_home=home, platform=platform, cli_available_fn=fn)


def test_locked_windows_cmd_stays_failed_then_unlocked_retry_cleans(env, monkeypatch):
    _, _, home = env
    shim = _win_cmd(home, "hermes.cmd", home / "hermes-agent")
    real_unlink = Path.unlink

    def locked(path, *a, **kw):
        if path == shim:
            raise PermissionError("simulated sharing violation")
        return real_unlink(path, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", locked)
        first = _repair(home, "win32")
    assert first.ok is False and first.status == "failed"
    assert str(shim) in (first.error or "") and shim.exists()
    assert any("simulated sharing violation" in w for w in first.warnings)

    second = _repair(home, "win32")
    assert second.ok is True and second.status == "cleaned_dangling_shims"
    assert second.removed_shims == (str(shim),) and not shim.exists()

    third = _repair(home, "win32")
    assert third.ok is True and third.status == "nothing_to_migrate"


def test_healthy_launchers_and_bundle_links_are_never_removed(env):
    tmp_path, fake_home, home = env
    kept_checkout = tmp_path / "kept-checkout"
    kept_checkout.mkdir()
    healthy_cmd = _win_cmd(home, "hermes.cmd", kept_checkout)
    assert _repair(home, "win32").status == "nothing_to_migrate"
    assert healthy_cmd.exists()

    bundle = _fake_bundle_root(tmp_path)
    (bundle / "bin").mkdir()
    (bundle / "bin" / "hermes").write_text("#!/bin/sh\n", encoding="utf-8")
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    os.symlink(bundle / "bin" / "hermes", local_bin / "hermes")
    os.symlink(bundle / "bin" / "missing-acp", local_bin / "hermes-acp")  # a dangling BUNDLE link is not ours
    result = _repair(home, "linux")
    assert result.ok is True and result.status == "nothing_to_migrate"
    assert (local_bin / "hermes").is_symlink() and (local_bin / "hermes-acp").is_symlink()


def test_dangling_posix_source_link_is_removed_but_healthy_one_kept(env):
    tmp_path, fake_home, home = env
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    os.symlink(home / "hermes-agent" / "venv" / "bin" / "hermes", local_bin / "hermes")
    live = tmp_path / "live-checkout" / "venv" / "bin"
    live.mkdir(parents=True)
    (live / "hermes-acp").write_text("#!/bin/sh\n", encoding="utf-8")
    os.symlink(live / "hermes-acp", local_bin / "hermes-acp")

    result = _repair(home, "linux")
    assert result.ok is True and result.status == "cleaned_dangling_shims"
    assert result.removed_shims == (str(local_bin / "hermes"),)
    assert not (local_bin / "hermes").is_symlink() and (local_bin / "hermes-acp").is_symlink()


def _link(local_bin: Path, name: str, target: Path) -> Path:
    local_bin.mkdir(parents=True, exist_ok=True)
    os.symlink(target, local_bin / name)
    return local_bin / name


def _inspect_linux(tmp_path: Path, home: Path, monkeypatch):
    import hermes_cli.bundle_migration.inspect as inspect_mod
    import hermes_cli.bundle_migration.launchers as launchers_mod
    from hermes_cli.bundle_migration.inspect import inspect_source_install

    original = launchers_mod._candidate_shim_paths
    monkeypatch.setattr(
        inspect_mod, "_candidate_shim_paths", lambda h, p: [c for c in original(h, p) if str(c).startswith(str(tmp_path))]
    )
    bundle = tmp_path / "Applications" / "Hermes Agent.app" / "Contents" / "Resources" / "agent-payload" / "hermes-agent"
    bundle = bundle if bundle.is_dir() else _fake_bundle_root(tmp_path)
    return inspect_source_install(home, running_bundle_root=bundle, platform="linux").to_dict()


@pytest.mark.parametrize("case", ["active_unrelated_root_missing_venv", "missing_unrelated_root", "retained_checkout"])
def test_unmanaged_or_retained_targets_are_never_repaired(case, env, monkeypatch):
    tmp_path, fake_home, home = env
    if case == "active_unrelated_root_missing_venv":
        root = tmp_path / "project"
        (root / "src").mkdir(parents=True)  # the project is real and in use; only its venv launcher is gone
    elif case == "missing_unrelated_root":
        root = tmp_path / "gone-project"
    else:
        root = home / "hermes-agent"
        root.mkdir()  # the managed checkout was kept, so its launcher is not ours to remove
    shim = _link(fake_home / ".local" / "bin", "hermes", root / "venv" / "bin" / "hermes")

    report = _inspect_linux(tmp_path, home, monkeypatch)
    assert str(shim) in report["dangling_shims"] and report["repairable_shims"] == []
    result = _repair(home, "linux")
    assert result.ok is True and result.status == "nothing_to_migrate"
    assert shim.is_symlink() and os.readlink(shim) == str(root / "venv" / "bin" / "hermes")


def test_managed_missing_target_is_reported_repairable_and_removed(env, monkeypatch):
    tmp_path, fake_home, home = env
    shim = _link(fake_home / ".local" / "bin", "hermes", home / "hermes-agent" / "venv" / "bin" / "hermes")
    report = _inspect_linux(tmp_path, home, monkeypatch)
    assert report["repairable_shims"] == [str(shim)] and str(shim) in report["dangling_shims"]
    result = _repair(home, "linux")
    assert result.ok is True and result.removed_shims == (str(shim),) and not shim.is_symlink()
    assert _inspect_linux(tmp_path, home, monkeypatch)["repairable_shims"] == []


def test_ownership_requires_own_user_folder(env, tmp_path):
    from hermes_cli.bundle_migration.launchers import is_repairable_managed_shim

    _, fake_home, home = env
    target = home / "hermes-agent" / "venv" / "bin" / "hermes"
    system_like = _link(tmp_path / "usr-local-bin", "hermes", target)
    assert is_repairable_managed_shim(system_like, home, "linux") is False
    # ~/.local/bin that resolves into another home is not this user's folder.
    other_bin = tmp_path / "otherhome" / ".local" / "bin"
    _link(other_bin, "hermes", target)
    (fake_home / ".local").mkdir()
    os.symlink(other_bin, fake_home / ".local" / "bin")
    assert is_repairable_managed_shim(fake_home / ".local" / "bin" / "hermes", home, "linux") is False
    assert _repair(home, "linux").status == "nothing_to_migrate"
    assert (other_bin / "hermes").is_symlink()


def test_unlink_revalidates_ownership(env):
    from hermes_cli.bundle_migration.shim_repair import _unlink_stale_shim

    _, fake_home, home = env
    shim = _link(fake_home / ".local" / "bin", "hermes", home / "hermes-agent" / "venv" / "bin" / "hermes")
    (home / "hermes-agent").mkdir()  # the checkout came back after the scan
    assert _unlink_stale_shim(shim, "linux", home) is None
    assert shim.is_symlink()


def test_unavailable_secondary_cli_does_not_block_main_cli(env):
    _, fake_home, home = env
    local_bin = fake_home / ".local" / "bin"
    venv_bin = home / "hermes-agent" / "venv" / "bin"
    main = _link(local_bin, "hermes", venv_bin / "hermes")
    acp = _link(local_bin, "hermes-acp", venv_bin / "hermes-acp")

    result = _repair(home, "linux", lambda _p, s: "no acp launcher" if s.name == "hermes-acp" else None)
    assert result.ok is False and result.status == "failed"
    assert result.removed_shims == (str(main),) and not main.is_symlink() and acp.is_symlink()
    assert str(acp) in (result.error or "") and "no acp launcher" in (result.error or "")


def test_renamed_exe_never_overwrites_an_earlier_backup(env, monkeypatch):
    import hermes_cli.bundle_migration.shim_repair as repair_mod

    _, _, home = env
    exe = home / "bin" / "hermes.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"stale")
    earlier = exe.with_name(f"hermes.exe.migrated.{os.getpid()}")
    earlier.write_bytes(b"earlier")
    monkeypatch.setattr(repair_mod, "is_repairable_managed_shim", lambda s, _h, _p: s == exe and s.exists())
    real_unlink = Path.unlink
    monkeypatch.setattr(
        Path, "unlink", lambda path, *a, **kw: (_ for _ in ()).throw(PermissionError("in use")) if path == exe else real_unlink(path, *a, **kw)
    )
    result = _repair(home, "win32")
    assert result.ok is True and not exe.exists()
    assert earlier.read_bytes() == b"earlier"
    assert exe.with_name(f"hermes.exe.migrated.{os.getpid()}.1").read_bytes() == b"stale"


def test_unproven_bundled_cli_fails_closed_and_keeps_launcher(env):
    _, _, home = env
    shim = _win_cmd(home, "hermes.cmd", home / "hermes-agent")
    result = _repair(home, "win32", lambda _p, _s: "alias is off")
    assert result.ok is False and result.status == "failed"
    assert "alias is off" in (result.error or "") and shim.exists()


def test_windows_availability_requires_own_package_alias(monkeypatch, tmp_path):
    import hermes_cli.gateway_windows_store as store
    import hermes_platform.resolver.windows_package as pkg
    from hermes_cli.bundle_migration.shim_repair import bundled_cli_unavailable_reason

    shim = tmp_path / "hermes.cmd"
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\u\AppData\Local")
    monkeypatch.setattr(store, "_alias_name", lambda: "hermes-canary")
    monkeypatch.setattr(pkg, "package_full_name", lambda _p, _e: None)
    assert "installed Hermes package" in bundled_cli_unavailable_reason("win32", shim)

    monkeypatch.setattr(pkg, "package_full_name", lambda _p, _e: "Nous.Hermes_1.2.3.0_x64__abc123")
    seen: list[str] = []
    monkeypatch.setattr(pkg, "alias_present", lambda p: seen.append(p) or False)
    assert "off or missing" in bundled_cli_unavailable_reason("win32", shim)
    monkeypatch.setattr(pkg, "alias_present", lambda p: seen.append(p) or True)
    assert bundled_cli_unavailable_reason("win32", shim) is None
    # The per-package alias folder, never a versioned package folder.
    assert seen[-1].endswith(r"WindowsApps\Nous.Hermes_abc123\hermes-canary.exe")


def test_posix_availability_requires_running_payload_launcher(monkeypatch, tmp_path):
    import pm.environments as pm_env
    from hermes_cli.bundle_migration.shim_repair import bundled_cli_unavailable_reason

    shim = tmp_path / "hermes"
    monkeypatch.setattr(pm_env, "payload_command_dir", lambda _root: None)
    assert "bundled payload" in bundled_cli_unavailable_reason("darwin", shim)
    payload_bin = tmp_path / "payload-bin"
    payload_bin.mkdir()
    monkeypatch.setattr(pm_env, "payload_command_dir", lambda _root: payload_bin)
    assert "no hermes launcher" in bundled_cli_unavailable_reason("linux", shim)
    (payload_bin / "hermes").write_text("#!/bin/sh\n", encoding="utf-8")
    assert bundled_cli_unavailable_reason("linux", shim) is None


@pytest.mark.parametrize(
    "argv",
    [
        ["migrate", "--yes", "--json", "--repair-dangling-shims"],
        ["migrate", "--json", "--keep-checkout", "--repair-dangling-shims"],
        ["migrate", "--yes", "--json", "--keep-checkout", "--repair-dangling-shims", "--source-root", "/x"],
        ["migrate", "--yes", "--json", "--keep-checkout", "--repair-dangling-shims", "--force-stop"],
    ],
)
def test_cli_flag_refuses_anything_that_could_reach_full_migration(argv, monkeypatch, capsys):
    import hermes_cli.bundle_migration.cli as cli_mod
    import hermes_cli.bundle_migration.shim_repair as repair_mod
    from hermes_cli.bundle_migration.__main__ import main

    def boom(**_kw):
        raise AssertionError("must not run")

    monkeypatch.setattr(cli_mod, "migrate_from_source", boom)
    monkeypatch.setattr(repair_mod, "repair_dangling_source_shims", boom)
    assert main(argv) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["status"] == "refused"


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_cli_flag_runs_only_the_repair_and_keeps_failure_visible(ok, code, monkeypatch, capsys):
    import hermes_cli.bundle_migration.cli as cli_mod
    import hermes_cli.bundle_migration.shim_repair as repair_mod
    from hermes_cli.bundle_migration.__main__ import main
    from hermes_cli.bundle_migration.models import MigrationResult

    monkeypatch.setattr(cli_mod, "migrate_from_source", lambda **_kw: pytest.fail("full migration ran"))
    monkeypatch.setattr(
        repair_mod,
        "repair_dangling_source_shims",
        lambda **_kw: MigrationResult(
            ok=ok,
            status="cleaned_dangling_shims" if ok else "failed",
            source_root=None,
            deleted_checkout=False,
            error=None if ok else "Stale CLI launcher(s) still present: x",
        ),
    )
    assert main(["migrate", "--yes", "--json", "--keep-checkout", "--repair-dangling-shims"]) == code
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is ok and payload["deleted_checkout"] is False
    if not ok:
        assert "still present" in payload["error"]
