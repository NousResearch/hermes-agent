"""Behavior-contract tests for bundle-safe source-install migration (HACORE-860)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from hermes_cli.bundle_migration import (
    assess_downgrade_risk,
    compare_versions,
    inspect_git_state,
    inspect_source_install,
    is_official_origin_url,
    migrate_from_source,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return proc.stdout.strip()


def _init_source_repo(
    repo: Path,
    *,
    origin_url: str = "https://github.com/NousResearch/hermes-agent.git",
    version: str = "0.24.0",
    with_remote_ref: bool = True,
) -> str:
    """Create a real git checkout of a minimal Hermes source tree with origin/main."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hermes_cli").mkdir(parents=True, exist_ok=True)
    (repo / "hermes_cli" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (repo / "hermes_cli" / "main.py").write_text("def main(): return 0\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(f'[project]\nname = "hermes-agent"\nversion = "{version}"\n', encoding="utf-8")

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    _git(repo, "remote", "add", "origin", origin_url)
    head = _git(repo, "rev-parse", "HEAD")
    if with_remote_ref:
        _git(repo, "update-ref", "refs/remotes/origin/main", head)
        _git(repo, "branch", "--set-upstream-to=origin/main", "main")
    return head


def _seed_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    import hermes_cli.bundle_migration.inspect as inspect_mod
    import hermes_cli.bundle_migration.launchers as launchers_mod

    fake_home = tmp_path / "userhome"
    fake_home.mkdir()
    hermes_home = fake_home / ".hermes"
    hermes_home.mkdir()
    fake_sys_apps = tmp_path / "sys-applications"
    fake_sys_apps.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_REAL_HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    if sys.platform != "win32":
        import os
        import pwd

        real_pw = pwd.getpwuid(os.getuid())
        fake_pw = pwd.struct_passwd(
            (real_pw.pw_name, real_pw.pw_passwd, real_pw.pw_uid, real_pw.pw_gid, real_pw.pw_gecos, str(fake_home), real_pw.pw_shell)
        )
        monkeypatch.setattr(pwd, "getpwuid", lambda _uid: fake_pw)
    # Isolate macOS /Applications discovery across every test so host apps are never inspected or deleted.
    orig_gui = launchers_mod.find_source_gui_leftovers
    monkeypatch.setattr(
        inspect_mod,
        "find_source_gui_leftovers",
        lambda sr, hh, **kw: orig_gui(
            sr, hh, mac_applications_dirs=(fake_sys_apps, fake_home / "Applications"), **kw
        ),
    )
    return fake_home, hermes_home


def _fake_bundle_root(tmp_path: Path) -> Path:
    bundle = tmp_path / "Applications" / "Hermes Agent.app" / "Contents" / "Resources" / "agent-payload" / "hermes-agent"
    bundle.mkdir(parents=True)
    (bundle / "install-stamp.json").write_text(
        json.dumps({"payload": "bundled", "distribution": "desktop-app", "updateMechanism": "electron-updater"}),
        encoding="utf-8",
    )
    return bundle


def test_official_origin_url_matching() -> None:
    assert is_official_origin_url("https://github.com/NousResearch/hermes-agent")
    assert is_official_origin_url("https://github.com/NousResearch/hermes-agent.git")
    assert is_official_origin_url("git@github.com:NousResearch/hermes-agent.git")
    assert is_official_origin_url("ssh://git@github.com/nousresearch/hermes-agent.git")
    assert not is_official_origin_url("https://github.com/someone-else/hermes-agent.git")
    assert not is_official_origin_url("git@gitlab.com:NousResearch/hermes-agent.git")
    assert not is_official_origin_url("")
    assert not is_official_origin_url(None)


def test_semver_version_comparison() -> None:
    assert compare_versions("0.25.0", "0.24.0") == 1
    assert compare_versions("0.24.0", "0.25.0") == -1
    assert compare_versions("0.25.0", "0.25.0") == 0
    assert compare_versions("0.25.0-rc.1", "0.25.0") == -1
    assert compare_versions("0.25.0-rc.10", "0.25.0-rc.2") == 1
    assert compare_versions("v0.26.0", "0.25.0") == 1
    assert compare_versions("not-a-version", "0.25.0") is None


def test_clean_official_source_full_migration_preserves_data_and_local_bin_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")

    # User data that MUST survive untouched.
    (hermes_home / ".env").write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    (hermes_home / "skills").mkdir()
    (hermes_home / "skills" / "custom.md").write_text("# Keep me\n", encoding="utf-8")
    from pm.environments import install_key

    old_sha16 = install_key(source_root)
    (hermes_home / "config.yaml").write_text(
        "# User comment must survive\n"
        "model:\n  provider: nous\n"
        "update:\n  installs:\n"
        f"    {old_sha16}:\n      path: '{source_root}'\n      channel: stable\n"
        "    deadbeef12345678:\n      path: '/other/install'\n      channel: main\n",
        encoding="utf-8",
    )

    # Electron userData must survive untouched.
    userdata = fake_home / ".config" / "Hermes"
    userdata.mkdir(parents=True)
    (userdata / "connections.json").write_text('{"keep": true}\n', encoding="utf-8")

    # Source CLI shim + bundle CLI symlink sibling (bundle symlink MUST stay).
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    source_shim = local_bin / "hermes"
    source_shim.write_text(f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n', encoding="utf-8")
    bundle_cmd = bundle_root.parent / "bin" / "hermes-acp"
    bundle_cmd.parent.mkdir(parents=True, exist_ok=True)
    bundle_cmd.write_text("#!/bin/sh\n", encoding="utf-8")
    bundle_link = local_bin / "hermes-acp"
    bundle_link.symlink_to(bundle_cmd)

    # Shell rc with BOTH ~/.local/bin (MUST stay) and explicit source checkout PATH (stripped).
    bashrc = fake_home / ".bashrc"
    bashrc.write_text(
        'export PATH="$HOME/.local/bin:$PATH"\n'
        f'export PATH="{source_root}/venv/bin:$PATH"\n',
        encoding="utf-8",
    )

    # Source-owned systemd user unit + source desktop entry + build stamp.
    unit_dir = fake_home / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    unit_file = unit_dir / "hermes-gateway.service"
    unit_file.write_text(f"[Service]\nExecStart={source_root}/.hermes/bin/hermes gateway run\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_home / ".local" / "share"))

    desktop_dir = fake_home / ".local" / "share" / "applications"
    desktop_dir.mkdir(parents=True)
    src_desktop = desktop_dir / "com.nousresearch.hermes.desktop"
    src_desktop.write_text(f"[Desktop Entry]\nExec={source_root}/apps/desktop/release/hermes\n", encoding="utf-8")
    (hermes_home / "desktop-build-stamp.json").write_text("{}\n", encoding="utf-8")

    removed_svcs: list[str] = []
    reregistered: list[tuple[str, bool]] = []

    def fake_remove_svc(svc, _plat, _warn):
        removed_svcs.append(svc.identifier)
        if svc.path:
            Path(svc.path).unlink(missing_ok=True)
        return True

    def fake_reregister(profile: str, is_system: bool, _home: Path) -> bool:
        reregistered.append((profile, is_system))
        return True

    result = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        bundle_version="0.25.0",
        platform="linux",
        stop_pids_fn=lambda pids, _h, _w: list(pids),
        remove_service_fn=fake_remove_svc,
        reregister_service_fn=fake_reregister,
    )

    assert result.ok is True
    assert result.status == "migrated"
    assert result.deleted_checkout is True
    assert not source_root.exists()
    assert not source_shim.exists()
    assert bundle_link.is_symlink()  # bundle CLI symlink untouched
    assert not unit_file.exists()
    assert removed_svcs == ["hermes-gateway"]
    assert reregistered == [("default", False)]
    assert not src_desktop.exists()
    assert not (hermes_home / "desktop-build-stamp.json").exists()

    # ~/.local/bin stays on PATH; source-checkout PATH line removed.
    rc_text = bashrc.read_text(encoding="utf-8")
    assert "$HOME/.local/bin" in rc_text
    assert str(source_root) not in rc_text

    # User data, comments, sibling install record, and Electron userData preserved.
    cfg_text = (hermes_home / "config.yaml").read_text(encoding="utf-8")
    assert "# User comment must survive" in cfg_text
    assert old_sha16 not in cfg_text
    assert "deadbeef12345678" in cfg_text
    assert (hermes_home / ".env").read_text(encoding="utf-8") == "OPENAI_API_KEY=sk-test\n"
    assert (hermes_home / "skills" / "custom.md").exists()
    assert (userdata / "connections.json").exists()


@pytest.mark.parametrize("dirty_kind", ["dirty_file", "unpushed_commit", "unpushed_branch", "fork_remote", "custom_path"])
def test_unsafe_source_checkouts_refuse_deletion_but_allow_switch_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dirty_kind: str
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)

    if dirty_kind == "custom_path":
        source_root = fake_home / "Projects" / "my-hermes"
        _init_source_repo(source_root)
        local_bin = fake_home / ".local" / "bin"
        local_bin.mkdir(parents=True)
        (local_bin / "hermes").write_text(f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n', encoding="utf-8")
    else:
        source_root = hermes_home / "hermes-agent"
        origin = (
            "https://github.com/alice/hermes-agent.git"
            if dirty_kind == "fork_remote"
            else "https://github.com/NousResearch/hermes-agent.git"
        )
        _init_source_repo(source_root, origin_url=origin)
        if dirty_kind == "dirty_file":
            (source_root / "untracked.txt").write_text("wip\n", encoding="utf-8")
        elif dirty_kind == "unpushed_commit":
            (source_root / "local.txt").write_text("local commit\n", encoding="utf-8")
            _git(source_root, "add", "local.txt")
            _git(source_root, "commit", "-m", "unpushed")
        elif dirty_kind == "unpushed_branch":
            _git(source_root, "checkout", "-b", "experiment")
            (source_root / "exp.txt").write_text("experiment\n", encoding="utf-8")
            _git(source_root, "add", "exp.txt")
            _git(source_root, "commit", "-m", "branch commit")
            _git(source_root, "checkout", "main")

    inspection = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert inspection.found is True
    assert inspection.can_delete_checkout is False
    assert inspection.git is not None and not inspection.git.safe_to_delete

    # Deletion MUST be refused fail-closed.
    refused = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
    )
    assert refused.ok is False
    assert refused.status == "refused"
    assert source_root.exists()

    # Switch-over only (delete_checkout=False) succeeds and keeps the repo untouched.
    switched = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=False,
        platform="linux",
    )
    assert switched.ok is True
    assert switched.status == "switched_only"
    assert switched.deleted_checkout is False
    assert source_root.exists()


def test_sealed_steward_without_git_is_never_detected_or_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)

    sealed = hermes_home / "hermes-agent"
    (sealed / "hermes_cli").mkdir(parents=True)
    (sealed / "hermes_cli" / "__init__.py").write_text("", encoding="utf-8")
    (sealed / "install-stamp.json").write_text(
        json.dumps({"distribution": "nix", "updateMechanism": "external"}),
        encoding="utf-8",
    )

    inspection = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert inspection.found is False
    assert sealed.exists()


def test_downgrade_and_schema_guard_warns_when_source_or_db_is_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    first_commit = _init_source_repo(source_root, version="0.24.0")

    # Advance source checkout ahead of bundle commit.
    (source_root / "ahead.txt").write_text("ahead\n", encoding="utf-8")
    _git(source_root, "add", "ahead.txt")
    _git(source_root, "commit", "-m", "ahead of release")
    git_state = inspect_git_state(source_root, hermes_home=hermes_home)

    risk_commit = assess_downgrade_risk(
        source_root,
        hermes_home,
        source_git=git_state,
        bundle_version="0.24.0",
        bundle_commit=first_commit,
    )
    assert risk_commit.newer_than_bundle is True
    assert "source_commit_ahead" in risk_commit.reasons
    assert risk_commit.warning is not None

    # Seed state.db with a schema version strictly higher than bundle's SCHEMA_VERSION.
    db_path = hermes_home / "state.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE schema_version (version INTEGER)")
        conn.execute("INSERT INTO schema_version (version) VALUES (999)")
        conn.commit()
    finally:
        conn.close()

    risk_schema = assess_downgrade_risk(
        source_root,
        hermes_home,
        source_git=git_state,
        bundle_version="0.25.0",
    )
    assert risk_schema.schema_newer is True
    assert "state_db_schema_newer" in risk_schema.reasons
    assert "schema v999" in (risk_schema.warning or "")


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


def test_macos_gui_leftover_removes_source_app_but_never_bundled_or_running_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    user_apps = fake_home / "Applications"
    user_apps.mkdir()

    source_app = user_apps / "Hermes.app"
    (source_app / "Contents" / "Resources").mkdir(parents=True)
    (source_app / "Contents" / "Resources" / "install-stamp.json").write_text(
        json.dumps({"payload": "bootstrap", "updateMechanism": "self"}),
        encoding="utf-8",
    )

    result = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        running_app_path=bundle_root.parents[3],
        delete_checkout=False,
        platform="darwin",
    )
    assert result.ok is True
    assert not source_app.exists()
    assert bundle_root.exists()

    # If ~/Applications/Hermes.app is actually a bundled app, it MUST NOT be removed.
    bundled_copy = user_apps / "Hermes.app"
    (bundled_copy / "Contents" / "Resources" / "agent-payload").mkdir(parents=True)
    res2 = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=False,
        platform="darwin",
    )
    assert res2.ok is True
    assert bundled_copy.exists()


def test_windows_dangling_source_shims_detected_and_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    missing_checkout = hermes_home / "hermes-agent"
    bin_dir = hermes_home / "bin"
    bin_dir.mkdir()
    cmd_shim = bin_dir / "hermes.cmd"
    cmd_shim.write_text(
        f'@echo off\r\n"C:\\python.exe" -I -c "sys.path.insert(0, \'{missing_checkout}\')" %*\r\n',
        encoding="utf-8",
    )

    inspection = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="win32")
    assert inspection.found is False
    assert str(cmd_shim) in inspection.dangling_shims

    cleaned = migrate_from_source(hermes_home=hermes_home, running_bundle_root=bundle_root, platform="win32")
    assert cleaned.ok is True
    assert cleaned.status == "cleaned_dangling_shims"
    assert not cmd_shim.exists()


def test_cli_migrate_from_source_bypasses_bundled_steward_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    (hermes_home / "config.yaml").write_text("model: test\n", encoding="utf-8")
    (hermes_home / ".env").write_text("OPENROUTER_API_KEY=secret\n", encoding="utf-8")
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hermes_cli.bundle_migration",
            "inspect",
            "--json",
            "--bundle-version",
            "0.25.0",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={
            "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
            "HOME": str(hermes_home.parent),
            "HERMES_HOME": str(hermes_home),
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
        },
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["found"] is True
    assert data["can_delete_checkout"] is True
    assert Path(data["source_root"]).resolve() == source_root.resolve()

    # Now exercise `hermes uninstall --migrate-from-source <path> --yes --json` via hermes_cli.main
    # even while the active runtime is a sealed bundled install (where plain `uninstall` refuses).
    from hermes_cli import uninstall as uninstall_mod

    bundle_root = _fake_bundle_root(tmp_path)
    monkeypatch.setattr(uninstall_mod, "project_root_str", lambda: str(bundle_root))
    assert uninstall_mod.code_removal_refusal() is not None

    from hermes_cli.main import main as hermes_main

    import io
    from contextlib import redirect_stdout

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hermes",
            "uninstall",
            "--migrate-from-source",
            str(source_root),
            "--no-reregister-service",
            "--yes",
            "--json",
        ],
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        hermes_main()
    mig = json.loads(buf.getvalue())
    assert mig["ok"] is True
    assert mig["status"] == "migrated"
    assert mig["deleted_checkout"] is True
    assert not source_root.exists()
    assert (hermes_home / "config.yaml").exists()
    assert (hermes_home / ".env").exists()


def test_dry_run_preview_does_not_delete_checkout_even_with_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from contextlib import redirect_stdout
    from hermes_cli.main import main as hermes_main

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hermes",
            "uninstall",
            "--migrate-from-source",
            str(source_root),
            "--yes",
            "--dry-run",
            "--json",
        ],
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        hermes_main()
    preview = json.loads(buf.getvalue())
    assert preview["dry_run"] is True
    assert preview["found"] is True
    assert preview["would_delete_checkout"] is True
    assert source_root.exists(), "--dry-run must never delete the checkout"


def test_cli_migrate_without_yes_requires_confirmation_and_refuses_non_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import io
    from contextlib import redirect_stdout
    from hermes_cli.bundle_migration import cleanup_source_install_cli

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    args = argparse.Namespace(
        command="migrate",
        source_root=str(source_root),
        migrate_from_source=None,
        inspect_source_migration=False,
        running_app_path=None,
        bundle_version="0.25.0",
        bundle_commit=None,
        bundle_commit_date=None,
        keep_checkout=False,
        force_stop=False,
        no_reregister_service=True,
        yes=False,
        dry_run=False,
        json=True,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cleanup_source_install_cli(args)
    assert rc == 1
    assert source_root.exists(), "non-interactive CLI without --yes must not delete checkout"
    payload = json.loads(buf.getvalue())
    assert payload["ok"] is False
    assert payload["status"] == "refused"

    # Interactive TTY declining confirmation must also leave the checkout intact.
    args.json = False
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "no")
    rc_declined = cleanup_source_install_cli(args)
    assert rc_declined == 1
    assert source_root.exists()


def test_invalid_explicit_source_root_never_falls_back_to_default_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    default_checkout = hermes_home / "hermes-agent"
    _init_source_repo(default_checkout)
    typo_path = tmp_path / "does-not-exist-hermes"

    insp = inspect_source_install(
        hermes_home,
        explicit_source_root=typo_path,
        running_bundle_root=bundle_root,
        platform="linux",
    )
    assert insp.found is False
    assert insp.source_root is None

    res = migrate_from_source(
        source_root=typo_path,
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
    )
    assert res.ok is False
    assert res.status == "refused"
    assert default_checkout.exists(), "default checkout must never be deleted when explicit path is invalid"


def test_gitignored_local_files_block_deletion_while_disposable_caches_allow_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    (source_root / ".gitignore").write_text("__pycache__/\n.env\nlocal-notes/\n", encoding="utf-8")
    _git(source_root, "add", ".gitignore")
    _git(source_root, "commit", "-m", "add gitignore")
    sha = _git(source_root, "rev-parse", "HEAD")
    _git(source_root, "update-ref", "refs/remotes/origin/main", sha)

    # Disposable __pycache__ alone still counts as clean & safe to delete.
    pycache = source_root / "hermes_cli" / "__pycache__"
    pycache.mkdir(parents=True)
    (pycache / "mod.cpython-314.pyc").write_bytes(b"pyc")
    clean_state = inspect_git_state(source_root, hermes_home=hermes_home)
    assert clean_state.safe_to_delete is True

    # Adding a gitignored local file (.env) MUST block automatic deletion.
    (source_root / ".env").write_text("SECRET=keep-me\n", encoding="utf-8")
    dirty_ignored = inspect_git_state(source_root, hermes_home=hermes_home)
    assert dirty_ignored.safe_to_delete is False
    assert "ignored_local_files" in dirty_ignored.keep_reasons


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


def test_windows_base64_cmd_launcher_is_detected_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    bin_dir = hermes_home / "bin"
    bin_dir.mkdir()
    script_body = f"import sys\nsys.path.insert(0, {str(source_root)!r})\nfrom hermes_cli.main import main\nmain()\n"
    b64 = base64.b64encode(script_body.encode("utf-8")).decode("ascii")
    decode_expr = f"base64.b64decode('{b64}')"
    inline_code = f"import base64;exec({decode_expr})"
    cmd_shim = bin_dir / "hermes.cmd"
    cmd_shim.write_text(
        f'@echo off\r\n"C:\\hermes\\tools\\python.exe" -I -c "{inline_code}" %*\r\n',
        encoding="utf-8",
    )

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="win32")
    assert str(cmd_shim) in insp.cli_shims

    res = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=False,
        platform="win32",
    )
    assert res.ok is True
    assert str(cmd_shim) in res.removed_shims
    assert not cmd_shim.exists()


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


def test_shell_path_cleanup_preserves_sibling_dirs_and_unrelated_hermes_agent_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    bashrc = fake_home / ".bashrc"
    bashrc.write_text(
        "\n".join(
            [
                f'export PATH="$HOME/.local/bin:{source_root}/venv/bin:/opt/custom/bin:$PATH"',
                f'export PATH="{source_root}/venv/bin:$PATH"',
                'export PATH="/opt/my-hermes-agent-tools/bin:$PATH"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    res = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=False,
        platform="linux",
    )
    assert res.ok is True
    after = bashrc.read_text(encoding="utf-8")
    assert "$HOME/.local/bin:/opt/custom/bin:$PATH" in after
    assert "/opt/my-hermes-agent-tools/bin:$PATH" in after
    assert str(source_root) not in after


def test_symlinked_managed_checkout_cannot_be_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    bundle_root = _fake_bundle_root(tmp_path)
    external_clone = tmp_path / "external-dev-clone"
    _init_source_repo(external_clone)
    (hermes_home / "hermes-agent").symlink_to(external_clone)

    insp = inspect_source_install(hermes_home, running_bundle_root=bundle_root, platform="linux")
    assert insp.found is True
    assert insp.can_delete_checkout is False
    assert insp.git is not None
    assert "symlinked_checkout" in insp.git.keep_reasons

    refused = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundle_root,
        delete_checkout=True,
        platform="linux",
    )
    assert refused.ok is False
    assert refused.status == "refused"
    assert external_clone.exists()


def test_main_checkout_with_attached_worktree_cannot_be_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    wt_dir = tmp_path / "linked-wt"
    _git(source_root, "worktree", "add", "-b", "wt-branch", str(wt_dir), "HEAD")
    # Update origin ref for wt-branch so unpushed-commits is NOT what triggers refusal.
    sha = _git(source_root, "rev-parse", "HEAD")
    _git(source_root, "update-ref", "refs/remotes/origin/wt-branch", sha)

    state = inspect_git_state(source_root, hermes_home=hermes_home)
    assert state.safe_to_delete is False
    assert "has_linked_worktrees" in state.keep_reasons


def test_unpushed_local_tag_only_commit_blocks_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    base_sha = _init_source_repo(source_root)
    # Create a commit retained ONLY by a local tag, then reset main back to origin/main.
    (source_root / "tagged.txt").write_text("important tagged work\n", encoding="utf-8")
    _git(source_root, "add", "tagged.txt")
    _git(source_root, "commit", "-m", "tagged commit")
    _git(source_root, "tag", "v-local-backup")
    _git(source_root, "reset", "--hard", base_sha)

    state = inspect_git_state(source_root, hermes_home=hermes_home)
    assert state.safe_to_delete is False
    assert state.has_unpushed_commits is True
    assert "unpushed_commits" in state.keep_reasons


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


def test_migration_only_uninstall_flags_rejected_without_migrate_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hermes_cli.main import main as hermes_main

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    monkeypatch.setattr(sys, "argv", ["hermes", "uninstall", "--keep-checkout", "--yes"])
    with pytest.raises(SystemExit) as exc:
        hermes_main()
    assert exc.value.code == 2
    assert "--keep-checkout" in capsys.readouterr().err
    assert source_root.exists()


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


def test_macos_unidentified_hermes_app_is_never_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.bundle_migration.launchers as launchers_mod

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    fake_sys_apps = tmp_path / "sys-applications"
    fake_sys_apps.mkdir(exist_ok=True)
    user_apps = fake_home / "Applications"
    user_apps.mkdir()
    unrelated_app = user_apps / "Hermes.app"
    (unrelated_app / "Contents" / "MacOS").mkdir(parents=True)
    (unrelated_app / "Contents" / "MacOS" / "Hermes").write_text("#!/bin/sh\n", encoding="utf-8")

    leftovers = launchers_mod.find_source_gui_leftovers(
        source_root,
        hermes_home,
        platform="darwin",
        mac_applications_dirs=(fake_sys_apps, user_apps),
    )
    assert unrelated_app not in leftovers
    assert launchers_mod._is_source_owned_mac_app(unrelated_app) is False


def test_windows_switch_only_preserves_retained_runtime_path_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.bundle_migration.cleanup import _clean_windows_source_env, _windows_removed_path_dirs
    from hermes_cli import uninstall as uninstall_mod

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    (hermes_home / "bin").mkdir()
    (hermes_home / "bin" / "uv.exe").write_text("retained tool", encoding="utf-8")
    (hermes_home / "git" / "cmd").mkdir(parents=True)

    # Switch-only (checkout & runtimes kept, bin still contains uv.exe): removed_dirs must be empty!
    dirs_switch_only = _windows_removed_path_dirs(
        hermes_home,
        target_root=source_root,
        deleted_checkout=False,
        removed_shims=[str(hermes_home / "bin" / "hermes.cmd")],
        removed_runtimes=[],
    )
    assert dirs_switch_only == []

    # When git IS deleted, only <home>\git\cmd is stripped; <home>\git-extra and <home>\node stay!
    stored_path = (
        f"{hermes_home}\\git\\cmd;{hermes_home}\\git-extra;{hermes_home}\\node;{hermes_home}\\bin"
    )
    written: list[str] = []

    class FakeWinreg:
        @staticmethod
        def QueryValueEx(_key, _name):
            return (stored_path, 2)

        @staticmethod
        def SetValueEx(_key, _name, _res, _typ, value):
            written.append(value)

    def fake_edit(fn, **_kw):
        rem: list[str] = []
        fn(FakeWinreg, object(), rem)
        return rem

    monkeypatch.setattr(uninstall_mod, "_edit_user_environment", fake_edit)
    removed = _clean_windows_source_env(
        hermes_home,
        removed_dirs=[hermes_home / "git"],
        removed_portable_git=False,
    )
    assert removed == [f"{hermes_home}\\git\\cmd"]
    assert written == [f"{hermes_home}\\git-extra;{hermes_home}\\node;{hermes_home}\\bin"]


def test_junction_at_managed_path_blocks_checkout_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_cli.bundle_migration.git_safety as git_safety_mod

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    # Simulate a Windows directory junction (not a POSIX symlink, is_junction() == True).
    monkeypatch.setattr(git_safety_mod, "_is_link_or_junction", lambda p: p == source_root)
    state = inspect_git_state(source_root, hermes_home=hermes_home)
    assert state.safe_to_delete is False
    assert "symlinked_checkout" in state.keep_reasons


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


def test_empty_migrate_from_source_and_zero_commit_date_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hermes_cli.main import main as hermes_main

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    # Empty string to --migrate-from-source must NEVER fall through to ordinary uninstall.
    monkeypatch.setattr(sys, "argv", ["hermes", "uninstall", "--migrate-from-source", "", "--yes"])
    with pytest.raises(SystemExit) as exc1:
        hermes_main()
    assert exc1.value.code == 2
    assert "--migrate-from-source" in capsys.readouterr().err
    assert source_root.exists()

    # Explicitly supplied --bundle-commit-date 0 without --migrate-from-source must be rejected too.
    monkeypatch.setattr(sys, "argv", ["hermes", "uninstall", "--bundle-commit-date", "0", "--yes"])
    with pytest.raises(SystemExit) as exc2:
        hermes_main()
    assert exc2.value.code == 2
    assert "--bundle-commit-date" in capsys.readouterr().err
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


def test_module_cli_rejects_empty_source_root_without_deleting_default_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    from contextlib import redirect_stdout
    from hermes_cli.bundle_migration.__main__ import main as module_main

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = module_main(["migrate", "--source-root", "", "--yes", "--json"])
    assert rc == 2
    payload = json.loads(buf.getvalue())
    assert payload["ok"] is False
    assert payload["status"] == "refused"
    assert source_root.exists(), "empty --source-root must NEVER fall back to deleting default checkout"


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
    assert handoff_mod._verify_live_pid_matches_source(99123, spaced_source, spaced_home, "win32") is True
