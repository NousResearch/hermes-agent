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
    fake_home = tmp_path / "userhome"
    fake_home.mkdir()
    hermes_home = fake_home / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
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
    cmd_shim = bin_dir / "hermes.cmd"
    cmd_shim.write_text(
        f'@echo off\r\n"C:\\hermes\\tools\\python.exe" -I -c "import base64;exec(base64.b64decode(\'{b64}\'))" %*\r\n',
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
