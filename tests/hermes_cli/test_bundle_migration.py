"""Behavior tests for bundled desktop source-to-bundle migration (HACORE-860): core flow, git safety, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hermes_cli.bundle_migration import (
    assess_downgrade_risk,
    compare_versions,
    inspect_git_state,
    inspect_source_install,
    is_official_origin_url,
    migrate_from_source,
)
from tests.hermes_cli.bundle_migration_test_support import (
    _fake_bundle_root,
    _git,
    _init_source_repo,
    _record_source_python,
    _seed_hermes_home,
)


def test_desktop_switch_preserves_retained_install_channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hermes_cli.update_channel import install_id, read_channel_config, resolve_update_channel

    _, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    installs = {install_id(root): {"path": str(root), "channel": "main"}}
    (home / "config.yaml").write_text(json.dumps({"update": {"installs": installs}}), encoding="utf-8")
    assert resolve_update_channel(read_channel_config(home), root) == "main"

    result = migrate_from_source(hermes_home=home, source_root=root, delete_checkout=False, require_compatible=True)

    assert result.status == "switched_only"
    assert resolve_update_channel(read_channel_config(home), root) == "main"
    assert not result.pruned_config_keys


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
    assert inspection.git.keep_reasons
    assert not switched.warnings  # Keeping the folder as requested isn't a partial migration.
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



@pytest.mark.platforms("any")
def test_desktop_switch_preserves_separate_source_app_and_shared_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    app = fake_home / "Applications" / "Hermes.app"
    stamp = app / "Contents" / "Resources" / "install-stamp.json"
    stamp.parent.mkdir(parents=True)
    record = home / "desktop-installed-apps.json"
    build = home / "desktop-build-stamp.json"
    files = {
        stamp: {"payload": "bootstrap", "updateMechanism": "self", "commit": "b" * 40},
        record: {"apps": [str(app)]},
        build: {"root": str(tmp_path / "my-fork")},
    }
    for path, data in files.items():
        path.write_text(json.dumps(data), encoding="utf-8")

    result = migrate_from_source(
        hermes_home=home, source_root=root, platform="darwin", delete_checkout=False, require_compatible=True,
    )
    assert result.status == "switched_only"
    assert not result.removed_gui_leftovers
    for path, data in files.items():
        assert json.loads(path.read_text(encoding="utf-8")) == data


@pytest.mark.platforms("linux")
def test_desktop_switch_only_removes_generated_menu_entry_for_this_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import linux_desktop_entry as menu

    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_home / ".local" / "share"))
    entry = menu.desktop_entry_path()
    entry.parent.mkdir(parents=True)
    command = menu._quote_exec_arg(str(root / ".hermes" / "bin" / "hermes"))
    entry.write_text(menu.render_desktop_entry(f"{command} desktop", "hermes"), encoding="utf-8")
    other = entry.with_name(menu.LEGACY_DESKTOP_ENTRY_NAME)
    custom = menu.render_desktop_entry("/opt/fork/hermes desktop", str(menu.icon_path(root)))
    other.write_text(custom, encoding="utf-8")

    result = migrate_from_source(hermes_home=home, source_root=root, delete_checkout=False, require_compatible=True)
    assert result.status == "switched_only"
    assert not entry.exists()
    assert other.read_text(encoding="utf-8") == custom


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



@pytest.mark.platforms("posix")
def test_inspection_lists_another_users_launchers_for_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    link = fake_home / ".local" / "bin" / "hermes"
    link.parent.mkdir(parents=True)
    link.symlink_to(source_root / "hermes")
    forwarder = link.with_name("hermes-acp")
    forwarder.write_text(f'#!/bin/sh\nexec {link} acp "$@"\n', encoding="utf-8")
    other_uid = link.lstat().st_uid + 1
    monkeypatch.setattr(os, "geteuid", lambda: other_uid)

    shims = inspect_source_install(hermes_home, running_bundle_root=_fake_bundle_root(tmp_path)).cli_shims

    assert {str(link), str(forwarder)} <= set(shims)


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



@pytest.mark.platforms("linux", "macos")
def test_desktop_switch_keeps_path_only_command_in_new_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    (root / ".git" / "info" / "exclude").write_text("venv/\n", encoding="utf-8")
    command = root / "venv" / "bin" / "hermes"
    command.parent.mkdir(parents=True)
    command.write_text("#!/bin/sh\necho source\n", encoding="utf-8")
    command.chmod(0o755)
    (fake_home / ".bashrc").write_text(f'export PATH="{command.parent}:$PATH"\n', encoding="utf-8")

    def fresh_shell() -> str:
        return subprocess.check_output(
            ["/bin/bash", "--noprofile", "--norc", "-c", 'source "$HOME/.bashrc"; hermes'],
            env={"HOME": str(fake_home), "PATH": str(fake_home / "empty")}, text=True, timeout=10,
        ).strip()

    assert fresh_shell() == "source"
    result = migrate_from_source(hermes_home=home, source_root=root, delete_checkout=False, require_compatible=True)
    assert result.status == "switched_only"
    assert fresh_shell() == "source"


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("desktop", [True, False])
def test_switch_only_retains_node_and_user_tools_in_shell_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, desktop: bool,
) -> None:
    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    bashrc = fake_home / ".bashrc"
    fish = fake_home / ".config" / "fish" / "config.fish"
    fish.parent.mkdir(parents=True)
    tools = "$HOME/.hermes/hermes-agent/tools/bin"
    node = "$HOME/.hermes/node/bin"
    bashrc.write_text(f'export PATH="{tools}:{root}/venv/bin:{node}:$PATH"\n', encoding="utf-8")
    fish.write_text(f'fish_add_path {node} {root}/.hermes/bin {tools}\n', encoding="utf-8")
    original = bashrc.read_bytes(), fish.read_bytes()

    result = migrate_from_source(
        hermes_home=home, source_root=root, delete_checkout=False, require_compatible=desktop,
    )
    assert result.status == "switched_only"
    if desktop:
        assert (bashrc.read_bytes(), fish.read_bytes()) == original
    else:
        assert bashrc.read_text(encoding="utf-8") == f'export PATH="{tools}:{node}:$PATH"\n'
        assert fish.read_text(encoding="utf-8") == f"fish_add_path {node} {tools}\n"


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



@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("change", ["dirty", "fork"])
def test_desktop_rechecks_custom_checkout_before_force_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True)
    command = f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n'
    shim.write_text(command, encoding="utf-8")
    assert inspect_source_install(hermes_home).can_delete_checkout
    if change == "dirty":
        (source_root / "my_script.py").touch()
    else:
        _git(source_root, "remote", "set-url", "origin", "https://github.com/custom/hermes-agent.git")

    result = migrate_from_source(
        source_root=source_root, hermes_home=hermes_home, delete_checkout=False,
        require_compatible=True, force_stop=True,
    )
    assert result.status == "deferred"
    assert shim.read_text(encoding="utf-8") == command
    # An explicit CLI switch is still available to the owner of a custom install.
    assert migrate_from_source(source_root=source_root, hermes_home=hermes_home, delete_checkout=False).ok
    assert not shim.exists()


@pytest.mark.platforms("linux", "macos")
def test_desktop_refuses_unverified_when_existing_database_cannot_be_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True)
    command = f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n'
    shim.write_text(command, encoding="utf-8")
    db = sqlite3.connect(hermes_home / "state.db")
    try:
        db.executescript("CREATE TABLE schema_version (version INTEGER); INSERT INTO schema_version VALUES (999);")
        db.execute("BEGIN EXCLUSIVE")
        result = migrate_from_source(
            source_root=source_root, hermes_home=hermes_home, delete_checkout=False, require_compatible=True,
        )
        assert result.status == "refused"
        assert result.stop_class == "state_compat_unverified"
        assert shim.read_text(encoding="utf-8") == command
        # A dirty checkout still defers on checkout safety even when the database is locked.
        (source_root / "local_note.py").touch()
        dirty = migrate_from_source(
            source_root=source_root, hermes_home=hermes_home, delete_checkout=False, require_compatible=True,
        )
        assert dirty.status == "deferred"
    finally:
        db.close()
    assert inspect_source_install(hermes_home).downgrade_risk.schema_newer


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("stale", [False, True], ids=["desktop", "repair"])
def test_custom_link_inside_managed_venv_is_not_a_hermes_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool,
) -> None:
    from hermes_cli.bundle_migration.shim_repair import repair_dangling_source_shims
    from pm import environments

    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    target = root / "venv" / "bin" / "other-tool"
    if not stale:
        _init_source_repo(root)
        (root / ".git" / "info" / "exclude").write_text("venv/\n", encoding="utf-8")
        target.parent.mkdir(parents=True)
        target.write_text("#!/bin/sh\necho custom\n", encoding="utf-8")
        target.chmod(0o755)
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True)
    shim.symlink_to(target)
    payload = _fake_bundle_root(tmp_path).parent / "bin"
    payload.mkdir()
    (payload / "hermes").write_text("#!/bin/sh\necho bundled\n", encoding="utf-8")
    (payload / "hermes").chmod(0o755)
    monkeypatch.setattr(environments, "payload_command_dir", lambda _: payload)

    if stale:
        result = repair_dangling_source_shims(hermes_home=home)
    else:
        result = migrate_from_source(source_root=root, hermes_home=home, delete_checkout=False, require_compatible=True)
    assert shim.readlink() == target
    assert result.status == ("nothing_to_migrate" if stale else "deferred")


@pytest.mark.platforms("linux", "macos")
def test_desktop_switch_requires_a_working_posix_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pm import environments

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True)
    command = f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n'
    shim.write_text(command, encoding="utf-8")
    payload = _fake_bundle_root(tmp_path).parent / "bin"
    payload.mkdir(exist_ok=True)
    monkeypatch.setattr(environments, "payload_command_dir", lambda _: payload)
    launcher = payload / "hermes"
    launcher.write_text("#!/bin/sh\necho bundled\n", encoding="utf-8")
    launcher.chmod(0o644)

    def switch():
        return migrate_from_source(
            source_root=source_root, hermes_home=hermes_home, delete_checkout=False, require_compatible=True,
        )

    assert switch().status == "deferred"
    assert shim.read_text(encoding="utf-8") == command
    launcher.chmod(0o755)
    with monkeypatch.context() as blocked:
        def refuse_swap(*args):
            raise PermissionError("Cannot stage CLI link")

        blocked.setattr(os, "symlink", refuse_swap)
        assert not switch().ok
        assert shim.read_text(encoding="utf-8") == command
    assert switch().status == "switched_only"
    assert subprocess.check_output(["hermes"], env={"PATH": str(shim.parent)}, text=True).strip() == "bundled"


@pytest.mark.platforms("any")
def test_desktop_switch_checks_windows_alias_before_removing_source_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import _launchers, gateway_windows_store
    from hermes_cli.bundle_migration import cleanup
    from hermes_platform.resolver import windows_package

    _, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root)
    shim = hermes_home / "bin" / "hermes.cmd"
    shim.parent.mkdir()
    target = source_root / "venv" / "Scripts" / "hermes.exe"
    command = f'@echo off\n"{target}" %*\n'.encode()
    shim.write_bytes(command)
    console = {"LOCALAPPDATA": r"C:\Local", "PATH": r"C:\Tools", "PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    monkeypatch.setattr(_launchers, "_new_console_environment", lambda: console)
    monkeypatch.setenv("LOCALAPPDATA", console["LOCALAPPDATA"])
    monkeypatch.setattr(cleanup, "_clean_windows_source_env", lambda *a, **kw: [])
    monkeypatch.setattr(gateway_windows_store, "_alias_name", lambda: "hermes")
    monkeypatch.setattr(windows_package, "package_full_name", lambda *_: "Nous.Hermes_1.2.3.0_x64__abc123")
    apps = r"C:\Local\Microsoft\WindowsApps"
    private = apps + r"\Nous.Hermes_abc123\hermes.exe"
    shared = apps + r"\hermes.exe"
    links: dict[str, bytes] = {}
    monkeypatch.setattr(windows_package, "alias_present", lambda path: path in links)
    assert str(shim) in inspect_source_install(hermes_home, platform="win32").cli_shims

    def switch():
        return migrate_from_source(
            source_root=source_root, hermes_home=hermes_home, delete_checkout=False,
            confirmed_downgrade=True, platform="win32",
        )

    assert switch().status == "deferred"
    assert shim.read_bytes() == command
    links[private] = b"our package"
    assert switch().status == "deferred"  # WindowsApps missing from PATH
    assert shim.read_bytes() == command
    console["PATH"] = apps
    monkeypatch.setattr(windows_package, "_alias_payload", links.get)
    assert switch().status == "deferred"  # shared alias disabled
    links[shared] = b"another package"
    assert switch().status == "deferred"
    assert shim.read_bytes() == command
    links[shared] = links[private]
    assert switch().status == "switched_only"
    assert not shim.exists()


def _v0236_bootstrap(root: Path) -> str:
    # The -c argument from v0.23.6's mint_launcher (a6d60eda2aa6), with only the checkout path removed.
    fixture = Path(__file__).parents[1] / "fixtures" / "legacy_desktop" / "hermes-v0.23.6.txt"
    return fixture.read_text(encoding="utf-8").replace("__CHECKOUT_ROOT__", repr(str(root.resolve())))


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "v0.23.6"])
def test_desktop_switch_recognizes_generated_local_launchers_without_permitting_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool,
) -> None:
    from hermes_cli import _launchers
    from pm import environments

    fake_home, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    (root / ".git" / "info" / "exclude").write_text(".hermes/\n", encoding="utf-8")
    local = root / ".hermes" / "bin"
    local.mkdir(parents=True)
    commands = (*_launchers.WINDOWS_BIN_LAUNCHERS, "hermes-agent")
    python = _record_source_python(home)

    def mint_hermes(interpreter: Path) -> None:
        if legacy:
            assert _launchers._mint_shell_launcher("hermes", local, interpreter, _v0236_bootstrap(root))
        else:
            assert _launchers.mint_launcher("hermes", root, local, interpreter, None)

    mint_hermes(python)
    assert _launchers.mint_launcher("hermes-acp", root, local, python, None)
    user_bin = fake_home / ".local" / "bin"
    _launchers._publish_conveniences(root, user_bin, commands)
    payload = _fake_bundle_root(tmp_path).parent / "bin"
    payload.mkdir()
    for name in commands:
        (payload / name).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (payload / name).chmod(0o755)
    monkeypatch.setattr(environments, "payload_command_dir", lambda _: payload)

    def switch():
        return migrate_from_source(source_root=root, hermes_home=home, delete_checkout=False, require_compatible=True)

    note = local / "private.txt"
    note.touch()
    assert switch().status == "deferred"
    note.unlink()
    launcher = local / "hermes"
    original = launcher.read_bytes()
    launcher.write_bytes(original.replace(b"exec ", b"export CUSTOM=1\nexec ", 1))
    assert switch().status == "deferred"
    launcher.write_bytes(original.replace(b"import os, re, sys", b'import os, re, sys\nos.environ["CUSTOM"] = "1"'))
    assert switch().status == "deferred"
    mint_hermes(Path(sys.executable))
    assert switch().status == "deferred"
    launcher.write_bytes(original)
    assert not inspect_source_install(home).can_delete_checkout
    assert switch().status == "switched_only"
    assert all((user_bin / name).resolve() == payload / name for name in commands)
    assert (local / "hermes").is_file()


def _write_windows_launcher(launcher: Path, script: bytes, interpreter: Path) -> None:
    from zipfile import ZipFile

    from hermes_cli import _launchers

    if launcher.suffix == ".exe":
        launcher.write_bytes(f"MZ\0#!{interpreter} -I\n".encode())
        with ZipFile(launcher, "a") as archive:
            archive.writestr("__main__.py", script)
    else:
        launcher.write_text(_launchers._cmd_launcher_body(interpreter, script.decode("utf-8")), encoding="utf-8")


@pytest.mark.platforms("any")
def test_installer_desktop_output_allows_switch_but_never_checkout_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import _launchers, source_stamp, webapp
    from hermes_cli.bundle_migration import cleanup

    _, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    head = _init_source_repo(root)
    (root / ".git" / "info" / "exclude").write_text(
        ".hermes/\napps/desktop/release/\n.hermes-bootstrap-complete\ninstall-stamp.json\n"
        ".bytecode-fingerprint\n.bytecode-compiled\n"
        "hermes_cli/web_dist/\napps/desktop/dist-webapp/\n.web_ui_build.lock\n",
        encoding="utf-8",
    )
    local = root / ".hermes" / "bin"
    local.mkdir(parents=True)
    python = _record_source_python(home)
    script = _launchers._launcher_script("hermes", root, None).encode()
    for suffix in (".cmd", ".exe"):
        _write_windows_launcher(local / f"hermes{suffix}", script, python)
    app = root / "apps" / "desktop" / "release" / "win-unpacked"
    stamp = app / "resources" / "install-stamp.json"
    stamp.parent.mkdir(parents=True)
    exe = app / "Hermes.exe"
    exe.touch()
    receipt = root / source_stamp.BOOTSTRAP_RECEIPT
    built = {
        "commit": head, "dirty": False, "source": "local", "payload": "bootstrap",
        "distribution": "desktop-app", "updateMechanism": "self",
    }
    stamp.write_text(json.dumps(built), encoding="utf-8")
    monkeypatch.setattr(cleanup, "_clean_windows_source_env", lambda *a, **kw: [])

    def inspect():
        return inspect_git_state(root, hermes_home=home)

    assert not inspect().safe_to_switch
    receipt.write_text(json.dumps({"schemaVersion": 1, "pinnedCommit": head}), encoding="utf-8-sig")
    state = inspect()
    assert state.safe_to_switch and not state.safe_to_delete
    assert source_stamp.write_source_stamp(root)
    (root / ".bytecode-fingerprint").write_text(f"git:refs/heads/main:{head}", encoding="utf-8-sig")
    (root / ".bytecode-compiled").write_text(f"cpython-314:git:refs/heads/main:{head}", encoding="utf-8-sig")
    assert inspect().safe_to_switch
    (root / ".bytecode-compiled").write_text("tampered", encoding="utf-8-sig")
    assert not inspect().safe_to_switch
    (root / ".bytecode-compiled").write_text(f"cpython-314:git:refs/heads/main:{head}", encoding="utf-8-sig")
    assert inspect().safe_to_switch
    for product, path in (("web", "hermes_cli/web_dist"), ("webapp", "apps/desktop/dist-webapp")):
        output = root / path
        (output / "assets").mkdir(parents=True)
        (output / "assets" / "bundle.js").write_bytes(b"ready")
        (output / "index.html").write_bytes(b"<html></html>")
        (output / ".hermes-product").write_bytes(b"hermes-frontend-product-v1\n")
        assert not inspect().safe_to_switch
        # recordProduct() from scripts/build/freshness.mjs on the two files above.
        receipt_data = {
            "schema": 1, "product": product,
            "outputHash": "13265124561f6a0d178d5de322bf8aa19055dc5c7ac99344ac10f1c113859010",
        }
        encoding = "utf-8-sig" if product == "web" else "utf-8"
        (output / "hermes-build.json").write_text(json.dumps(receipt_data), encoding=encoding)
        assert inspect().safe_to_switch
        (output / "assets" / "._bundle.js").write_bytes(b"AppleDouble metadata")
        assert inspect().safe_to_switch
        (output / "assets" / "bundle.js").write_bytes(b"edited")
        assert not inspect().safe_to_switch
        (output / "assets" / "bundle.js").write_bytes(b"ready")
    lock = root / ".web_ui_build.lock"
    with webapp._exclusive_build_lock(lock):
        assert not inspect().safe_to_switch
    assert lock.read_bytes() == b""
    assert inspect().safe_to_switch
    lock.write_bytes(b"custom")
    assert not inspect().safe_to_switch
    lock.write_bytes(b"")
    for mismatch in ({"dirty": True}, {"commit": "0" * 40}):
        stamp.write_text(json.dumps({**built, **mismatch}), encoding="utf-8")
        assert not inspect().safe_to_switch
    stamp.write_text(json.dumps(built), encoding="utf-8")
    note = app.parent / "notes.txt"
    note.touch()
    assert not inspect().safe_to_switch
    note.unlink()
    assert not inspect().safe_to_delete
    result = migrate_from_source(
        source_root=root, hermes_home=home, platform="win32", delete_checkout=False, require_compatible=True,
    )
    assert result.status == "switched_only" and exe.is_file()


@pytest.mark.platforms("any")
@pytest.mark.parametrize("stale", [False, True], ids=["desktop", "repair"])
def test_windows_alias_replaces_only_verified_source_launchers_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool,
) -> None:
    import ntpath

    from hermes_cli import _launchers, gateway_windows_store
    from hermes_cli.bundle_migration import cleanup, shim_repair
    from hermes_platform.resolver import windows_package

    _, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    if not stale:
        _init_source_repo(root)
    python = _record_source_python(home)
    script = _launchers._launcher_script("hermes", root, None).encode()
    folder = home / "bin"
    folder.mkdir()
    exe, cmd = folder / "hermes.exe", folder / "hermes.cmd"
    _write_windows_launcher(exe, script, python)
    _write_windows_launcher(cmd, script, python)
    private = r"C:\Local\Microsoft\WindowsApps\Nous.Hermes_abc123"
    console = {"LOCALAPPDATA": r"C:\Local", "PATH": f"{folder};{private}"}
    monkeypatch.setattr(_launchers, "_new_console_environment", lambda: console)
    monkeypatch.setattr(cleanup, "_clean_windows_source_env", lambda *a, **kw: [])
    monkeypatch.setattr(gateway_windows_store, "_alias_name", lambda: "hermes")
    monkeypatch.setattr(windows_package, "package_full_name", lambda *_: "Nous.Hermes_1.2.3.0_x64__abc123")
    monkeypatch.setattr(windows_package, "alias_present", lambda path: path == private + r"\hermes.exe")
    # Map the console's source bin to the temporary filesystem, including drive-less POSIX paths.
    source_bin = ntpath.normpath(folder)
    isabs = ntpath.isabs
    monkeypatch.setattr(ntpath, "isabs", lambda path: path == source_bin or isabs(path))
    monkeypatch.setattr(
        ntpath, "lexists", lambda path: ntpath.dirname(path) == source_bin and (folder / ntpath.basename(path)).exists(),
    )

    def switch():
        if stale:
            return shim_repair.repair_dangling_source_shims(hermes_home=home, platform="win32")
        return migrate_from_source(
            source_root=root, hermes_home=home, platform="win32", delete_checkout=False, require_compatible=True,
        )

    other = folder / "hermes.bat"
    other.touch()
    assert not switch().ok and exe.exists() and cmd.exists()
    other.unlink()
    _write_windows_launcher(cmd, script + b"\nprint('custom')\n", python)
    edited = cmd.read_bytes()
    assert not switch().ok and exe.exists() and cmd.read_bytes() == edited
    _write_windows_launcher(cmd, script, python)
    result = switch()
    assert result.ok, result.error
    assert not exe.exists() and not cmd.exists()


@pytest.mark.platforms("any")
@pytest.mark.parametrize("suffix", [".cmd", ".exe"])
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "v0.23.6"])
def test_desktop_switch_verifies_windows_user_bin_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, legacy: bool,
) -> None:
    from hermes_cli import _launchers
    from hermes_cli.bundle_migration import cleanup, shim_repair

    _, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    (root / ".git" / "info" / "exclude").write_text(".hermes/\n", encoding="utf-8")
    monkeypatch.setattr(shim_repair, "bundled_cli_unavailable_reason", lambda *_: None)
    monkeypatch.setattr(cleanup, "_clean_windows_source_env", lambda *a, **kw: [])
    python = _record_source_python(home)
    script = (_v0236_bootstrap(root) if legacy else _launchers._launcher_script("hermes", root, None)).encode()
    user = home / "bin" / f"hermes{suffix}"
    local = root / ".hermes" / "bin" / user.name
    user.parent.mkdir()
    local.parent.mkdir(parents=True)
    _write_windows_launcher(local, script, python)

    def switch():
        return migrate_from_source(
            source_root=root, hermes_home=home, platform="win32", delete_checkout=False, require_compatible=True,
        )

    modified = script.replace(b"import os, re, sys", b'import os, re, sys\nos.environ["CUSTOM"] = "1"')
    for body, interpreter in ((script, tmp_path / "other" / "python.exe"), (modified, python)):
        _write_windows_launcher(user, body, interpreter)
        original = user.read_bytes()
        assert switch().status == "deferred"
        assert user.read_bytes() == original
    _write_windows_launcher(user, script, python)
    assert switch().status == "switched_only"
    assert local.is_file() and not user.exists()


@pytest.mark.parametrize("suffix", [".cmd", ".exe"])
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "v0.23.6"])
def test_desktop_switch_requires_unmodified_windows_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str, legacy: bool,
) -> None:
    from hermes_cli import _launchers

    _, home = _seed_hermes_home(tmp_path, monkeypatch)
    root = home / "hermes-agent"
    _init_source_repo(root)
    (root / ".git" / "info" / "exclude").write_text(".hermes/\n", encoding="utf-8")
    launcher = root / ".hermes" / "bin" / f"hermes{suffix}"
    launcher.parent.mkdir(parents=True)
    generated = (_v0236_bootstrap(root) if legacy else _launchers._launcher_script("hermes", root, None)).encode()

    python = _record_source_python(home)

    def eligible(script: bytes, interpreter: Path = python) -> bool:
        _write_windows_launcher(launcher, script, interpreter)
        git = inspect_source_install(home).git
        assert git is not None
        return git.safe_to_switch

    assert eligible(generated)
    assert not eligible(generated.replace(b"import os, re, sys", b'import os, re, sys\nos.environ["CUSTOM"] = "1"'))
    assert not eligible(generated, tmp_path / "custom.exe")
    (home / "tools" / "facts.json").unlink()
    assert not eligible(generated)


@pytest.mark.platforms("linux", "macos")
def test_automatic_switch_rechecks_compatibility_before_removing_launchers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hermes_cli.bundle_migration.__main__ import main as module_main

    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / "hermes-agent"
    _init_source_repo(source_root, version="0.24.0")
    shim = fake_home / ".local" / "bin" / "hermes"
    shim.parent.mkdir(parents=True)
    command = f'#!/bin/sh\nexec "{source_root}/.hermes/bin/hermes" "$@"\n'
    shim.write_text(command, encoding="utf-8")
    opts = ["--source-root", str(source_root), "--bundle-version", "0.25.0", "--json"]
    assert module_main(["inspect", *opts]) == 0
    inspection = json.loads(capsys.readouterr().out)
    assert not inspection["downgrade_risk"]["schema_newer"]
    assert str(shim) in inspection["cli_shims"]

    # Another client updates the database while Desktop is preparing the payload.
    db = sqlite3.connect(hermes_home / "state.db")
    try:
        db.executescript("CREATE TABLE schema_version (version INTEGER); INSERT INTO schema_version VALUES (999);")
    finally:
        db.close()

    args = ["migrate", *opts, "--yes", "--keep-checkout", "--force-stop"]
    assert module_main([*args, "--require-compatible"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "refused" and "schema v999" in result["error"]
    assert shim.read_text(encoding="utf-8") == command
    assert source_root.is_dir()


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

