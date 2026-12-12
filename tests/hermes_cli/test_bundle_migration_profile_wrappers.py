"""Generated named-profile wrappers follow the stable CLI after an accepted source switch."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import stat
import sys

import pytest

from hermes_cli.bundle_migration import migrate_from_source
from hermes_cli.bundle_migration.profile_wrappers import _replace_atomically, repoint_source_profile_wrappers
from tests.hermes_cli.bundle_migration_test_support import (
    _fake_bundle_root,
    _init_source_repo,
    _seed_hermes_home,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX profile wrappers")


def _generated(exe: Path, profile: str) -> str:
    # Byte-for-byte what hermes_cli.profiles.create_wrapper_script writes on POSIX.
    return f'#!/bin/sh\nexec {shlex.quote(str(exe))} -p {profile} "$@"\n'


def _profile(hermes_home: Path, name: str) -> None:
    home = hermes_home / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")


def _wrapper(bin_dir: Path, alias: str, text: str) -> Path:
    path = bin_dir / alias
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def _bundled_cli(tmp_path: Path) -> Path:
    # Same layout as the running bundle: <...>/agent-payload/bin/hermes next to the repo root.
    payload = tmp_path / "Applications" / "Hermes Agent.app" / "Contents" / "Resources" / "agent-payload"
    root = payload / "hermes-agent" if (payload / "hermes-agent").exists() else _fake_bundle_root(tmp_path)
    command = root.parent / "bin" / "hermes"
    command.parent.mkdir(parents=True, exist_ok=True)
    command.write_text("#!/bin/sh\necho bundle\n", encoding="utf-8")
    command.chmod(0o755)
    return command


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, source_name: str = "hermes-agent"):
    fake_home, hermes_home = _seed_hermes_home(tmp_path, monkeypatch)
    source_root = hermes_home / source_name
    _init_source_repo(source_root)
    source_exe = source_root / ".hermes" / "bin" / "hermes"
    source_exe.parent.mkdir(parents=True)
    source_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    source_exe.chmod(0o755)
    bin_dir = fake_home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    _profile(hermes_home, "qa100-work")
    return fake_home, hermes_home, source_root, source_exe, bin_dir


def test_accepted_switch_repoints_generated_profile_wrappers_to_stable_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    _profile(hermes_home, "coder")
    main = _wrapper(bin_dir, "qa100-work", _generated(source_exe, "qa100-work"))
    custom = _wrapper(bin_dir, "cx", _generated(source_exe, "coder"))  # custom alias name
    bundled = _bundled_cli(tmp_path)

    result = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundled.parent.parent / "hermes-agent",
        delete_checkout=False,
        platform="linux",
        bundled_cli_fn=lambda: bundled,
    )

    assert result.ok is True and result.status == "switched_only"
    stable = fake_home / ".local" / "bin" / "hermes"
    assert main.read_text(encoding="utf-8") == _generated(stable, "qa100-work")
    assert custom.read_text(encoding="utf-8") == _generated(stable, "coder")
    assert stat.S_IMODE(main.stat().st_mode) == 0o755
    assert sorted(result.repointed_profile_wrappers) == sorted([str(main), str(custom)])
    assert result.to_dict()["repointed_profile_wrappers"] == list(result.repointed_profile_wrappers)
    assert source_root.exists()
    assert not list(bin_dir.glob(".*hermes-repoint*"))
    # The absent stable command is linked to the bundle so the aliases work before Desktop runs.
    assert os.readlink(stable) == str(bundled)


def test_quoted_source_path_is_parsed_and_repointed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home, hermes_home, _, _, bin_dir = _setup(tmp_path, monkeypatch)
    spaced_root = tmp_path / "my src" / "hermes-agent"
    spaced_exe = spaced_root / ".hermes" / "bin" / "hermes"
    text = _generated(spaced_exe, "qa100-work")
    assert "'" in text
    wrapper = _wrapper(bin_dir, "qa100-work", text)
    warnings: list[str] = []

    rewritten = repoint_source_profile_wrappers(
        source_root=spaced_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=warnings
    )

    assert rewritten == [str(wrapper)]
    assert wrapper.read_text(encoding="utf-8") == _generated(fake_home / ".local" / "bin" / "hermes", "qa100-work")


def test_foreign_edited_and_linked_scripts_are_never_rewritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    other_exe = tmp_path / "other-checkout" / ".hermes" / "bin" / "hermes"
    cases = {
        "commented": "#!/bin/sh\n# mine\n" + _generated(source_exe, "qa100-work").split("\n", 1)[1],
        "extra-args": f'#!/bin/sh\nexec {source_exe} -p qa100-work --yolo "$@"\n',
        "other-checkout": _generated(other_exe, "qa100-work"),
        "missing-profile": _generated(source_exe, "ghost"),
        "trailing": _generated(source_exe, "qa100-work") + "echo done\n",
        "not-hermes": _generated(source_exe.with_name("python"), "qa100-work"),
    }
    paths = {alias: _wrapper(bin_dir, alias, text) for alias, text in cases.items()}
    target = tmp_path / "real-wrapper"
    target.write_text(_generated(source_exe, "qa100-work"), encoding="utf-8")
    link = bin_dir / "linked"
    link.symlink_to(target)
    warnings: list[str] = []

    rewritten = repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=warnings
    )

    assert rewritten == []
    for alias, path in paths.items():
        assert path.read_text(encoding="utf-8") == cases[alias]
    assert link.is_symlink() and target.read_text(encoding="utf-8") == _generated(source_exe, "qa100-work")


def test_removed_alias_is_not_recreated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, _, bin_dir = _setup(tmp_path, monkeypatch)
    warnings: list[str] = []

    assert repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=warnings
    ) == []
    assert not (bin_dir / "qa100-work").exists()


def test_without_a_bundled_cli_wrappers_stay_on_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, _source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    text = _generated(source_exe, "qa100-work")
    wrapper = _wrapper(bin_dir, "qa100-work", text)

    result = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=_fake_bundle_root(tmp_path),
        delete_checkout=False,
        platform="linux",
        bundled_cli_fn=lambda: None,
    )

    assert result.ok is True
    assert wrapper.read_text(encoding="utf-8") == text
    assert result.repointed_profile_wrappers == ()
    assert any("qa100-work" in w and "no bundled hermes" in w for w in result.warnings)


def test_stable_cli_still_resolving_into_source_keeps_wrappers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    text = _generated(source_exe, "qa100-work")
    wrapper = _wrapper(bin_dir, "qa100-work", text)
    stable = bin_dir / "hermes"
    stable.symlink_to(source_exe)
    via_shim = _wrapper(bin_dir, "via-shim", _generated(stable, "qa100-work"))
    warnings: list[str] = []

    assert repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=warnings
    ) == []
    assert wrapper.read_text(encoding="utf-8") == text
    assert any(str(wrapper) in warning for warning in warnings)
    assert all(str(via_shim) not in warning for warning in warnings)


def test_refused_migration_leaves_wrappers_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    text = _generated(source_exe, "qa100-work")
    wrapper = _wrapper(bin_dir, "qa100-work", text)
    (source_root / "dirty.txt").write_text("x\n", encoding="utf-8")

    refused = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=_fake_bundle_root(tmp_path),
        delete_checkout=True,
        platform="linux",
        bundled_cli_fn=lambda: _bundled_cli(tmp_path),
    )

    assert refused.ok is False and refused.status == "refused"
    assert wrapper.read_text(encoding="utf-8") == text


def test_concurrent_edit_is_kept_and_reported(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "qa100-work"
    wrapper.write_text("edited by user\n", encoding="utf-8")

    error = _replace_atomically(wrapper, "original\n", "new\n")

    assert error and "changed" in error
    assert wrapper.read_text(encoding="utf-8") == "edited by user\n"
    assert [p.name for p in bin_dir.iterdir()] == ["qa100-work"]


def test_custom_or_foreign_stable_command_keeps_wrappers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    bundled = _bundled_cli(tmp_path)
    text = _generated(source_exe, "qa100-work")
    stable = bin_dir / "hermes"
    via_shim = _wrapper(bin_dir, "via-shim", _generated(stable, "qa100-work"))
    other = tmp_path / "other" / ".hermes" / "bin" / "hermes"
    other.parent.mkdir(parents=True)
    other.write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    other.chmod(0o755)
    for make in (
        lambda: _wrapper(bin_dir, "hermes", "#!/bin/sh\necho custom\n"),  # custom script
        lambda: stable.symlink_to(other),  # another install's launcher
    ):
        make()
        before = os.readlink(stable) if stable.is_symlink() else stable.read_text(encoding="utf-8")
        wrapper = _wrapper(bin_dir, "qa100-work", text)
        warnings: list[str] = []

        assert repoint_source_profile_wrappers(
            source_root=source_root, hermes_home=hermes_home, bundled_cli=bundled, warnings=warnings,
            removed_shims=[str(bin_dir / "hermes-agent")],
        ) == []
        assert wrapper.read_text(encoding="utf-8") == text
        assert (os.readlink(stable) if stable.is_symlink() else stable.read_text(encoding="utf-8")) == before
        assert any("does not launch the bundled hermes" in w for w in warnings)
        assert all(str(via_shim) not in warning for warning in warnings)
        assert via_shim.read_text(encoding="utf-8") == _generated(stable, "qa100-work")
        stable.unlink()


def test_existing_bundled_stable_link_is_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    bundled = _bundled_cli(tmp_path)
    stable = bin_dir / "hermes"
    stable.symlink_to(bundled)
    wrapper = _wrapper(bin_dir, "qa100-work", _generated(source_exe, "qa100-work"))

    assert repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=bundled, warnings=[]
    ) == [str(wrapper)]
    assert wrapper.read_text(encoding="utf-8") == _generated(stable, "qa100-work")
    assert os.readlink(stable) == str(bundled)


def test_nested_worktree_and_backup_filenames_are_not_owned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    nested = source_root / ".worktrees" / "dev" / ".hermes" / "bin" / "hermes"
    cases = {
        "nested": _generated(nested, "qa100-work"),
        "deep": _generated(source_root / "tools" / "bin" / "hermes", "qa100-work"),
        "work.bak": _generated(source_exe, "qa100-work"),
        "Work": _generated(source_exe, "qa100-work"),
    }
    paths = {alias: _wrapper(bin_dir, alias, text) for alias, text in cases.items()}
    warnings: list[str] = []

    assert repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=warnings
    ) == []
    for alias, path in paths.items():
        assert path.read_text(encoding="utf-8") == cases[alias]
    assert not (bin_dir / "hermes").exists()  # nothing owned, so no stable link is created


def test_venv_launchers_of_the_source_root_are_owned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, hermes_home, source_root, _, bin_dir = _setup(tmp_path, monkeypatch)
    a = _wrapper(bin_dir, "qa100-work", _generated(source_root / "venv" / "bin" / "hermes", "qa100-work"))
    b = _wrapper(bin_dir, "w2", _generated(source_root / ".venv" / "bin" / "hermes", "qa100-work"))

    assert sorted(repoint_source_profile_wrappers(
        source_root=source_root, hermes_home=hermes_home, bundled_cli=_bundled_cli(tmp_path), warnings=[]
    )) == sorted([str(a), str(b)])


@pytest.mark.parametrize("via_shim", [False, True])
def test_cli_only_migration_leaves_working_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, via_shim: bool
) -> None:
    # Source shim ~/.local/bin/hermes -> checkout launcher is removed by the switch; the aliases
    # must still run (via a fresh bundled link) without Desktop provisioning anything.
    import subprocess

    from hermes_cli.profiles import create_wrapper_script

    _, hermes_home, _source_root, source_exe, bin_dir = _setup(tmp_path, monkeypatch)
    stable = bin_dir / "hermes"
    stable.symlink_to(source_exe)
    bundled = _bundled_cli(tmp_path)
    with monkeypatch.context() as env:
        env.setenv("PATH", str(bin_dir if via_shim else source_exe.parent))
        wrapper = create_wrapper_script("qa100-work")
    assert wrapper is not None
    assert wrapper.read_text(encoding="utf-8") == _generated(stable if via_shim else source_exe, "qa100-work")
    before = wrapper.stat()
    assert subprocess.run([str(wrapper)], timeout=10, check=False).returncode == 0
    monkeypatch.setattr(
        "hermes_cli.bundle_migration.launchers._candidate_shim_paths", lambda *a, **k: [stable]
    )

    result = migrate_from_source(
        hermes_home=hermes_home,
        running_bundle_root=bundled.parent.parent / "hermes-agent",
        delete_checkout=False,
        platform="linux",
        bundled_cli_fn=lambda: bundled,
    )

    assert result.ok is True and result.status == "switched_only"
    assert str(stable) in result.removed_shims
    run = subprocess.run([str(wrapper)], capture_output=True, text=True, timeout=10, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "bundle"
    assert os.readlink(stable) == str(bundled)
    assert wrapper.read_text(encoding="utf-8") == _generated(stable, "qa100-work")
    assert result.repointed_profile_wrappers == (() if via_shim else (str(wrapper),))
    if via_shim:
        assert wrapper.stat().st_ino == before.st_ino
