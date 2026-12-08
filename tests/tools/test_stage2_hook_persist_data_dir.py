"""stage2 hook: HERMES_PERSIST_DATA_DIR moves the hermes home (/opt/data) onto persistent storage.

Runs the shipped block from docker/stage2-hook.sh under the hook's own ``set -eu``,
with /opt/data rewritten to a temp directory and ``as_hermes`` stubbed (no root here).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE2_HOOK = REPO_ROOT / "docker" / "stage2-hook.sh"
BLOCK_START = "# --- Keep the hermes user's home on persistent storage"
BLOCK_END = "# --- Fix ownership of data volume ---"


@pytest.fixture(scope="module")
def block() -> str:
    text = STAGE2_HOOK.read_text(encoding="utf-8")
    start = text.index(BLOCK_START)
    body = text[start : text.index(BLOCK_END, start)]
    assert "PERSIST_DATA_LINK=/opt/data\n" in body
    return body


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return tmp_path.resolve()  # the block insists on a canonical target


@pytest.fixture
def image_home(base: Path) -> Path:
    home = base / "opt" / "data"
    home.mkdir(parents=True)
    (home / ".bashrc").write_text("image bashrc\n", encoding="utf-8")
    (home / ".profile").write_text("image profile\n", encoding="utf-8")
    return home


def _run(block: str, link: Path, target: str | None, *, stubs: str = "", hermes_home: str | None = None):
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("sh not available")
    env_line = "" if target is None else f"HERMES_PERSIST_DATA_DIR='{target}'\n"
    script = (
        "set -eu\n"
        f"HERMES_HOME='{hermes_home or link}'\n"
        'as_hermes() { "$@"; }\n'
        f"{stubs}\n"
        f"{env_line}"
        + block.replace("PERSIST_DATA_LINK=/opt/data\n", f"PERSIST_DATA_LINK='{link}'\n")
        + 'echo "HERMES_HOME=$HERMES_HOME"\n'
    )
    return subprocess.run([shell, "-c", script], capture_output=True, text=True, check=False)


def _asides(link: Path) -> list[Path]:
    return sorted(link.parent.glob(link.name + ".image-*"))


def test_unset_is_a_no_op(block: str, image_home: Path) -> None:
    proc = _run(block, image_home, None)
    assert proc.returncode == 0, proc.stderr
    assert image_home.is_dir() and not image_home.is_symlink()
    assert proc.stderr == ""
    assert _asides(image_home) == []
    proc = _run(block, image_home, "")
    assert proc.returncode == 0 and not image_home.is_symlink()


def test_first_boot_seeds_target_and_links(block: str, image_home: Path, base: Path) -> None:
    target = base / "workspace" / "opt" / "data"
    proc = _run(block, image_home, str(target))
    assert proc.returncode == 0, proc.stderr
    assert image_home.is_symlink() and Path(image_home.readlink()) == target
    assert (target / ".bashrc").read_text(encoding="utf-8") == "image bashrc\n"
    [aside] = _asides(image_home)
    assert (aside / ".bashrc").exists(), "the image copy is kept aside, not deleted"
    # Later hook steps get the real path, so their symlink guards still pass.
    assert f"HERMES_HOME={target}" in proc.stdout


def test_saved_home_wins_and_only_missing_files_are_added(
    block: str, image_home: Path, base: Path,
) -> None:
    target = base / "workspace" / "opt" / "data"
    target.mkdir(parents=True)
    (target / ".bashrc").write_text("customer bashrc\n", encoding="utf-8")
    (target / "report.md").write_text("saved\n", encoding="utf-8")
    proc = _run(block, image_home, str(target))
    assert proc.returncode == 0, proc.stderr
    assert image_home.is_symlink()
    assert (target / ".bashrc").read_text(encoding="utf-8") == "customer bashrc\n"
    assert (target / "report.md").read_text(encoding="utf-8") == "saved\n"
    assert (target / ".profile").read_text(encoding="utf-8") == "image profile\n"


def test_merge_keeps_existing_directory_modes_and_adds_nested_entries(
    block: str, image_home: Path, base: Path,
) -> None:
    (image_home / ".config" / "app").mkdir(parents=True)
    (image_home / ".config" / "app" / "defaults").write_text("image\n", encoding="utf-8")
    (image_home / ".config" / "new").mkdir()
    image_home.chmod(0o700)
    (image_home / ".config").chmod(0o700)
    target = base / "workspace" / "opt" / "data"
    (target / ".config" / "app").mkdir(parents=True)
    target.chmod(0o750)
    (target / ".config").chmod(0o755)
    proc = _run(block, image_home, str(target))
    assert proc.returncode == 0, proc.stderr
    assert target.stat().st_mode & 0o777 == 0o750
    assert (target / ".config").stat().st_mode & 0o777 == 0o755
    assert (target / ".config" / "app" / "defaults").read_text(encoding="utf-8") == "image\n"
    assert (target / ".config" / "new").is_dir()


def test_second_boot_of_same_machine_is_idempotent(block: str, image_home: Path, base: Path) -> None:
    target = base / "workspace" / "opt" / "data"
    assert _run(block, image_home, str(target)).returncode == 0
    (target / "x").write_text("kept\n", encoding="utf-8")
    proc = _run(block, image_home, str(target))
    assert proc.returncode == 0, proc.stderr
    assert "already links to" in proc.stdout
    assert len(_asides(image_home)) == 1
    assert (target / "x").read_text(encoding="utf-8") == "kept\n"


def _assert_refused(proc: subprocess.CompletedProcess[str], link: Path, needle: str) -> None:
    assert proc.returncode == 0, proc.stderr
    assert needle in proc.stderr, proc.stderr
    assert link.is_dir() and not link.is_symlink()
    assert (link / ".bashrc").exists()
    assert _asides(link) == []
    assert f"HERMES_HOME={link}" in proc.stdout


def test_refuses_relative_path(block: str, image_home: Path) -> None:
    _assert_refused(_run(block, image_home, "workspace/opt/data"), image_home, "not an absolute path")


def test_refuses_target_inside_the_home(block: str, image_home: Path) -> None:
    _assert_refused(_run(block, image_home, f"{image_home}/persist"), image_home, f"inside {image_home}")


def test_refuses_dotdot_that_resolves_inside_the_home(block: str, image_home: Path, base: Path) -> None:
    sneaky = f"{base}/workspace/../opt/data/sub"
    _assert_refused(_run(block, image_home, sneaky), image_home, "not a canonical path")


def test_refuses_symlinked_target(block: str, image_home: Path, base: Path) -> None:
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    (base / "workspace").symlink_to(elsewhere, target_is_directory=True)
    proc = _run(block, image_home, f"{base}/workspace/opt/data")
    _assert_refused(proc, image_home, "not a canonical path")
    assert list(elsewhere.iterdir()) == []


def test_refuses_mounted_volume(block: str, image_home: Path, base: Path) -> None:
    target = base / "workspace" / "opt" / "data"
    proc = _run(block, image_home, str(target), stubs="mountpoint() { return 0; }")
    _assert_refused(proc, image_home, "is a mount point")
    assert not target.exists()


def test_refuses_when_parent_cannot_be_created(block: str, image_home: Path, base: Path) -> None:
    (base / "workspace").write_text("a file, not a dir\n", encoding="utf-8")
    proc = _run(block, image_home, f"{base}/workspace/opt/data")
    _assert_refused(proc, image_home, "cannot create the parent")


def test_failed_link_restores_the_home(block: str, image_home: Path, base: Path) -> None:
    target = base / "workspace" / "opt" / "data"
    proc = _run(block, image_home, str(target), stubs="ln() { return 1; }")
    _assert_refused(proc, image_home, "could not link")


def test_failed_move_leaves_the_home(block: str, image_home: Path, base: Path) -> None:
    target = base / "workspace" / "opt" / "data"
    proc = _run(block, image_home, str(target), stubs="mv() { return 1; }")
    _assert_refused(proc, image_home, "could not move")


def test_hook_path_drops_the_writable_home(tmp_path: Path) -> None:
    """Root runs the hook: a command saved in ~/.local/bin must not shadow the system one."""
    text = STAGE2_HOOK.read_text(encoding="utf-8")
    start = text.index("# --- Resolve commands only from root-owned directories ---")
    snippet = text[start : text.index("# Drop to hermes via", start)]
    script = (
        "set -eu\n"
        "HERMES_HOME=/srv/hermes\n"
        "PATH='/opt/hermes/bin:/opt/data/.local/bin:/srv/hermes/bin:/opt/data::rel/bin:/usr/bin:/bin'\n"
        + snippet
        + 'printf "%s" "$PATH"\n'
    )
    proc = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "/opt/hermes/bin:/usr/bin:/bin"
