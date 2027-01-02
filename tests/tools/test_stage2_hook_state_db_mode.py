"""Container start leaves every state.db owner-only, including one no process opens on that boot."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

STAGE2_HOOK = Path(__file__).resolve().parents[2] / "docker" / "stage2-hook.sh"
STORE_FILES = ("state.db", "state.db-wal", "state.db-shm")


def _boot_permission_steps(home: Path, tmp_path: Path, *, chown: str = ":") -> str:
    """Run the hook's own path guards and its secret-file permission steps on *home*; returns stdout."""
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("sh not available")
    text = STAGE2_HOOK.read_text(encoding="utf-8")
    guards = re.search(r"(?ms)^path_has_symlink_component\(\) \{.*?(?=^chown_hermes_tree\(\) \{)", text)
    steps = re.search(r"(?ms)^# \.env holds API keys and secrets.*?(?=^# --- Grant the gateway access)", text)
    assert guards and steps, "stage2-hook.sh lost its path guards or its secret-file permission steps"
    script = tmp_path / "harness.sh"
    script.write_text(
        f"set -eu\numask 022\nHERMES_HOME='{home}'\nchown() {{ {chown}; }}\n"
        f"{guards.group(0)}\n{steps.group(0)}\necho BOOT_CONTINUES\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sh, str(script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "BOOT_CONTINUES" in proc.stdout
    return proc.stdout


def _loose(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    path.chmod(0o664)
    return path


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def test_loose_stores_are_owner_only_at_root_and_in_every_profile(tmp_path: Path) -> None:
    home = tmp_path / "my home"
    stores = [_loose(d / name) for d in (home, home / "profiles" / "idle") for name in STORE_FILES]
    unrelated = _loose(home / "notes.txt")

    out = _boot_permission_steps(home, tmp_path, chown='echo "CHOWN $*"')

    assert [line for line in out.splitlines() if line.startswith("CHOWN")] == [f"CHOWN hermes:hermes {p}" for p in stores]
    assert {str(p.relative_to(home)): oct(_mode(p)) for p in stores} == {
        str(p.relative_to(home)): "0o600" for p in stores
    }
    assert _mode(unrelated) == 0o664


def test_fresh_volume_without_stores_or_profiles_boots(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    out = _boot_permission_steps(home, tmp_path, chown="echo CHOWN")
    assert "CHOWN" not in out
    assert list(home.iterdir()) == []


def test_linked_store_target_keeps_its_mode(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / "profiles" / "linked").mkdir(parents=True)
    target = _loose(tmp_path / "elsewhere" / "state.db")
    (home / "profiles" / "linked" / "state.db").symlink_to(target)

    out = _boot_permission_steps(home, tmp_path)

    assert _mode(target) == 0o664
    assert "refusing chown/chmod through symlinked path" in out


def test_store_that_cannot_be_handed_to_hermes_stays_reachable(tmp_path: Path) -> None:
    """Without the chown (rootless container), 0600 would leave the store to its current owner only."""
    home = tmp_path / "home"
    store = _loose(home / "state.db")
    _boot_permission_steps(home, tmp_path, chown="return 1")
    assert _mode(store) == 0o664
