"""setup-hermes.sh stages the pinned uv without destroying the installed one (#178433).

The installer used to ``rm -rf`` the store entry before moving the freshly staged
uv into it, so a failed or interrupted ``mv`` lost the previous install. The tests
run the real script against a local fixture tarball and assert the swap restores
the prior entry when the replacement move fails.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("linux")

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = REPO_ROOT / "setup-hermes.sh"

TARGET = "linux-arm64" if platform.machine().lower() in {"arm64", "aarch64"} else "linux-x64"

# Answers the installer's version probe, then fails the python install step so
# the script stops right after staging uv (no venv, no network).
UV_SHIM = """#!/bin/sh
case "$1" in
  --version) echo 'uv 0.0.0'; exit 0 ;;
  *) echo "uv shim: unsupported $*" >&2; exit 1 ;;
esac
"""


def test_setup_hermes_script_is_valid_shell():
    result = subprocess.run(["bash", "-n", str(SETUP_SCRIPT)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def _uv_tarball(path: Path) -> str:
    """A uv-shaped release tarball (one wrapping dir) and its sha256."""
    with tarfile.open(path, "w:gz") as tf:
        for name, data in (("uv-fixture/", None), ("uv-fixture/uv", UV_SHIM.encode())):
            member = tarfile.TarInfo(name.rstrip("/"))
            if data is None:
                member.type, member.mode = tarfile.DIRTYPE, 0o755
                tf.addfile(member)
            else:
                member.size, member.mode = len(data), 0o755
                tf.addfile(member, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A checkout carrying the installer plus a local pinned-uv artifact and curl stub."""
    archive = tmp_path / "uv.tar.gz"
    digest = _uv_tarball(archive)
    checkout = tmp_path / "checkout"
    (checkout / "pm").mkdir(parents=True)
    shutil.copy2(SETUP_SCRIPT, checkout / "setup-hermes.sh")
    shutil.copy2(REPO_ROOT / "pm" / "artifact-mirror.json", checkout / "pm" / "artifact-mirror.json")
    artifact = {"sha256": digest, "url": "https://example.invalid/uv.tar.gz"}
    lock = {
        "packages": {
            "python": {"version": "3.11.0"},
            "uv": {"artifacts": {f"linux-{a}": artifact for a in ("arm64", "x64")}, "version": "0.0.0"},
        }
    }
    (checkout / "pm" / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    shims = tmp_path / "shims"
    shims.mkdir()
    # The installer streams curl to stdout (`> "$archive"`), never `-o`.
    curl = shims / "curl"
    curl.write_text(f'#!/bin/sh\nexec cat {shlex.quote(str(archive))}\n', encoding="utf-8")
    curl.chmod(0o755)
    return checkout, shims, tmp_path / "store"


def _run(checkout: Path, shims: Path, store: Path, tmp_path: Path,
         extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "HERMES_RUNTIME_DIR": str(store),
        "HERMES_HOME": str(tmp_path / "home"),
        "PATH": f"{shims}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        **(extra_env or {}),
    }
    return subprocess.run(["bash", str(checkout / "setup-hermes.sh")], capture_output=True, text=True,
                          env=env, timeout=120, check=False)


def test_staging_replaces_existing_entry_without_leftovers(tmp_path: Path) -> None:
    checkout, shims, store = _fixture(tmp_path)
    entry = store / f"uv-0.0.0-{TARGET}"
    entry.mkdir(parents=True)
    (entry / "keep.txt").write_text("stale partial install", encoding="utf-8")

    result = _run(checkout, shims, store, tmp_path)

    assert "uv installed" in result.stdout, result.stdout + result.stderr
    assert (entry / "uv").is_file()
    assert not (entry / "keep.txt").exists()
    assert list(store.glob(".bootstrap-*")) == []


def test_failed_swap_restores_previous_entry(tmp_path: Path) -> None:
    checkout, shims, store = _fixture(tmp_path)
    entry = store / f"uv-0.0.0-{TARGET}"
    entry.mkdir(parents=True)
    keep = entry / "keep.txt"
    keep.write_text("previous install", encoding="utf-8")

    # Fail only the staged-entry move; the move-aside/restore pair must still work.
    real_mv = shutil.which("mv")
    assert real_mv
    mv = shims / "mv"
    mv.write_text(
        "#!/bin/sh\nprev=\n"
        'for a in "$@"; do\n'
        '  if [ "$a" = "$HERMES_TEST_SWAP_DEST" ]; then\n'
        '    case "$prev" in */entry) exit 1 ;; esac\n'
        "  fi\n"
        "  prev=$a\n"
        "done\n"
        f'exec {shlex.quote(real_mv)} "$@"\n',
        encoding="utf-8",
    )
    mv.chmod(0o755)

    result = _run(checkout, shims, store, tmp_path, {"HERMES_TEST_SWAP_DEST": str(entry)})

    assert result.returncode != 0, result.stdout + result.stderr
    assert keep.read_text(encoding="utf-8") == "previous install"
    assert not (entry / "uv").exists()
    assert list(store.glob(".bootstrap-*")) == []
