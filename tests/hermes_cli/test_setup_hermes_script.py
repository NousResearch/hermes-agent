import hashlib
import io
import json
import os
import platform
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile


REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = REPO_ROOT / "setup-hermes.sh"


def _host_target() -> str:
    sys_name = platform.system()
    if sys_name == "Linux":
        os_name = "linux"
    elif sys_name == "Darwin":
        os_name = "darwin"
    else:
        raise RuntimeError(f"unsupported OS: {sys_name}")
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        arch = "arm64"
    elif machine in ("x86_64", "amd64"):
        arch = "x64"
    else:
        raise RuntimeError(f"unsupported arch: {machine}")
    return f"{os_name}-{arch}"


def _make_uv_archive(path: Path) -> str:
    payload = b"#!/bin/sh\necho 'uv 0.0.0'\n"
    with tarfile.open(path, "w:gz") as tf:
        for name, data in (("uv-fixture/", None), ("uv-fixture/uv", payload)):
            member = tarfile.TarInfo(name.rstrip("/"))
            if data is None:
                member.type, member.mode = tarfile.DIRTYPE, 0o755
                tf.addfile(member)
            else:
                member.size, member.mode = len(data), 0o755
                tf.addfile(member, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_fixture(tmp_path: Path):
    target = _host_target()
    checkout = tmp_path / "checkout"
    (checkout / "pm").mkdir(parents=True)
    shutil.copy2(SETUP_SCRIPT, checkout / "setup-hermes.sh")
    shutil.copy2(REPO_ROOT / "pm" / "artifact-mirror.json", checkout / "pm" / "artifact-mirror.json")
    archive = tmp_path / "uv.tar.gz"
    digest = _make_uv_archive(archive)
    artifact = {"sha256": digest, "url": "https://example.invalid/uv.tar.gz"}
    lock = {
        "packages": {
            "python": {"version": "3.11.0"},
            "uv": {"artifacts": {target: artifact}, "version": "0.0.0"},
        }
    }
    (checkout / "pm" / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")

    shims = tmp_path / "shims"
    shims.mkdir()
    curl = shims / "curl"
    curl.write_text(f"#!/bin/sh\nexec cat {shlex.quote(str(archive))}\n", encoding="utf-8")
    curl.chmod(0o755)

    store = tmp_path / "store"
    entry = store / f"uv-0.0.0-{target}"
    entry.mkdir(parents=True)
    (entry / "keep.txt").write_text("old-state", encoding="utf-8")

    return checkout, shims, store, entry


def test_setup_hermes_script_is_valid_shell():
    result = subprocess.run(["bash", "-n", str(SETUP_SCRIPT)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_setup_hermes_restores_existing_uv_entry_when_replace_mv_fails(tmp_path: Path):
    checkout, shims, store, entry = _prepare_fixture(tmp_path)
    real_mv = shutil.which("mv")
    assert real_mv is not None
    real_rm = shutil.which("rm")
    assert real_rm is not None

    mv_log = tmp_path / "mv.log"
    mv_shim = shims / "mv"
    mv_shim.write_text(
        f"""#!/bin/sh
printf '%s\\n' "$1 -> $2" >> {shlex.quote(str(mv_log))}
case "$1" in
  */entry)
    if [ "$2" = {shlex.quote(str(entry))} ]; then
      echo "simulated mv failure" >&2
      exit 1
    fi
    ;;
esac
exec {shlex.quote(real_mv)} "$@"
""",
        encoding="utf-8",
    )
    mv_shim.chmod(0o755)

    rm_log = tmp_path / "rm.log"
    rm_shim = shims / "rm"
    rm_shim.write_text(
        f"""#!/bin/sh
printf '%s\\n' "$*" >> {shlex.quote(str(rm_log))}
exec {shlex.quote(real_rm)} "$@"
""",
        encoding="utf-8",
    )
    rm_shim.chmod(0o755)

    env = {**os.environ, "HERMES_RUNTIME_DIR": str(store), "PATH": f"{shims}:{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", str(checkout / "setup-hermes.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert result.returncode != 0
    assert (entry / "keep.txt").read_text(encoding="utf-8") == "old-state"
    assert not list(store.glob(".bootstrap-*"))

    rm_lines = rm_log.read_text(encoding="utf-8").splitlines() if rm_log.exists() else []
    assert not any(str(entry) in line for line in rm_lines), f"entry was deleted via rm: {rm_lines}"

    mv_lines = mv_log.read_text(encoding="utf-8").splitlines()
    moved_aside = [i for i, line in enumerate(mv_lines) if line.startswith(f"{entry} -> ") and line.endswith("/prev")]
    replace_attempt = [i for i, line in enumerate(mv_lines) if line.endswith(f"/entry -> {entry}")]
    restored = [i for i, line in enumerate(mv_lines) if line.endswith(f"/prev -> {entry}")]
    assert moved_aside and replace_attempt and restored, f"unexpected mv sequence: {mv_lines}"
    assert moved_aside[0] < replace_attempt[0] < restored[0], f"unexpected mv order: {mv_lines}"


def test_setup_hermes_replaces_existing_uv_entry_on_success(tmp_path: Path):
    checkout, shims, store, entry = _prepare_fixture(tmp_path)
    env = {**os.environ, "HERMES_RUNTIME_DIR": str(store), "PATH": f"{shims}:{os.environ['PATH']}"}
    # The fixture uv cannot install Python, so setup stops after staging uv.
    result = subprocess.run(
        ["bash", str(checkout / "setup-hermes.sh")],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )

    assert "uv installed" in result.stdout, result.stdout + result.stderr
    assert (entry / "uv").exists()
    assert os.access(entry / "uv", os.X_OK)
    assert not (entry / "keep.txt").exists()
    assert not list(store.glob(".bootstrap-*"))
