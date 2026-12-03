"""Native compiler environment for dependency builds from a source checkout.

Windows ARM64 has no wheel for parts of the locked closure (cryptography), so
every sync there compiles from sdists and needs MSVC, Clang, Rust and static
OpenSSL. PM owns the sync, so PM prepares that environment. Otherwise only
callers that remembered to (source activation) could build, and
install.ps1, `hermes update` and repair failed in openssl-sys.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from pm.progress import run_contained

_PROVIDER = Path("scripts/build/windows-deps.ps1")
_OPENSSL_FILES = ("include/openssl/ssl.h", "lib/libcrypto.lib", "lib/libssl.lib")


def _command_on_path(path_value: str, name: str) -> bool:
    return any((Path(entry) / name).is_file() for entry in path_value.split(os.pathsep) if entry)


def windows_environment_ready(env: Mapping[str, str]) -> bool:
    """True when *env* already carries an initialized ARM64 MSVC/Clang/Rust/OpenSSL toolchain."""
    folded = {k.upper(): v for k, v in env.items()}
    if (
        folded.get("VSCMD_ARG_HOST_ARCH", "").lower() != "arm64"
        or folded.get("VSCMD_ARG_TGT_ARCH", "").lower() != "arm64"
        or not folded.get("INCLUDE")
        or not folded.get("LIB")
        or folded.get("OPENSSL_STATIC") != "1"
    ):
        return False
    openssl_dir = folded.get("OPENSSL_DIR")
    clang = folded.get("CC_AARCH64_PC_WINDOWS_MSVC")
    linker = folded.get("CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER")
    if not (openssl_dir and clang and linker):
        return False
    prefix = Path(openssl_dir)
    if not (
        Path(clang).is_file()
        and Path(linker).is_file()
        and all((prefix / rel).is_file() for rel in _OPENSSL_FILES)
    ):
        return False
    path = folded.get("PATH")
    return bool(
        path
        and _command_on_path(path, "cl.exe")
        and (_command_on_path(path, "rustc.exe") or _command_on_path(path, "rustc"))
    )


def prepare_windows_environment(*, source: Path, state: Path, env: Mapping[str, str]) -> dict[str, str]:
    """The distribution adapter decides whether this target needs ARM64 tools."""
    shell = shutil.which("powershell", path=env.get("PATH")) or shutil.which("pwsh", path=env.get("PATH"))
    if shell is None:
        raise FileNotFoundError("PowerShell is required to prepare Windows ARM64 build dependencies")
    state.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="environment-", dir=state) as scratch:
        output = Path(scratch) / "environment.json"
        # A cold vcpkg clone and OpenSSL build print thousands of lines; the
        # user needs the step and its failure, not the patch log.
        run_contained(
            [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
             str(source / _PROVIDER), "-StateRoot", str(state),
             "-EnvironmentFile", str(output)],
            "Preparing Windows ARM64 build tools", indent="  ",
            cwd=source, env=dict(env), stdin=subprocess.DEVNULL,
        )
        prepared = json.loads(output.read_text(encoding="utf-8-sig"))
    if not isinstance(prepared, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in prepared.items()):
        raise ValueError("Windows build dependency provider returned an invalid environment")
    return prepared


def source_build_environment(source: Path) -> dict[str, str] | None:
    """The environment a dependency build of ``source`` needs on this host.

    None means the ambient environment suffices. Only a checkout carries the
    provider; a payload's dependencies are prebuilt, so it needs no compiler.
    The state root is the store's parent, the one source setup has always
    used, so an existing vcpkg/OpenSSL build is reused rather than repeated.
    """
    from pm.paths import store_root
    from pm.store import current_target

    if current_target() != "win32-arm64" or not (source / _PROVIDER).is_file():
        return None
    from pm.index_config import bridged_index_settings

    if windows_environment_ready(os.environ):
        prepared = dict(os.environ)
    else:
        prepared = prepare_windows_environment(source=source, state=store_root().parent, env=os.environ)
    # managed_environment translates pip's index knobs only for the ambient
    # environment; this one replaces it, so mirrors must ride along.
    prepared.update(bridged_index_settings(os.environ))
    return prepared
