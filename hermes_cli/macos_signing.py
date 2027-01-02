"""Managed interpreter identity, available before PM or application imports."""
from __future__ import annotations

import logging
from pathlib import Path
import platform
import shutil
import subprocess

logger = logging.getLogger(__name__)
_IDENTIFIER = "com.nousresearch.hermes.managed-python"
_MACHO_THIN_MAGICS = frozenset({
    b"\xfe\xed\xfa\xce",  # MH_MAGIC (32-bit big-endian)
    b"\xce\xfa\xed\xfe",  # MH_CIGAM (32-bit little-endian)
    b"\xfe\xed\xfa\xcf",  # MH_MAGIC_64 (64-bit big-endian)
    b"\xcf\xfa\xed\xfe",  # MH_CIGAM_64 (64-bit little-endian)
    b"\xca\xfe\xba\xbf",  # FAT_MAGIC_64 (universal 64-bit big-endian)
    b"\xbf\xba\xfe\xca",  # FAT_CIGAM_64 (universal 64-bit little-endian)
})
# Java .class files share 0xCAFEBABE with bytes 6-7 as major version (>= 45);
# real universal Mach-O binaries carry a small nfat_arch count in bytes 4-7.
_MACHO_FAT_MAX_ARCHES = 20
CODESIGN_TIMEOUT_SECONDS = 120


def is_macho_file(path: Path) -> bool:
    """Return True if *path* starts with a Mach-O thin or universal magic header."""
    try:
        with path.open("rb") as fh:
            header = fh.read(8)
    except OSError:
        return False
    if len(header) < 4:
        return False
    magic = header[:4]
    if magic in _MACHO_THIN_MAGICS:
        return True
    if len(header) < 8:
        return False
    if magic == b"\xca\xfe\xba\xbe":  # FAT_MAGIC
        return 1 <= int.from_bytes(header[4:8], "big") <= _MACHO_FAT_MAX_ARCHES
    if magic == b"\xbe\xba\xfe\xca":  # FAT_CIGAM
        return 1 <= int.from_bytes(header[4:8], "little") <= _MACHO_FAT_MAX_ARCHES
    return False


def codesign_failure_detail(result: subprocess.CompletedProcess) -> str:
    """Return trimmed stderr/stdout from a failed codesign invocation."""
    return (result.stderr or result.stdout or "").strip()


def codesign_verify(
    codesign: str,
    app: Path,
    *,
    check: bool = False,
    text: bool = False,
    encoding: str | None = None,
    errors: str | None = None,
    timeout: int = CODESIGN_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess:
    """Run ``codesign --verify --deep --strict`` on *app* with a bounded timeout."""
    return subprocess.run(
        [codesign, "--verify", "--deep", "--strict", str(app)],
        capture_output=True,
        check=check,
        text=text,
        encoding=encoding,
        errors=errors,
        timeout=timeout,
    )


def codesign_sign_path(
    codesign: str,
    path: Path,
    *,
    identity: str = "-",
    entitlements: Path | None = None,
    identifier: str | None = None,
    runtime: bool = True,
    timeout: int = CODESIGN_TIMEOUT_SECONDS,
) -> None:
    """Sign a Mach-O file or bundle with ``codesign`` and raise with stderr on failure."""
    args = [codesign, "--force", "--sign", identity, "--timestamp=none"]
    if runtime:
        args += ["--options", "runtime"]
    if entitlements is not None and entitlements.exists():
        args += ["--entitlements", str(entitlements)]
    if identifier and identity == "-":
        # Ad-hoc signatures get a cdhash-only DR by default; pin an
        # identifier-based DR so TCC has something stable to persist.
        args += ["--requirements", f'=designated => identifier "{identifier}"']
    args.append(str(path))
    result = subprocess.run(
        args, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )
    if result.returncode != 0:
        detail = codesign_failure_detail(result)
        message = f"codesign failed for {path} (exit {result.returncode})"
        raise RuntimeError(f"{message}: {detail}" if detail else message)


def sign_managed_python(python: Path) -> bool:
    """Pin the designated requirement across downloaded Python generations.

    PBS's ad-hoc cdhash changes on upgrades. A stable identifier preserves
    TCC identity without a Developer ID certificate. Signing remains best
    effort so unavailable codesign cannot prevent a bootable interpreter.
    """
    if platform.system() != "Darwin":
        return False
    codesign = shutil.which("codesign")
    if not codesign:
        logger.info("macOS codesign is unavailable; using the downloaded Python signature")
        return False
    try:
        signed = subprocess.run(
            [codesign, "--force", "--deep", "--sign", "-", "--timestamp=none",
             "--identifier", _IDENTIFIER, "--requirements",
             f'=designated => identifier "{_IDENTIFIER}"', str(python)],
            check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if signed.returncode != 0:
            logger.warning("could not stably sign managed Python %s: %s", python,
                           (signed.stderr or signed.stdout or "codesign failed").strip())
            return False
        verified = subprocess.run(
            [codesign, "--verify", "--deep", "--strict", str(python)],
            check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if verified.returncode != 0:
            logger.warning("macOS signature verification failed for managed Python %s: %s", python,
                           (verified.stderr or verified.stdout or "verification failed").strip())
            return False
        return True
    except Exception as exc:
        logger.warning("could not sign managed Python %s: %s", python, exc)
        return False
