"""Install a release-built dashboard and TUI instead of compiling them on the host.

A source checkout does not carry ``hermes_cli/web_dist`` or ``ui-tui/dist``.
Install and update normally compile those products on the machine. The dashboard
build needs a V8 heap of at least 1024 MB, which a 1 GB computer cannot give it:
Node hits its own ceiling and aborts. Release publication therefore builds the
two products once and attaches them to the GitHub release. A checkout of that
exact tag downloads the archive, checks the receipt against the sources, and
skips the compile.

Hosts with less than 2 GB of RAM never start the dashboard compile. If the
prebuilt archive is missing, the previous dashboard files stay in place and the
update records the web UI as unfinished.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

# The web builder will not set a heap below 1024 MB. Leave the rest of a small
# machine for the OS, so compilation starts only when the host has 2 GB.
MIN_WEB_COMPILE_RAM_MB = 2048

_TAG = re.compile(r"^(?:v\d+\.\d+\.\d+|canary\.[0-9TZ]+-v\d+\.\d+\.\d+)$")
_GITHUB_REMOTE = re.compile(
    r"^(?:https://github\.com/|git@github\.com:)(?P<repo>[^/]+/[^/]+?)(?:\.git)?/?$"
)
_PRODUCTS = (
    ("web", Path("hermes_cli") / "web_dist"),
    ("tui", Path("ui-tui") / "dist"),
)


def host_memory_mb() -> int | None:
    """Return installed RAM in MiB, or None when the host does not report it."""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
        except (OSError, ValueError, IndexError):
            return None
        return None
    if sys.platform == "darwin":
        try:
            raw = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, encoding="utf-8", timeout=5,
            )
            return int(raw.strip()) // (1024 * 1024)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    if sys.platform == "win32":
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return int(status.ullTotalPhys) // (1024 * 1024)
        except (AttributeError, OSError, ValueError):
            return None
    return None


def web_compile_supported(memory_mb: int | None = None) -> bool:
    """True when this host can run the dashboard compile without exhausting RAM."""
    if memory_mb is None:
        memory_mb = host_memory_mb()
    if memory_mb is None:
        return True
    return memory_mb >= MIN_WEB_COMPILE_RAM_MB


def frontend_asset_name(tag: str) -> str:
    return f"hermes-frontend-{tag}.tar.gz"


def exact_release_tag(root: Path) -> str | None:
    """Return the release tag checked out at HEAD, or None for any other commit."""
    try:
        tag = subprocess.check_output(
            ["git", "-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
            text=True, encoding="utf-8", stderr=subprocess.DEVNULL, timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return tag if _TAG.fullmatch(tag) else None


def origin_repository(root: Path) -> str | None:
    """Return ``owner/name`` when origin is a GitHub repository."""
    try:
        remote = subprocess.check_output(
            ["git", "-C", str(root), "remote", "get-url", "origin"],
            text=True, encoding="utf-8", stderr=subprocess.DEVNULL, timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    match = _GITHUB_REMOTE.fullmatch(remote)
    return match.group("repo") if match else None


def _download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-agent-prebuilt-frontend"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"archive member escapes the extract directory: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"archive member is a link: {member.name}")
        tar.extractall(dest, filter="data")


def _replace_dir(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}-prebuilt"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(source, staging)
    backup = dest.parent / f".{dest.name}-previous"
    if backup.exists():
        shutil.rmtree(backup)
    if dest.exists():
        dest.rename(backup)
    staging.rename(dest)
    if backup.exists():
        shutil.rmtree(backup)


def install_prebuilt_frontend(root: Path) -> bool:
    """Download the release frontend pack for this checkout and install it.

    Returns True only when both products are present and their receipts match
    the checked-out sources. A missing tag, a missing asset, or a receipt
    mismatch leaves the checkout unchanged and returns False.
    """
    from hermes_cli.source_build import source_product_current

    root = Path(root)
    tag = exact_release_tag(root)
    repository = origin_repository(root)
    if not tag or not repository:
        return False
    if all(source_product_current(root, product, root / relative) for product, relative in _PRODUCTS):
        return True

    asset = frontend_asset_name(tag)
    base = f"https://github.com/{repository}/releases/download/{tag}/{asset}"
    print(f"  → Installing the prebuilt dashboard and TUI from {tag}")
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-frontend-") as temp:
            work = Path(temp)
            archive = work / asset
            checksum = work / f"{asset}.sha256"
            _download(base, archive)
            _download(base + ".sha256", checksum)
            expected = checksum.read_text(encoding="utf-8-sig").split()[0].strip().lower()
            if _sha256(archive) != expected:
                raise ValueError("prebuilt frontend checksum mismatch")
            extracted = work / "extracted"
            extracted.mkdir()
            _safe_extract(archive, extracted)
            for _product, relative in _PRODUCTS:
                if not (extracted / relative).is_dir():
                    raise ValueError(f"prebuilt frontend is missing {relative.as_posix()}")
            for _product, relative in _PRODUCTS:
                _replace_dir(extracted / relative, root / relative)
    except (OSError, ValueError, urllib.error.URLError, tarfile.TarError) as exc:
        print(f"  ⚠ Prebuilt dashboard and TUI were not installed: {exc}")
        return False

    return all(source_product_current(root, product, root / relative) for product, relative in _PRODUCTS)


def refuse_web_compile_reason(memory_mb: int | None = None) -> str | None:
    """Return why this host must not compile the dashboard, or None when it may."""
    if memory_mb is None:
        memory_mb = host_memory_mb()
    if web_compile_supported(memory_mb):
        return None
    shown = "unknown" if memory_mb is None else f"{memory_mb} MB"
    return (
        f"this host has {shown} of RAM, and compiling the dashboard needs at least "
        f"{MIN_WEB_COMPILE_RAM_MB} MB. Install a release that includes the prebuilt web UI."
    )
