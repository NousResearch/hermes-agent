"""Site-package ``.hpkg`` zipimport packing for Windows MSIX and macOS ZIP/DMG bundles.

Packs an eligible pure-Python site-packages tree + its baked unchecked-hash
bytecode (placed in zipimport's legacy adjacent ``<module>.pyc`` layout) + its
``.dist-info`` metadata into a deterministic ``ZIP_STORED`` ``<pkg>.hpkg``
archive, loaded via a build-generated relative plain-path ``_hermes_hpkg.pth``
(processed by ``site.addsitedir()`` in ``launcher_wrapper.py``, POSIX
launchers, and ``pm/_venv_entry.py``).

Because ``.hpkg`` is ``ZIP_STORED`` under a non-excluded extension, MakeAppx
DEFLATE-compresses each 64 KiB MSIX block natively and macOS update ZIP/DMG
packaging compresses each archive in one stream while collapsing tens of
thousands of loose SDK files into single bundle entries.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from pm.filesystem import is_junction, long_root
from scripts.bundles.bytecode import verify_hpkg_archive_bytecode

HPKG_PILOT_PACKAGES: tuple[str, ...] = (
    "lark_oapi",
    "openai",
    "anthropic",
    "mistralai",
    "elevenlabs",
    "cdp_use",
    "slack_bolt",
    "daytona_api_client",
    "daytona_api_client_async",
    "daytona_toolbox_api_client",
    "daytona_toolbox_api_client_async",
    "openpyxl",
    "oauthlib",
    "python_socks",
)
HPKG_PTH_NAME = "_hermes_hpkg.pth"
_DETERMINISTIC_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
_PEP552_UNCHECKED_HASH_FLAGS = 1
# Non-executable typing/doc placeholders that pure-Python SDKs ship alongside .py sources
# without reading from the OS filesystem at runtime. Any binary or data extension still fails closed.
_PASSIVE_PACKAGE_FILENAMES = frozenset({"py.typed", ".keep"})
_PASSIVE_PACKAGE_SUFFIXES = frozenset({".md"})


def hpkg_enabled_for_target(target: str) -> bool:
    """True on targets whose package format benefits from ``.hpkg`` packing (Windows and macOS).

    Linux AppImage SquashFS already solid-compresses loose files and deduplicates ``uv-cache``
    into ``site-packages`` via symlinks, so packing there increases SquashFS size.
    """
    return target.startswith(("win32-", "darwin-"))


def _is_passive_package_file(candidate: Path) -> bool:
    return candidate.name in _PASSIVE_PACKAGE_FILENAMES or candidate.suffix.lower() in _PASSIVE_PACKAGE_SUFFIXES


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _record_top_levels(dist_info: Path) -> set[str] | None:
    record = dist_info / "RECORD"
    if not record.is_file():
        return None
    tops: set[str] = set()
    for row in csv.reader(record.read_text(encoding="utf-8-sig").splitlines()):
        if not row or not row[0]:
            continue
        rel = row[0].replace("\\", "/")
        top = rel.split("/", 1)[0]
        if top in ("", ".", "..", dist_info.name):
            continue
        tops.add(top)
    return tops


def _find_matching_dist_info(site_packages: Path, package_name: str) -> Path:
    """Locate the sole ``.dist-info`` directory owning *package_name*."""
    target = _normalize_dist_name(package_name)
    dist_infos: list[Path] = []
    matches: list[Path] = []
    for entry in sorted(site_packages.iterdir()):
        if not entry.is_dir() or not entry.name.endswith(".dist-info"):
            continue
        dist_infos.append(entry)
        dist_stem = entry.name[:-len(".dist-info")]
        dist_name = dist_stem.rsplit("-", 1)[0] if "-" in dist_stem else dist_stem
        if _normalize_dist_name(dist_name) == target:
            matches.append(entry)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one .dist-info for {package_name}, found {[m.name for m in matches]}")
    matched = matches[0]
    top_level = matched / "top_level.txt"
    if top_level.is_file():
        tops = [line.strip() for line in top_level.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if tops and tops != [package_name]:
            raise ValueError(f"dist-info {matched.name} owns multiple top-level packages: {tops}")
    record_tops = _record_top_levels(matched)
    if record_tops is not None and record_tops != {package_name}:
        raise ValueError(f"dist-info {matched.name} owns unexpected top-level entries in RECORD: {sorted(record_tops)}")
    shared_with = [
        other.name
        for other in dist_infos
        if other != matched and package_name in (_record_top_levels(other) or ())
    ]
    if shared_with:
        raise ValueError(
            f"package {package_name} is shared by multiple distributions: {[matched.name, *shared_with]}"
        )
    return matched


def _cached_pyc_for_source(py_file: Path) -> Path:
    """Find the baked ``__pycache__/<stem>.*.pyc`` matching *py_file*."""
    cache_dir = py_file.parent / "__pycache__"
    if not cache_dir.is_dir():
        raise ValueError(f"missing baked bytecode directory for {py_file}")
    candidates = sorted(cache_dir.glob(f"{py_file.stem}.*.pyc"))
    # Exclude optimized .opt-1 / .opt-2 variants; zipimporter expects default bytecode.
    default_pycs = [c for c in candidates if ".opt-" not in c.name]
    if len(default_pycs) != 1:
        raise ValueError(f"expected one baked .pyc for {py_file}, found {[c.name for c in default_pycs]}")
    header = default_pycs[0].read_bytes()[:16]
    if len(header) < 16 or int.from_bytes(header[4:8], "little") != _PEP552_UNCHECKED_HASH_FLAGS:
        raise ValueError(f"baked .pyc is not unchecked-hash for {py_file}: {default_pycs[0]}")
    return default_pycs[0]


def _fail_walk(error: OSError) -> None:
    """``os.walk`` skips a directory it cannot list; a pack that skipped one would ship without it."""
    raise error


def _collect_package_members(
    site_packages: Path, pkg_dir: Path, dist_info: Path
) -> list[tuple[str, Path]]:
    """Validate pure-Python eligibility and collect ``(archive_rel_path, source_path)`` pairs."""
    members: list[tuple[str, Path]] = []
    for directory, dirs, files in os.walk(pkg_dir, onerror=_fail_walk):
        current = Path(directory)
        dirs.sort()
        for name in dirs:
            candidate = current / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"ineligible symlink/junction inside {pkg_dir.name}: {candidate}")
        if current.name == "__pycache__":
            continue
        for name in sorted(files):
            candidate = current / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"ineligible symlink/junction inside {pkg_dir.name}: {candidate}")
            if candidate.suffix != ".py":
                if _is_passive_package_file(candidate):
                    members.append((candidate.relative_to(site_packages).as_posix(), candidate))
                    continue
                raise ValueError(f"ineligible non-Python file inside {pkg_dir.name}: {candidate.relative_to(site_packages)}")
            rel_py = candidate.relative_to(site_packages).as_posix()
            pyc_src = _cached_pyc_for_source(candidate)
            rel_pyc = rel_py[:-3] + ".pyc"
            members.append((rel_py, candidate))
            members.append((rel_pyc, pyc_src))

    for directory, dirs, files in os.walk(dist_info, onerror=_fail_walk):
        current = Path(directory)
        dirs.sort()
        for name in dirs:
            candidate = current / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"ineligible symlink/junction inside {dist_info.name}: {candidate}")
        for name in sorted(files):
            candidate = current / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"ineligible symlink/junction inside {dist_info.name}: {candidate}")
            rel = candidate.relative_to(site_packages).as_posix()
            members.append((rel, candidate))

    members.sort(key=lambda item: item[0])
    return members


def _write_deterministic_hpkg(archive_path: Path, members: list[tuple[str, Path]]) -> None:
    fd, staging = tempfile.mkstemp(prefix=".pkg-", suffix=".hpkg.tmp", dir=archive_path.parent)
    os.close(fd)
    staging_path = Path(staging)
    try:
        with zipfile.ZipFile(staging_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for rel, src in members:
                info = zipfile.ZipInfo(filename=rel, date_time=_DETERMINISTIC_ZIP_TIME)
                info.compress_type = zipfile.ZIP_STORED
                info.external_attr = 0o644 << 16
                with src.open("rb") as handle, zf.open(info, "w") as out:
                    shutil.copyfileobj(handle, out, length=1024 * 1024)
        # mkstemp creates 0o600 on POSIX; shared /Applications installs need 0o644 and ShipIt needs owner-write.
        if os.name != "nt":
            os.chmod(staging_path, 0o644)
        os.replace(staging_path, archive_path)
    finally:
        staging_path.unlink(missing_ok=True)


def _update_hpkg_pth(site_packages: Path, archive_name: str) -> Path:
    pth = site_packages / HPKG_PTH_NAME
    existing = [
        line.strip()
        for line in (pth.read_text(encoding="utf-8-sig").splitlines() if pth.is_file() else [])
        if line.strip()
    ]
    if archive_name not in existing:
        existing.append(archive_name)
    pth.write_text("\n".join(sorted(existing)) + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(pth, 0o644)
    return pth


def _pick_import_probe_module(package_name: str, py_members: list[tuple[str, Path]]) -> str:
    """Return the shallowest concrete module to verify via zipimport (supports PEP 420 namespaces).

    The archive holds file entries only. CPython 3.14's zipimport infers the namespace root's
    directory from them (gh-59110); older interpreters do not, and the staged probe then fails
    the build rather than shipping an archive they cannot import.
    """
    root_init = f"{package_name}/__init__.py"
    if any(rel == root_init for rel, _ in py_members):
        return package_name

    candidates: list[tuple[int, int, str, str]] = []
    prefix = f"{package_name}/"
    for rel, _ in py_members:
        if not rel.startswith(prefix) or not rel.endswith(".py"):
            continue
        parts = rel[:-3].split("/")
        if parts[-1] == "__init__":
            mod_name = ".".join(parts[:-1])
            rank = 0
        else:
            mod_name = ".".join(parts)
            rank = 1
        if mod_name and mod_name != package_name:
            candidates.append((len(parts), rank, mod_name, rel))
    if not candidates:
        return package_name
    candidates.sort()
    return candidates[0][2]


def _verify_staged_import(
    python: Path,
    site_packages: Path,
    package_name: str,
    archive_name: str,
    dist_name: str,
    probe_module: str | None = None,
) -> None:
    """Verify under the staged interpreter that zipimport, metadata and inspect work."""
    target_module = probe_module or package_name
    probe = (
        "import importlib, importlib.metadata, inspect, site, sys\n"
        "site_dir, pkg_name, target_mod, archive_name, dist_name = sys.argv[1:6]\n"
        "site.addsitedir(site_dir)\n"
        "root = importlib.import_module(pkg_name)\n"
        "if target_mod != pkg_name:\n"
        "    assert type(root.__loader__).__name__ == 'NamespaceLoader', f'expected NamespaceLoader, got {root.__loader__!r}'\n"
        "    assert any(archive_name in str(p) for p in getattr(root, '__path__', ())), f'unexpected __path__: {list(getattr(root, \"__path__\", ()))}'\n"
        "mod = importlib.import_module(target_mod)\n"
        "assert type(mod.__loader__).__name__ == 'zipimporter', f'expected zipimporter, got {mod.__loader__!r}'\n"
        "assert archive_name in str(getattr(mod, '__file__', '')), f'unexpected __file__: {mod.__file__!r}'\n"
        "ver = importlib.metadata.version(dist_name)\n"
        "assert ver, f'empty version for {dist_name}'\n"
        "inspect.getsource(mod)\n"
    )
    proc = subprocess.run(
        [str(python), "-I", "-S", "-c", probe, str(site_packages), package_name, target_module, archive_name, dist_name],
        capture_output=True, text=True, check=False, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"staged .hpkg verification failed for {package_name} ({archive_name}): "
            f"{proc.stdout}{proc.stderr}"
        )


def _compile_deterministic_pycs(
    python: Path, site_packages: Path, py_members: list[tuple[str, Path]], work_dir: Path
) -> dict[str, Path]:
    """Recompile validated ``.py`` sources with ``-s`` stripped build root so ``co_filename``
    is a relative archive path and ``.pyc`` bytes are identical across runners/paths."""
    stage = work_dir / "src"
    for rel_py, src in py_members:
        dst = stage / rel_py
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    subprocess.run(
        [
            str(python), "-I", "-m", "compileall", "-q", "-f", "-b",
            "--invalidation-mode", "unchecked-hash",
            "-s", str(stage),
            str(stage),
        ],
        check=True,
        timeout=10 * 60,
        stdin=subprocess.DEVNULL,
    )
    compiled: dict[str, Path] = {}
    for rel_py, _ in py_members:
        rel_pyc = rel_py[:-3] + ".pyc"
        pyc_path = stage / rel_pyc
        if not pyc_path.is_file():
            raise ValueError(f"failed to compile deterministic bytecode for {rel_py}")
        compiled[rel_pyc] = pyc_path
    return compiled


def pack_site_package_hpkg(site_packages: Path, package_name: str, python: Path) -> dict | None:
    """Pack one eligible pure-Python package inside *site_packages* into ``<package_name>.hpkg``.

    Must run AFTER ``bake_bytecode()`` so every ``.py`` already has an unchecked-hash ``.pyc``
    compiled by the payload's own staged interpreter. Returns ``None`` if *package_name* is not
    installed in *site_packages*.
    """
    site = long_root(site_packages)
    pkg_dir = site / package_name
    if not pkg_dir.is_dir():
        return None
    dist_info = _find_matching_dist_info(site, package_name)
    raw_members = _collect_package_members(site, pkg_dir, dist_info)
    py_members = [(rel, src) for rel, src in raw_members if rel.endswith(".py")]
    archive_name = f"{package_name}.hpkg"
    archive_path = site / archive_name

    with tempfile.TemporaryDirectory(prefix=".hpkg-pyc-", dir=site) as tmp:
        compiled = _compile_deterministic_pycs(python, site, py_members, Path(tmp))
        members = [
            (rel, compiled[rel] if rel in compiled else src)
            for rel, src in raw_members
        ]
        _write_deterministic_hpkg(archive_path, members)

    checked, missing, _unparseable = verify_hpkg_archive_bytecode(archive_path, python)
    if missing:
        archive_path.unlink(missing_ok=True)
        raise ValueError(f"{archive_name} has uncovered bytecode members: {missing[:5]}")

    dist_name = dist_info.name[:-len(".dist-info")].rsplit("-", 1)[0]
    probe_module = _pick_import_probe_module(package_name, py_members)
    _update_hpkg_pth(site, archive_name)
    shutil.rmtree(pkg_dir)
    shutil.rmtree(dist_info)
    _verify_staged_import(python, site_packages, package_name, archive_name, dist_name, probe_module=probe_module)
    return {"package": package_name, "archive": archive_name, "members": len(members), "pyc_checked": checked}


def pack_pilot_site_packages(site_packages: Path, python: Path) -> list[dict]:
    """Pack the audited pure-Python ``.hpkg`` packages present in *site_packages*."""
    packed: list[dict] = []
    for name in HPKG_PILOT_PACKAGES:
        info = pack_site_package_hpkg(site_packages, name, python)
        if info is not None:
            packed.append(info)
    return packed
