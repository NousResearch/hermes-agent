"""Native payload staging through PM's existing package authority."""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from pm.artifact_mirror import resolve_artifacts
from pm.filesystem import is_junction, long_root
from pm.install import _lockfile
from pm.lock import Facts
from pm.registry import get_package, walk
from pm.store import current_target
from pm.testenv import DEVELOPER_TOOLS
from scripts.bundles.bytecode import bake_bytecode
from scripts.bundles.hpkg_packages import HPKG_MACOS_PACKAGES, HPKG_PILOT_PACKAGES, pack_pilot_site_packages
from scripts.bundles.payload import relativize_links

# Local AI engines (llamacpp-*), Whisper for Windows ARM64 and Chromium install into the writable store on
# demand instead of packing every GPU backend into every desktop installer.
_FIRST_USE_TOOLS = frozenset({
    "chromium",
    "llamacpp-cpu",
    "llamacpp-cuda",
    "llamacpp-hip",
    "llamacpp-metal",
    "llamacpp-vulkan",
    "whispercpp-cpu",
})
# Smart App Control blocks the unsigned Chrome for Testing download once its hash lacks cloud reputation; until PM has a signed copy, the bundle's signing pass signs this one.
_SIGNED_ON_WINDOWS = frozenset({"chromium"})
# Non-excluded extension (MakeAppx skips DEFLATE on .zip/.tar/.gz/.cab): storing
# members uncompressed inside .hpkg lets MakeAppx compress 64 KiB blocks natively
# while collapsing ~33k loose Windows uv-cache entries into one MSIX entry.
UV_CACHE_ARCHIVE_NAME = "uv-cache.hpkg"
_DETERMINISTIC_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _has_signed_download(artifacts: list[dict], target: str, shipped_manifest: Path | None) -> bool:
    resolved = resolve_artifacts(artifacts, target)
    if shipped_manifest is not None and resolve_artifacts(artifacts, target, path=shipped_manifest) != resolved:
        raise ValueError("selected revision's signed artifacts differ from the builder; "
                         "use a checkout at that revision")
    return bool(resolved) and all("source_url" in a for a in resolved)


def _bundle_package_names(target: str | None = None, *, signed_manifest: Path | None = None) -> list[str]:
    target = current_target() if target is None else target
    lock = _lockfile()
    left_out = _FIRST_USE_TOOLS
    if target.startswith("win32-"):
        left_out = left_out - {n for n in _SIGNED_ON_WINDOWS
                               if not _has_signed_download(lock.artifacts(n, target), target, signed_manifest)}
    names = [
        n
        for n in lock.names()
        # Developer tools (just) are never part of a user install.
        if (not get_package(n).internal or n == "uv") and n not in DEVELOPER_TOOLS and n not in left_out
    ]
    if "python" not in names:
        names.append("python")
    return names


def _tools_for_builder(names: list[str], store: Path, target: str) -> list[str]:
    """Admit entries whose glibc floor exceeds this builder after proving they came from the compatible userland."""
    from pm.build_operations import verified_tools

    staged = [name for name in names
              if get_package(name).minimum_glibc.get(target) is not None
              and get_package(name).native_abi_reason(target)]
    if staged:
        # The compatible PM installed and probed these exact entries in this job's
        # payload store. Recheck lock, target, tree digests and links without executing
        # them on the old libc. Never substitute a missing entry or mint its facts.
        verified_tools(staged, source_store=store, target=target)
    return [name for name in names if name not in staged]


def _arch_guard(store_dir: Path) -> list[str]:
    """Every staged binary must be built for this machine's target — a
    payload staged with a mismatched interpreter or PATH tool ships an
    artifact that cannot run. Reads facts, probes each entry binary."""
    from pm.package import machine_matches_binary

    facts = Facts(store_dir / "facts.json")
    problems = []
    target = current_target()
    for name in _lockfile().names():
        package = get_package(name)
        fact = facts.get(name)
        if fact is None or "entry" not in fact:
            continue
        binary = package.binary(store_dir / fact["entry"], target)
        if binary is None or not binary.is_file():
            continue
        verdict = machine_matches_binary(binary, target)
        # A package that declares this target as emulated (x64 binary run
        # under Windows ARM64 built-in emulation) is fine with the x64 PE.
        if verdict is False and target not in package.emulated_arch_targets:
            problems.append(f"{name}: {binary.name} is not a {target} binary")
    return problems



from pm.uv_cache_archive import VENV_FILES_NAME, borrow_from_venv
from pm.uv_cache_prune import lock_package_names, prune_uv_cache_to_lock

__all__ = [
    "PORTABLE_GIT_TRIM_SUBDIRS",
    "UV_CACHE_ARCHIVE_NAME",
    "lock_package_names",
    "pack_uv_cache_archive",
    "prune_uv_cache_to_lock",
    "stage_uv_cache",
    "trim_portable_git",
]


def _raise_walk_error(error: OSError) -> None:
    """``os.walk`` skips a directory it cannot list; an archive missing that subtree must not ship."""
    raise error


_MSIX_BLOCK_BYTES = 65_536
_ZIP_PAD_TAG = 0x4D58  # Private extra-field tag for LFH-only 64 KiB section alignment.


def _uv_cache_section_key(rel: str) -> tuple[int, str]:
    """Group ``archive-v0/<bucket>/...`` per bucket and keep non-archive metadata in one tail."""
    if rel.startswith("archive-v0/"):
        parts = rel.split("/", 2)
        if len(parts) >= 3:
            return (0, parts[1])
    return (1, "")


def _zip_pad_extra(length: int) -> bytes:
    """Return one valid ZIP extra-field TLV record of exact *length* bytes (0, or 4..65535)."""
    if length == 0:
        return b""
    return struct.pack("<HH", _ZIP_PAD_TAG, length - 4) + (b"\x00" * (length - 4))


def _uses_zip64(file_size: int) -> bool:
    """zipfile's own rule (``_open_to_write``): a member within 5% of ZIP64_LIMIT gets a ZIP64 record too."""
    return file_size * 1.05 > zipfile.ZIP64_LIMIT


def _zip64_extra_len(file_size: int) -> int:
    return 20 if _uses_zip64(file_size) else 0


def _zip_entry_span(rel: str, file_size: int) -> int:
    """Exact Local File Header + stored payload byte span (excluding user extra) written by zipfile."""
    return 30 + len(rel.encode("utf-8")) + _zip64_extra_len(file_size) + file_size


def _header_holds_pad(pad: int, file_size: int) -> bool:
    """True when a member's Local File Header extra field holds *pad* bytes beside zipfile's ZIP64 record."""
    return pad == 0 or 4 <= pad <= 65_535 - _zip64_extra_len(file_size)


def _group_uv_cache_sections(entries: list[tuple[str, Path]]) -> list[list[tuple[str, Path]]]:
    sections: list[list[tuple[str, Path]]] = []
    current_key: tuple[int, str] | None = None
    for rel, candidate in entries:
        key = _uv_cache_section_key(rel)
        if key != current_key:
            sections.append([])
            current_key = key
        sections[-1].append((rel, candidate))
    return sections


def _section_tail_pad(
    zf: zipfile.ZipFile,
    section: list[tuple[str, Path]],
    index: int,
    rel: str,
    file_size: int,
) -> bytes:
    """Compute LFH-only zero padding so the next section starts on a 64 KiB MSIX block boundary.

    Padding is 0 or 4+ bytes, and a ZIP64 header leaves 65,515 bytes of extra field. When the last
    member can't take the whole remainder (1-3 bytes, or more than its room), the member before it
    takes half of it (of it plus one block, for 1-3) and the last member the rest. A one-member
    section can't split; uv buckets are unpacked wheels, with at least three dist-info files.
    """
    last_index = len(section) - 1
    if index == last_index - 1:
        last_rel, last_candidate = section[last_index]
        last_size = last_candidate.stat().st_size
        projected = zf.fp.tell() + _zip_entry_span(rel, file_size) + _zip_entry_span(last_rel, last_size)
        rem = (_MSIX_BLOCK_BYTES - (projected % _MSIX_BLOCK_BYTES)) % _MSIX_BLOCK_BYTES
        if _header_holds_pad(rem, last_size):
            return b""
        return _zip_pad_extra((rem + (_MSIX_BLOCK_BYTES if rem < 4 else 0)) // 2)
    if index == last_index:
        projected = zf.fp.tell() + _zip_entry_span(rel, file_size)
        rem = (_MSIX_BLOCK_BYTES - (projected % _MSIX_BLOCK_BYTES)) % _MSIX_BLOCK_BYTES
        if _header_holds_pad(rem, file_size):
            return _zip_pad_extra(rem)
    return b""


def pack_uv_cache_archive(source: Path, archive_path: Path, *, venv: Path | None = None) -> int:
    """Pack a staged Windows uv-cache tree into a deterministic ZIP_STORED ``.hpkg``.

    Uses ``ZIP_STORED`` under the non-excluded ``.hpkg`` extension so MakeAppx
    DEFLATE-compresses each 64 KiB block natively (preserving MSIX size and
    block-level delta updates) while collapsing tens of thousands of cache files
    into one MSIX entry. Members are sorted with ``archive-v0/`` first so
    streaming extraction publishes archive buckets before wheel pointers. Each
    ``archive-v0/<bucket>`` section (and the non-archive tail) starts on a 64 KiB
    MSIX block boundary via LFH-only zero padding so updating one dependency wheel
    never cascades block-hash changes across subsequent unchanged buckets.

    Files that *venv*, beside the archive, holds byte for byte are listed instead of packed
    (``pm.uv_cache_archive``). Returns the number of cache files the archive serves.
    """
    root = long_root(source)
    entries: list[tuple[str, Path]] = []
    for directory, dirs, files in os.walk(root, onerror=_raise_walk_error):
        dir_path = Path(directory)
        dirs.sort()
        for name in dirs:
            candidate = dir_path / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"uv-cache archive cannot contain symlink or junction: {candidate}")
        for name in sorted(files):
            candidate = dir_path / name
            if candidate.is_symlink() or is_junction(candidate):
                raise ValueError(f"uv-cache archive cannot contain symlink or junction: {candidate}")
            rel = candidate.relative_to(root).as_posix()
            if rel == ".seeded":
                continue
            entries.append((rel, candidate))
    served, manifest = len(entries), b""
    if venv is not None:
        entries, manifest = borrow_from_venv(entries, archive_path.parent, venv)
    entries.sort(key=lambda item: (not item[0].startswith("archive-v0/"), item[0]))
    sections = _group_uv_cache_sections(entries)

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed name, so the next pack replaces what a killed one left: desktop packaging ships
    # the payload directory whole. The caller's preparation lock keeps two packs apart. The
    # leftover is unlinked, never opened, so a link left there can't be written through.
    staging_path = archive_path.with_name(f".{archive_path.name}.tmp")
    staging_path.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(staging_path, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for section_idx, section in enumerate(sections):
                align_after = section_idx < len(sections) - 1
                for entry_idx, (rel, candidate) in enumerate(section):
                    info = zipfile.ZipInfo(filename=rel, date_time=_DETERMINISTIC_ZIP_TIME)
                    info.compress_type = zipfile.ZIP_STORED
                    info.external_attr = 0o644 << 16
                    with candidate.open("rb") as src:
                        # zipfile chooses the member's ZIP64 header from this size before writing.
                        info.file_size = os.fstat(src.fileno()).st_size
                        if align_after:
                            info.extra = _section_tail_pad(zf, section, entry_idx, rel, info.file_size)
                        with zf.open(info, "w", force_zip64=_uses_zip64(info.file_size)) as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)
                    # Clear LFH-only alignment padding before Central Directory emission.
                    info.extra = b""
            if manifest:
                info = zipfile.ZipInfo(VENV_FILES_NAME, date_time=_DETERMINISTIC_ZIP_TIME)
                info.external_attr = 0o644 << 16
                zf.writestr(info, manifest)
        os.replace(staging_path, archive_path)
    finally:
        staging_path.unlink(missing_ok=True)
    return served


# Audited non-runtime PortableGit trees to trim on Windows payloads:
#   - usr/share/vim (2,362 Vim runtime/syntax/doc files)
#   - <mingw>/share/doc/git-doc (1,162 Git .adoc/.html manpages & RelNotes)
#   - <mingw>/lib/{tcl8.6,tk8.6} and <mingw>/share/{git-gui,gitk} (~1,037 Tcl/Tk GUI files for gitk/git-gui),
#     where <mingw> is ucrt64 in the x64 build and clangarm64 in the arm64 one
# Never touches bash.exe, git.exe, sh.exe, ssh.exe, coreutils, zoneinfo, or
# license files (<mingw>/share/doc/xz/COPYING*, usr/share/licenses/**).
PORTABLE_GIT_TRIM_SUBDIRS = (
    "usr/share/vim",
    "ucrt64/share/doc/git-doc",
    "clangarm64/share/doc/git-doc",
    "ucrt64/lib/tcl8.6",
    "ucrt64/lib/tk8.6",
    "ucrt64/share/git-gui",
    "ucrt64/share/gitk",
    "clangarm64/lib/tcl8.6",
    "clangarm64/lib/tk8.6",
    "clangarm64/share/git-gui",
    "clangarm64/share/gitk",
)
_LICENSE_NAME_TOKENS = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")


def trim_portable_git(git_dir: Path) -> int:
    """Remove audited non-license Vim runtime and git-doc files from a staged PortableGit tree."""
    from pm.filesystem import long_root

    root = long_root(git_dir)
    if not root.is_dir():
        return 0
    removed = 0
    for rel_dir in PORTABLE_GIT_TRIM_SUBDIRS:
        target = root / rel_dir
        if not target.is_dir() or target.is_symlink():
            continue
        for dirpath, dirnames, filenames in os.walk(target, topdown=False):
            current = Path(dirpath)
            for name in filenames:
                upper = name.upper()
                if any(token in upper for token in _LICENSE_NAME_TOKENS):
                    continue
                (current / name).unlink()
                removed += 1
            if not any(current.iterdir()):
                current.rmdir()
    return removed


def stage_uv_cache(source: Path, destination: Path) -> None:
    """Ship everything a per-install venv rebuild resolves from offline.

    sdist source trees (including Rust target/ outputs) are build-only bulk —
    offline rebuilds install the built wheel entries, never recompile from
    source — so they stay out. Built wheel ZIPs (including the copies uv keeps
    beside sdist metadata.msgpack shards) ship: without them an offline
    rebuild falls back to wanting the sdist download and fails closed.

    On macOS and Linux, uv's wheel entries (``wheels-v*/pypi/<name>/<version>``,
    a hash directory deeper for URL, git and named-index sources) are relative
    symlinks into ``archive-v0/``, and they ship as links. Following them
    stored every unpacked wheel a second time and gave the seeded machine
    cache directories where uv renames its own links (#141891).

    The builder's editable caches (``sdists-v*/editable``) are copied too:
    ``prune_uv_cache_to_lock`` reads their pointers to find the editable
    wheel buckets, then drops both.
    """
    def ignore(directory: str, names: list[str]) -> set[str]:
        path = Path(directory)
        parts = path.relative_to(source).parts
        if not parts or not parts[0].startswith("sdists-v"):
            return set()
        # Source trees live under a revision selected by a sibling pointer.
        if "src" in names and (path / "src").is_dir() and any(
            (path.parent / pointer).is_file() for pointer in ("revision.http", "revision.rev")
        ):
            return {"src"}
        return set()

    shutil.copytree(source, destination, ignore=ignore, symlinks=True)


def link_cache_to_venv(cache: Path, site_packages: Path) -> int:
    """Replace each unpacked-wheel file the venv holds byte for byte with a relative link to it.

    The payload venv was installed from these same archives, so most of the cache is a second
    copy. Squirrel.Mac before Electron 44.7 holds the whole update ZIP in one buffer and crashes
    past 1 GiB, so the macOS ZIP ships each file once. The uv seed copies the bytes back out.
    """
    archives = cache / "archive-v0"
    linked = 0
    for bucket in sorted(archives.iterdir()) if archives.is_dir() else ():
        if bucket.is_symlink() or not bucket.is_dir():
            continue
        for directory, _dirs, names in os.walk(bucket):
            for name in names:
                path = Path(directory) / name
                installed = site_packages / path.relative_to(bucket)
                if (path.is_symlink() or installed.is_symlink() or not installed.is_file()
                        or not filecmp.cmp(path, installed, shallow=False)):
                    continue
                staging = path.with_name(f".{name}.link")
                os.symlink(os.path.relpath(installed, path.parent), staging)
                os.replace(staging, path)
                linked += 1
    filecmp.clear_cache()
    return linked


def stage_pm_runtime(root: Path, python: Path, repo: Path, *, offline: bool = False,
                     cache: Path | None = None) -> None:
    """Publish the same PM dependency graph as source installs, ready offline."""
    from pm import stage_manager_runtime
    from scripts.bundles.payload import seal_pm_runtime

    destination = root / "pm-runtime"
    if destination.exists():
        shutil.rmtree(destination)
    stage_manager_runtime(python=python, destination=destination, project=repo / "pm", offline=offline, cache=cache)
    seal_pm_runtime(root, python)


def stage_native(args) -> int:
    """Isolate HOME and PM state, but retain the provider's reusable build cache."""
    from pm.packages import uv_cache_dir

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").unlink(missing_ok=True)
    root = Path(__file__).resolve().parents[2]
    # Resolve before HOME isolation so the build warms the cache CI saves.
    cache = Path(getattr(args, "cache", None) or os.environ.get("UV_CACHE_DIR") or uv_cache_dir()).resolve()
    base_env = dict(os.environ)
    if current_target() == "win32-arm64":
        from pm.native_build import prepare_windows_environment

        base_env = prepare_windows_environment(source=root, state=out.parent / ".build-deps", env=base_env)
    # Rustup resolves its installed toolchain under HOME unless these are explicit.
    # Preserve the build host's compiler and Cargo cache before isolating app state.
    for key, directory in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        base_env.setdefault(key, str(Path.home() / directory))
    with tempfile.TemporaryDirectory(prefix=".build-", dir=out) as work:
        env = {**base_env, "HOME": work, "USERPROFILE": work,
               "HERMES_HOME": str(Path(work) / ".hermes"),
               "HERMES_RUNTIME_DIR": str(out / "tools"),
               "HERMES_PYTHON_SRC_ROOT": str(root),
               "XDG_CACHE_HOME": str(Path(work) / "cache"),
               "XDG_CONFIG_HOME": str(Path(work) / "config"),
               "UV_CACHE_DIR": str(cache),
               "PYTHONPATH": os.pathsep.join([str(root), *filter(None, sys.path)])}
        command = [sys.executable, "-B", "-m", "scripts.bundles.native", "--out", str(out),
                   "--ref", args.ref or "HEAD", "--source", str(root)]
        for name, product in getattr(args, "frontends", {}).items():
            command += [f"--{name}", str(product)]
        return subprocess.run(command, cwd=root, env=env, check=False).returncode


@contextmanager
def _phase(label: str):
    """Name each staging phase and its duration: several run minutes without output."""
    print(f"  {label}…", flush=True)
    started = time.monotonic()
    yield
    print(f"  ✓ {label} ({time.monotonic() - started:.1f}s)", flush=True)


def prune_staged_store(store_dir: Path, names: list[str]) -> None:
    """Prune this build's store, never the ambient user's tool store."""
    facts = Facts(store_dir / "facts.json", strict=True)
    facts.retain({package.name for package in walk(names)})
    # No other checkout shares a build's store: only the selected pins are live here.
    facts.drop_dead_pins(lambda name, row: row["entry"] == facts.get(name)["entry"])
    keep = facts.entries_in_use()
    for entry in store_dir.iterdir():
        if entry.is_dir() and not entry.name.startswith(".") and entry.name not in keep:
            shutil.rmtree(entry)


def prepare_native(*, out: Path, ref: str, source: Path, cache: Path,
                   tools: Path | None = None, env: dict | None = None) -> Path:
    """Prepare final payload dependencies inside the caller's isolated PM process.

    The caller supplies its compiler environment; only the full standalone
    wrapper provisions machine prerequisites and isolates HOME.
    """
    from scripts.bundles.native_prepared import preparation_lock, prepared_path

    out = Path(out).absolute()
    if out != out.resolve():
        raise ValueError("symlinked native output")
    out.mkdir(parents=True, exist_ok=True)
    with preparation_lock(out):
        prepared_path(out).unlink(missing_ok=True)
        (out / "manifest.json").unlink(missing_ok=True)
        return _prepare_native(out=out, ref=ref, source=Path(source).resolve(),
                               cache=Path(cache).absolute(), tools=tools, env=env)


def _prepare_native(*, out: Path, ref: str, source: Path, cache: Path,
                    tools: Path | None, env: dict | None) -> Path:
    from pm import paths
    from pm.package import InstallError

    store_dir = out / "tools"
    store_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = out / "hermes-agent"
    from scripts.bundles.payload import INERT_SNAPSHOT_DIRS, snapshot
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=source,
        text=True, encoding="utf-8").strip()
    with _phase(f"staging repo snapshot ({ref})"):
        snapshot(source, revision, repo_dir, exclude=INERT_SNAPSHOT_DIRS)
    # PM's provider code reads its adjacent lock. Never combine that tool graph
    # with a revision selecting different pins.
    if (repo_dir / "pm/lock.json").read_bytes() != paths.lockfile_path().read_bytes():
        raise ValueError("selected revision's PM lock differs from the builder; use a checkout at that revision")
    build_env = os.environ if env is None else env

    names = [
        n for n in _bundle_package_names(signed_manifest=repo_dir / "pm/signed-artifacts.json")
        if get_package(n).missing_reason(current_target()) is None
    ]
    from pm import prepare_tools, stage_tools

    local = _tools_for_builder(names, store_dir, current_target())
    with _phase(f"preparing {len(local)} pinned tools"):
        prepare_tools(local, out=Path(tools) if tools is not None else store_dir,
                      target=current_target(), cache=cache)
    if tools is not None:
        with _phase("copying verified tools into the payload store"):
            stage_tools(local, source_store=Path(tools), out=store_dir, target=current_target())

    # Prune the staged store BEFORE the venv sync and packaging: drop the
    # fetch-<sha> download-cache archives (needed only at install time — dead
    # weight in the shipped payload AND in the CI cache that restores this
    # dir) and any orphaned package versions left over from an older lock
    # the cache carried in. A lean staged store = a lean CI cache.

    # Only this build's store is ours to prune; machine-wide partials are not.
    # Cached facts may still name packages removed from the current selection.
    # Retain the dependency closure before using facts as the deletion roots.
    with _phase("pruning the staged tool store"):
        prune_staged_store(store_dir, names)


    facts = Facts(store_dir / "facts.json")
    python_fact = facts.get("python")
    if python_fact is None:
        raise InstallError("venv", "no staged interpreter to build on")
    python_bin = get_package("python").binary(
        store_dir / python_fact["entry"], current_target()
    )

    if python_bin is None:
        raise FileNotFoundError("staged Python executable is missing")
    with _phase("pm-runtime (independent locked dependencies)"):
        stage_pm_runtime(out, python_bin, repo_dir, cache=cache)

    # Build + sync INSIDE the staged repo: the editable project install
    # must point at the payload's own tree, not this checkout.
    venv_dir = out / "venv"
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    env = dict(build_env)
    from pm import build_environment

    # Cold native wheels need a larger budget than interactive installs.
    build_environment(source=repo_dir, python=python_bin, out=venv_dir,
                      env=env, cache=cache, all_extras=True, sealed=True, explicit=True,
                      timeout=2 * 60 * 60)
    print("✓ venv (all extras, on the staged interpreter)")

    # Inventory the staged interpreter before publishing the bundle contract.
    from pm.features import installed_extras, write_features

    features = installed_extras(repo_dir, venv_dir, python_exe=python_bin)
    write_features(features, out)

    # The payload venv was built from this exact lock and feature set. Publish
    # that state so the first runtime sync can reuse the shipped environment
    # instead of rebuilding it before any plugin dependencies are requested.
    from pm.packages import Venv

    facts.record_state("venv", Venv(repo_dir).expected_stamp(features, plugin_dirs=[]), features)
    print(f"✓ enabled-features.json ({len(features)} extras recorded)")

    # Ship the full uv cache (build-only sdist sources are already excluded by
    # stage_uv_cache). Any per-install venv rebuild —
    # plugin extras, feature changes — resolves entirely from the shipped
    # wheels with zero network access, on every profile of this install.
    payload_cache = out / "uv-cache"
    if payload_cache.exists():
        shutil.rmtree(payload_cache, ignore_errors=True)
    src_cache = cache
    if src_cache.is_dir():
        print(f"  uv-cache: copying {src_cache} → payload...", flush=True)
        stage_uv_cache(src_cache, payload_cache)
        pruned = prune_uv_cache_to_lock(payload_cache, repo_dir)
        print(f"✓ uv-cache (lock-scoped: pruned {pruned} stale entries; offline rebuilds resolve from shipped wheels)", flush=True)
    else:
        raise InstallError("uv-cache", "runtime dependency cache is missing")
    if current_target().startswith("win32-"):
        from scripts.bundles.msix_names import drop_msix_reserved_names
        for tree in drop_msix_reserved_names(out):
            print(f"✓ msix: dropped {tree.as_posix()} (holds a package-reserved name, never read at runtime)")
        git_fact = facts.get("git")
        if git_fact and git_fact.get("entry"):
            # record_tools() below hashes the trimmed tree into facts.json.
            trimmed = trim_portable_git(store_dir / git_fact["entry"])
            if trimmed:
                print(f"✓ git: trimmed {trimmed} unused Vim/git-doc files from staged PortableGit")

    bad = _arch_guard(store_dir)
    for line in bad:
        print(f"✗ arch: {line}")
    if bad:
        raise InstallError("tools", "native architecture verification failed")
    from scripts.bundles.payload import record_tools
    recorded = {name: fact["entry"] for name in names if (fact := facts.get(name)) and "entry" in fact}
    record_tools(out, paths.lockfile_path(), current_target(), recorded)
    from scripts.build.inputs import AgentInputs, RESOURCE_ENV, dependency_site
    from scripts.bundles.native_prepared import publish_prepared

    site = dependency_site(venv_dir, python_fact["version"], current_target())
    (site / "hermes-agent.pth").write_text(
        Path(os.path.relpath(repo_dir, site)).as_posix() + "\n", encoding="utf-8")
    _seal_prepared_site(out=out, site=site, payload_cache=payload_cache, python_bin=python_bin,
                        target=current_target())
    inputs = AgentInputs(
        project=repo_dir / "pyproject.toml", code=repo_dir, repo="hermes-agent",
        placement="contained", target=current_target(), python=python_bin,
        site_packages=site, environment=venv_dir,
        tools=store_dir, pm_runtime=out / "pm-runtime", ref=ref,
        resources={name: repo_dir / name for name in RESOURCE_ENV},
        features=out / "enabled-features.json",
    )
    return publish_prepared(out, source, revision, inputs)


def _link_prepared_cache(payload_cache: Path, site: Path) -> None:
    linked = link_cache_to_venv(payload_cache, site)
    print(f"✓ uv-cache: {linked} files the venv holds byte for byte ship once, as links into it")


def _seal_prepared_site(*, out: Path, site: Path, payload_cache: Path, python_bin: Path, target: str) -> None:
    macos = target.startswith("darwin-")
    windows = target.startswith("win32-")
    if not (macos or windows):
        _link_prepared_cache(payload_cache, site)
    relativize_links(out)
    baked = bake_bytecode(out, python_bin)
    print(f"✓ baked bytecode ({baked['modules']} modules, unchecked-hash, owner-writable caches)")
    if macos or windows:
        packages = HPKG_MACOS_PACKAGES if macos else HPKG_PILOT_PACKAGES
        for info in pack_pilot_site_packages(site, python_bin, packages=packages):
            print(
                f"✓ hpkg: packed {info['package']} into {info['archive']} "
                f"({info['members']} members, {info['pyc_checked']} unchecked-hash pycs verified)"
            )
    if macos:
        # Earlier links would dangle when packing removes loose modules and their metadata.
        _link_prepared_cache(payload_cache, site)
    if windows:
        # Last, so the archive lists each file where the finished venv holds it. A --ref build of a
        # revision without the reader ships every file, as that revision expects.
        archive_path = out / UV_CACHE_ARCHIVE_NAME
        reader = out / "hermes-agent" / "pm" / "uv_cache_archive.py"
        served = pack_uv_cache_archive(payload_cache, archive_path, venv=out / "venv" if reader.is_file() else None)
        shutil.rmtree(long_root(payload_cache))
        print(f"✓ uv-cache: {served} files served, {archive_path.stat().st_size >> 20} MiB of them packed in "
              f"{UV_CACHE_ARCHIVE_NAME} and the rest read from the venv", flush=True)


def finish_native(prepared: Path, frontends: dict[str, Path]) -> int:
    """Consume verified job-local paths. No dependency acquisition or repair."""
    from scripts.build.agent import assemble
    from scripts.build.inputs import AgentInputs
    from scripts.bundles.native_prepared import load_prepared, preparation_lock

    prepared = Path(prepared).absolute()
    if not prepared.name.endswith(".prepared.json") or not prepared.is_file():
        raise ValueError("native preparation is missing or invalid; run preparation again")
    out = prepared.with_name(prepared.name.removesuffix(".prepared.json"))
    with preparation_lock(out):
        (out / "manifest.json").unlink(missing_ok=True)
        inputs = load_prepared(prepared)
        values = asdict(inputs)
        values["frontends"] = {name: Path(path).absolute() for name, path in frontends.items()}
        print("assembling verified payload", flush=True)
        assemble(AgentInputs.from_dict(values), out)
    print(f"✓ manifest ({out / 'manifest.json'})")
    return 0


def _stage_native(args) -> int:
    from pm import paths
    from pm.features import FeatureProbeError
    from pm.package import InstallError

    try:
        prepared = prepare_native(
            out=Path(args.out), ref=args.ref or "HEAD",
            source=getattr(args, "source", None) or paths.repo_root(),
            cache=Path(getattr(args, "cache", None) or os.environ["UV_CACHE_DIR"]),
            tools=getattr(args, "tools", None),
        )
        return finish_native(prepared, getattr(args, "frontends", {}))
    except (InstallError, FeatureProbeError) as exc:
        print(f"✗ {exc}")
        return 1




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tui", type=Path)
    parser.add_argument("--web", type=Path)
    parser.add_argument("--webapp", type=Path)
    args = parser.parse_args()
    args.frontends = {name: path for name in ("tui", "web", "webapp") if (path := getattr(args, name)) is not None}
    return _stage_native(args)


if __name__ == "__main__":
    raise SystemExit(main())
