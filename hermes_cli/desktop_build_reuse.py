"""Reuse a packaged desktop app across commits that changed none of its build inputs.

``hermes update`` used to rebuild and repackage the Electron app (6-38 min on Windows) whenever HEAD
moved, because ``_packaged_desktop_current_for_head`` requires the app's baked commit to BE HEAD. The
freshness receipt already proves everything else the build reads is byte-identical; the baked
install stamp is the one input it cannot see, since only a build rewrites it. This module answers
the missing half: would a build at HEAD bake a stamp that differs in anything but commit provenance?

The reused app keeps naming the commit it was really built from (never rewritten: the running app
compares its boot stamp with the one on disk and would relaunch into the "swap" forever). Every
reader of that commit tolerates an older one: bundle skew counts only desktop runtime-path commits
since it, which identical inputs rule out, and bootstrap repair follows the checkout's own HEAD.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Optional


def _stamp_drift(project_root: Path, baked: Path, env: dict) -> Optional[list[str]]:
    """Fields a build at HEAD would bake differently, or None when that cannot be told."""
    from pm import installed_package

    installed = installed_package("node")
    if installed is None or installed.binary is None:
        return None
    try:
        result = subprocess.run(
            [str(installed.binary), str(project_root / "scripts/build/desktop-reuse.mjs"),
             "--source", str(project_root), "--baked", str(baked)],
            cwd=project_root, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60, check=True,
        )
        drift = json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return drift if isinstance(drift, list) else None


def packaged_desktop_reusable(desktop_dir: Path, project_root: Path, env: dict) -> Optional[str]:
    """The commit the packaged app was built from, when it can stand for HEAD unchanged.

    Requires a current freshness receipt for the packaged bundle (inputs and output intact, not
    torn, native binary present) whose baked stamp is the prepared stamp that receipt covers, and a
    stamp a build at HEAD would bake that differs only in commit provenance. Anything unreadable
    means build.
    """
    from hermes_cli.main_desktop import _desktop_build_needed, _packaged_resources_dir

    resources = _packaged_resources_dir(desktop_dir)
    if resources is None:
        return None
    baked_path = resources / "install-stamp.json"
    try:
        baked = json.loads(baked_path.read_text(encoding="utf-8-sig"))
        prepared = json.loads((desktop_dir / "build/install-stamp.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    commit = baked.get("commit") if isinstance(baked, dict) else None
    if not isinstance(commit, str) or not commit or prepared != baked:
        return None
    if _desktop_build_needed(desktop_dir, project_root, source_mode=False):
        return None
    if sys.platform == "win32":
        # The build resolves HEAD and branch with PM's git (build_prepared_desktop); so must this.
        import pm
        env = pm.ensure("git", base_env=env).env
    return commit if _stamp_drift(project_root, baked_path, env) == [] else None


def _is_module(name: str) -> bool:
    # AppleDouble ``._*.mjs`` sidecars can appear after packing and are not modules.
    return name.startswith("electron-") and name.endswith(".mjs")


def _indexed_modules(archive: Path) -> dict[str, str]:
    """SHA-256 of each main-process module in ``dist`` that an ``app.asar`` header indexes."""
    with archive.open("rb") as stream:
        size_payload, header_size, _string_size, json_size = struct.unpack("<4I", stream.read(16))
        if size_payload != 4 or json_size > header_size or header_size > archive.stat().st_size:
            raise ValueError("invalid ASAR header")
        files = json.loads(stream.read(json_size))["files"]["dist"]["files"]
    indexed = {}
    for name, entry in files.items():
        if _is_module(name):
            integrity = entry["integrity"]
            digest = integrity["hash"]
            if (not entry["unpacked"] or integrity["algorithm"] != "SHA256"
                    or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
                raise ValueError(f"no comparable index entry for {name}")
            indexed[name] = digest
    return indexed


def _archive_disagrees(dist: Path) -> bool:
    """Whether ``app.asar`` indexes other main-process modules than the ones unpacked beside it.

    Electron reads those modules from disk but resolves their imports through the archive's index.
    Only these modules are compared: macOS signing rewrites native binaries after packing.
    """
    if dist.parent.name != "app.asar.unpacked":
        return False
    try:
        indexed = _indexed_modules(dist.parents[1] / "app.asar")
        present = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in dist.iterdir() if _is_module(path.name)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return False
    return indexed != present


def desktop_product_current(project_root: Path, dist: Path) -> bool:
    """Whether the Desktop build in *dist* is current and, when packaged, matches its ``app.asar``."""
    from hermes_cli.source_build import source_product_current

    return source_product_current(project_root, "desktop", dist) and not _archive_disagrees(dist)
