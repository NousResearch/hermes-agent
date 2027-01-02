"""Plugin provenance: the 2x2 reconciliation of install metadata.

Row-presence says "hermes installed this" (the .install-metadata.json
sidecar); ``.git``-presence cross-checks it. The reconciliation IS the
disambiguation — ``source`` alone does not distinguish a git install
from a manual copy (settled 2026-09-03, plugin-auto-update plan):

  row+git or verified subtree receipt = git install — updatable via the recorded source
  neither   = manual drop      — not auto-updatable, listed as such
  git only  = self-cloned      — adoptable; origin URL carried ready
  row only without verified subtree receipt = provenance drift — reinstall remedy

Pure functions over (plugins_dir, sidecar rows) — no globals, no
network, fully testable. The sidecar remains the single authority for
what *hermes* installed; this module only reads it.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class ProvenanceClass(Enum):
    GIT = "git"
    MANUAL = "manual"
    SELF_CLONED = "self-cloned"
    DRIFT = "drift"


@dataclass
class Provenance:
    name: str
    klass: ProvenanceClass
    path: Path
    row: Optional[dict] = None          # the sidecar row, when present
    origin_url: Optional[str] = None    # self-cloned: the .git remote
    saved_update_url: Optional[str] = None  # the row's saved feed tag


def read_sidecar_rows(plugins_dir: Path) -> dict:
    """The install-metadata rows for this plugins dir; {} when absent
    or unreadable (manual-only installs never wrote one)."""
    sidecar = plugins_dir / ".install-metadata.json"
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):  # ValueError: bad JSON and bytes that are not UTF-8
        return {}
    return data if isinstance(data, dict) else {}


def _git_origin_url(plugin_dir: Path) -> Optional[str]:
    """origin's URL from the installed .git — remote get-url on a real
    repo, config-file parse as the fallback (works for partial/copy
    installs where git refuses)."""
    # fast path: real git repo. Same resolver as install/update: PATH may be minimal
    # (gateway service, Windows without Git on PATH); no git → straight to the config parse.
    from hermes_cli.plugins_cmd import _resolve_git_executable

    git = _resolve_git_executable()
    if git is not None:
        try:
            proc = subprocess.run(
                [git, "-C", str(plugin_dir), "remote", "get-url", "origin"],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                url = (proc.stdout or "").strip()
                if url:
                    return url
        except (OSError, subprocess.TimeoutExpired):
            pass
    # fallback: parse .git/config directly (a .git dir with a config
    # file is all the adopt path needs)
    config = plugin_dir / ".git" / "config"
    if not config.is_file():
        return None
    try:
        text = config.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    in_origin = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == '[remote "origin"]':
            in_origin = True
            continue
        if stripped.startswith("["):
            in_origin = False
            continue
        if in_origin and stripped.startswith("url"):
            _, _, value = stripped.partition("=")
            url = value.strip()
            return url or None
    return None


def _relative_parts(value: str) -> tuple[str, ...] | None:
    """Canonical git-relative paths only; never let receipts access outside a plugin."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return None
    parts = tuple(value.split("/"))
    if any(not p or p in (".", "..") or p.lower() == ".git" or
           any(ord(ch) < 32 for ch in p) for p in parts):
        return None
    return parts


def _subdir_source(row: dict) -> tuple[str, str] | None:
    source, revision = row.get("source"), row.get("revision")
    if not isinstance(source, str) or source.count("#") != 1:
        return None
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        return None
    try:
        # Keep the installer's canonical source rules, including credential scrubbing.
        from hermes_cli.plugins_cmd import _canonical_source, _resolve_git_url
        url, subdir = _resolve_git_url(source)
        if not subdir or not _relative_parts(subdir) or _canonical_source(url, subdir) != source:
            return None
    except (ValueError, TypeError):
        return None
    return subdir, revision


def _tracked_digest(root: Path, rel: str, *, blob: str | None = None) -> str | None:
    parts = _relative_parts(rel)
    if parts is None or root.is_symlink():
        return None
    path = root
    try:
        for part in parts:
            path = path / part
            if path.is_symlink():
                return None
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            return None
        digest = hashlib.sha256()
        git_blob = hashlib.sha1(f"blob {info.st_size}".encode() + b"\0") if blob else None
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
                if git_blob is not None:
                    git_blob.update(chunk)
        if git_blob is not None and git_blob.hexdigest() != blob:
            return None
        return digest.hexdigest()
    except OSError:
        return None


def make_subdir_receipt(clone: Path, target: Path, source: str, revision: str,
                        git_exe: str | None) -> dict | None:
    """Record the actual tracked bytes of a native, immutable subdirectory checkout.

    Unsupported trees (e.g. submodules/smudge filters) conservatively get no receipt.
    Publication is still governed by the existing installer scan/consent transaction.
    """
    parsed = _subdir_source({"source": source, "revision": revision})
    if parsed is None or not git_exe:
        return None
    subdir, revision = parsed
    try:
        tree = subprocess.run(
            [git_exe, "-C", str(clone), "--literal-pathspecs", "ls-tree", "-r", "-z", revision, "--", subdir],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30
        ).stdout
        files = {}
        for raw in tree.split(b"\0"):
            if not raw:
                continue
            head, raw_path = raw.split(b"\t", 1)
            mode, kind, object_id = head.decode("ascii").split()
            path = raw_path.decode("utf-8")
            if mode not in ("100644", "100755") or kind != "blob" or not path.startswith(subdir + "/"):
                return None
            rel = path[len(subdir) + 1:]
            digest = _tracked_digest(target, rel, blob=object_id)
            if digest is None or rel in files:
                return None
            files[rel] = digest
        if not files:
            return None
        return {"format": 1, "source": source, "revision": revision, "files": files}
    except (OSError, ValueError, UnicodeError, subprocess.SubprocessError):
        return None


def verified_subdir_receipt(plugin_dir: Path, row: dict) -> bool:
    """A managed monorepo subtree has no .git by design, but all tracked bytes
    must match the receipt created by the native installer at that source/ref."""
    receipt = row.get("subdir_receipt")
    if _subdir_source(row) is None or not isinstance(receipt, dict) or receipt.get("format") != 1:
        return False
    if receipt.get("source") != row.get("source") or receipt.get("revision") != row.get("revision"):
        return False
    files = receipt.get("files")
    if not isinstance(files, dict) or not files:
        return False
    return all(isinstance(rel, str) and isinstance(digest, str) and
               re.fullmatch(r"[a-f0-9]{64}", digest) and _tracked_digest(plugin_dir, rel) == digest
               for rel, digest in files.items())


def plugins_provenance(plugins_dir: Path) -> list[Provenance]:
    """Classify every plugin dir under plugins_dir per the 2x2."""
    rows = read_sidecar_rows(plugins_dir)
    out: list[Provenance] = []
    if not plugins_dir.is_dir():
        return out
    try:
        entries = sorted(plugins_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return out
    for plugin_dir in entries:
        if not plugin_dir.is_dir() or plugin_dir.name.startswith("."):
            continue
        has_git = (plugin_dir / ".git").exists()
        row = rows.get(plugin_dir.name)
        row = row if isinstance(row, dict) else None

        if row and (has_git or verified_subdir_receipt(plugin_dir, row)):
            klass = ProvenanceClass.GIT
        elif row and not has_git:
            klass = ProvenanceClass.DRIFT
        elif has_git and not row:
            klass = ProvenanceClass.SELF_CLONED
        else:
            klass = ProvenanceClass.MANUAL

        out.append(
            Provenance(
                name=plugin_dir.name,
                klass=klass,
                path=plugin_dir,
                row=row,
                origin_url=_git_origin_url(plugin_dir) if klass is ProvenanceClass.SELF_CLONED else None,
                saved_update_url=(row or {}).get("update_url") or None,
            )
        )
    return out