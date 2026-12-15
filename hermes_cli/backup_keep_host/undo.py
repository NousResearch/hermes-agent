"""Create and extend Undo snapshots and track profile ownership across retries."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import secrets
import shutil
import zipfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Optional

from hermes_cli.backup import _collect_external_entries, _write_full_zip_backup
from hermes_cli.default_soul import DEFAULT_SOUL_MD
from hermes_cli.env_loader import dotenv_bytes_for_load
from hermes_constants import PROFILE_ID_RE, _PROFILE_IDENTITY_MARKERS, named_profile_has_identity
from utils import atomic_write_text, fsync_directory, mkstemp_beside

logger = logging.getLogger(__name__)

_UNDO_PREFIX = "pre-transfer-"
_UNDO_KEEP = 3
_UNFINISHED_MARKER = ".transfer-unfinished"
# In an undo point: the profiles the agent had and those introduced by this transfer.
_PROFILES_MANIFEST = ".keep-host-profiles.json"


class KeepHostRefused(RuntimeError):
    """The keep-host import stopped before it wrote anything."""


def create_undo_point(root: Path, external_targets: Mapping[str, Path], before: set[str],
                      pending: dict[str, str]) -> Optional[Path]:
    """A full backup of ``root`` as ``hermes backup`` collects it (the memory provider's files outside
    the home included), plus the existing files at ``external_targets``, the paths the archive's
    ``_external/`` members are written to, each under the name it maps from (one that restores to it).
    None when it could not be written whole."""
    entries: dict[str, Path] = {}
    for name, target in external_targets.items():
        if target.is_symlink():
            logger.warning("Undo point cannot include linked external state: %s", target)
            return None
        if target.is_file():
            entries[name] = target
    # A planned file is held once, under its planned name: the collector names it by its real path,
    # which need not restore to it (a declared link to a folder named ``a\b``).
    planned = {path.resolve() for path in entries.values()}
    entries.update({arcname: path for path, arcname in _collect_external_entries()[0]
                    if arcname not in entries and path.resolve() not in planned})
    backups = root / "backups"
    backups.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = backups / _PROFILES_MANIFEST
    atomic_write_text(manifest, _profile_manifest(before, set(), pending), mode=0o600)
    entries[_PROFILES_MANIFEST] = manifest
    out = backups / f"{_UNDO_PREFIX}{datetime.now():%Y-%m-%d-%H%M%S}-{secrets.token_hex(3)}.zip"
    try:
        return _write_full_zip_backup(out, root, [(path, Path(arc)) for arc, path in entries.items()])
    finally:
        manifest.unlink(missing_ok=True)


def _extend_undo_point(undo: Path, external_targets: Mapping[str, Path], introduced: set[str],
                       pending: Mapping[str, str] | None = None) -> Optional[Path]:
    """Record profiles introduced on retry and extend the unfinished undo point with files at
    ``external_targets`` it lacks: running that import again can replace files its first run left
    out. The archive is extended in a copy beside it, flushed, and renamed over it: never written in
    place, so a failure (``OSError``) leaves the undo point as it was. None when one is a link."""
    with zipfile.ZipFile(undo) as zf:
        held = set(zf.namelist())
        before, created, unfinished = _undo_profiles(zf, "")
    additions = introduced - before - created
    missing = {name: target for name, target in external_targets.items()
               if name not in held and (target.is_symlink() or target.is_file())}
    if any(target.is_symlink() for target in missing.values()):
        logger.warning("Undo point cannot include linked external state: %s", undo)
        return None
    unfinished.update(pending or {})
    if missing or additions or pending:
        fd, staged = mkstemp_beside(undo, suffix=".partial")
        try:
            with open(fd, "wb") as out:
                if additions or pending:
                    owned = created | additions
                    partial = {n: v for n, v in unfinished.items() if n not in owned and n not in before}
                    _replace_profile_manifest(undo, out, _profile_manifest(before, owned, partial))
                else:
                    with undo.open("rb") as src:
                        shutil.copyfileobj(src, out)
            with zipfile.ZipFile(staged, "a", zipfile.ZIP_DEFLATED) as zf:
                for name, target in missing.items():
                    zf.write(target, name)
            with open(staged, "rb+") as flushed:
                os.fsync(flushed.fileno())
            os.replace(staged, undo)  # the copy fallbacks of atomic_replace() write over the undo point
            fsync_directory(undo.parent)
        finally:
            Path(staged).unlink(missing_ok=True)  # gone once swapped in
    return undo


def _profile_names(root: Path) -> set[str]:
    profiles = root / "profiles"
    return {p.name for p in profiles.iterdir() if PROFILE_ID_RE.match(p.name) and not p.is_symlink()
            and p.is_dir() and named_profile_has_identity(p)} if profiles.is_dir() else set()


def _profile_manifest(before: set[str], created: set[str], pending: dict[str, str] | None = None) -> str:
    return json.dumps({"before": sorted(before), "published": sorted(created), "pending": pending or {}})


def _directory_receipt(home: Path) -> str:
    info = home.stat()
    return f"dir:{info.st_dev}:{info.st_ino}"


def _identity_receipt(path: Path, marker: str) -> str:
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        return f"{marker}:{info.st_dev}:{info.st_ino}:{hashlib.file_digest(stream, 'sha256').hexdigest()}"


def _pending_receipt(path: Path, marker: str) -> str:
    original = _identity_receipt(path, marker)
    if marker == ".env":
        raw = path.read_bytes()
        sanitized = dotenv_bytes_for_load(raw)
        if sanitized != raw:
            return f"{original}|{_directory_receipt(path.parent)}:{hashlib.sha256(sanitized).hexdigest()}"
    return original


def _matches_identity(path: Path, receipt: str) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    original, _, sanitized = receipt.partition("|")
    current = _identity_receipt(path, path.name)
    if current == original:
        return True
    # Only the gateway rewrite may replace the inode, not the profile directory.
    digest = current.rsplit(":", 1)[1]
    return path.name == ".env" and sanitized == f"{_directory_receipt(path.parent)}:{digest}"


def _partial_profiles(root: Path, pending: dict[str, str]) -> set[str]:
    # A failed config can leave just the reservation directory. Never claim a later profile.
    partial = set()
    for name, receipt in pending.items():
        home = root / "profiles" / name
        if not PROFILE_ID_RE.fullmatch(name) or home.is_symlink() or not home.is_dir():
            continue
        marker = receipt.partition(":")[0] if isinstance(receipt, str) else ""
        if marker in _PROFILE_IDENTITY_MARKERS:
            path = home / marker
            try:
                if _matches_identity(path, receipt):
                    partial.add(name)
            except OSError as exc:
                logger.warning("Cannot verify interrupted transfer of %s: %s", name, exc)
            continue
        # A gateway restart seeds a default SOUL.md even without bot credentials.
        if receipt == _directory_receipt(home):
            markers = {p.name for p in home.iterdir() if p.name in _PROFILE_IDENTITY_MARKERS}
            soul = home / "SOUL.md"
            if not markers or (markers == {"SOUL.md"} and not soul.is_symlink()
                               and soul.read_bytes() == DEFAULT_SOUL_MD.replace("\n", os.linesep).encode()):
                partial.add(name)
    return partial


def _replace_profile_manifest(undo: Path, out, manifest: str) -> None:
    # ZIP append would leave duplicate manifest entries. Stream the other members unchanged.
    with zipfile.ZipFile(undo) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            if info.filename != _PROFILES_MANIFEST:
                with src.open(info) as reader, dst.open(copy.copy(info), "w") as writer:
                    shutil.copyfileobj(reader, writer)
        dst.writestr(_PROFILES_MANIFEST, manifest)


def _undo_profiles(zf: zipfile.ZipFile, prefix: str) -> tuple[set[str], set[str], dict[str, str]]:
    try:
        names = json.loads(zf.read(f"{prefix}{_PROFILES_MANIFEST}").decode("utf-8-sig"))
    except KeyError:
        return set(), set(), {}
    except ValueError as exc:
        raise KeepHostRefused(f"the undo point's profile list is unreadable ({exc}); nothing was restored") from exc
    if isinstance(names, list):  # Older undo points recorded only the original names.
        return set(map(str, names)), set(), {}
    if isinstance(names, dict) and isinstance(names.get("before"), list):
        # The older `created` field recorded intent, not successful publication.
        published = names.get("published")
        owned = set(map(str, published)) if isinstance(published, list) else set()
        pending = names.get("pending")
        return set(map(str, names["before"])), owned, pending if isinstance(pending, dict) else {}
    return set(), set(), {}
