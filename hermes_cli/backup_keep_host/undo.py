"""Create and extend Undo snapshots and track profile ownership across retries."""
from __future__ import annotations

import copy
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
from hermes_constants import PROFILE_ID_RE, named_profile_has_identity
from utils import atomic_write_text, fsync_directory, mkstemp_beside

logger = logging.getLogger(__name__)

_UNDO_PREFIX = "pre-transfer-"
_UNDO_KEEP = 3
_UNFINISHED_MARKER = ".transfer-unfinished"
# In an undo point: the profiles the agent had and those introduced by this transfer.
_PROFILES_MANIFEST = ".keep-host-profiles.json"


class KeepHostRefused(RuntimeError):
    """The keep-host import stopped before it wrote anything."""


def create_undo_point(root: Path, external_targets: Mapping[str, Path], before: set[str]) -> Optional[Path]:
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
    atomic_write_text(manifest, _profile_manifest(before, set()), mode=0o600)
    entries[_PROFILES_MANIFEST] = manifest
    out = backups / f"{_UNDO_PREFIX}{datetime.now():%Y-%m-%d-%H%M%S}-{secrets.token_hex(3)}.zip"
    return _write_full_zip_backup(out, root, [(path, Path(arc)) for arc, path in entries.items()])


def _extend_undo_point(undo: Path, external_targets: Mapping[str, Path], introduced: set[str]) -> Optional[Path]:
    """Record profiles introduced on retry and extend the unfinished undo point with files at
    ``external_targets`` it lacks: running that import again can replace files its first run left
    out. The archive is extended in a copy beside it, flushed, and renamed over it: never written in
    place, so a failure (``OSError``) leaves the undo point as it was. None when one is a link."""
    with zipfile.ZipFile(undo) as zf:
        held = set(zf.namelist())
        before, created = _undo_profiles(zf, "")
    additions = introduced - before - created
    missing = {name: target for name, target in external_targets.items()
               if name not in held and (target.is_symlink() or target.is_file())}
    if any(target.is_symlink() for target in missing.values()):
        logger.warning("Undo point cannot include linked external state: %s", undo)
        return None
    if missing or additions:
        fd, staged = mkstemp_beside(undo, suffix=".partial")
        try:
            with open(fd, "wb") as out:
                if additions:
                    _replace_profile_manifest(undo, out, _profile_manifest(before, created | additions))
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


def _profile_manifest(before: set[str], created: set[str]) -> str:
    return json.dumps({"before": sorted(before), "published": sorted(created)})


def _replace_profile_manifest(undo: Path, out, manifest: str) -> None:
    # ZIP append would leave duplicate manifest entries. Stream the other members unchanged.
    with zipfile.ZipFile(undo) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            if info.filename != _PROFILES_MANIFEST:
                with src.open(info) as reader, dst.open(copy.copy(info), "w") as writer:
                    shutil.copyfileobj(reader, writer)
        dst.writestr(_PROFILES_MANIFEST, manifest)


def _undo_profiles(zf: zipfile.ZipFile, prefix: str) -> tuple[set[str], set[str]]:
    try:
        names = json.loads(zf.read(f"{prefix}{_PROFILES_MANIFEST}").decode("utf-8-sig"))
    except KeyError:
        return set(), set()
    except ValueError as exc:
        raise KeepHostRefused(f"the undo point's profile list is unreadable ({exc}); nothing was restored") from exc
    if isinstance(names, list):  # Older undo points recorded only the original names.
        return set(map(str, names)), set()
    if isinstance(names, dict) and isinstance(names.get("before"), list):
        # The older `created` field recorded intent, not successful publication.
        published = names.get("published")
        return set(map(str, names["before"])), set(map(str, published)) if isinstance(published, list) else set()
    return set(), set()
