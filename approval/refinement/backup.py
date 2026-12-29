"""Require a recoverable copy of every file in an approved skill refinement."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

from agent import curator_backup


def _archive_name(target: Path) -> str:
    skills = curator_backup._skills_dir()
    local = skills.resolve()
    # Curator archives the link itself, not the file it points at. Allow a
    # resolved profile home but no redirected component below the skills root.
    base = skills if target.is_relative_to(skills) else local
    if not target.is_relative_to(base):
        raise ValueError("Curator snapshots do not cover external skill refinements.")
    real = target.resolve()
    if real != local / target.relative_to(base) or not target.is_file():
        raise ValueError("Refinement requires a regular local file without symlinks.")
    name = real.relative_to(local).as_posix()
    if curator_backup._excluded_member(tarfile.TarInfo(name)):
        raise ValueError(f"Curator snapshots exclude '{name}'.")
    return name


def check_target(root: Path, target: Path) -> None:
    """Reject unsupported roots before offering a refinement for approval."""
    if not target.is_relative_to(root):
        raise ValueError("Refinement target is outside the selected skill.")
    _archive_name(target)


def snapshot_targets(targets: dict[Path, str], *, candidate_id: str = "") -> Path:
    """Verify one Curator snapshot against every approved pre-write byte digest."""
    expected = {_archive_name(path): digest for path, digest in targets.items()}
    if not expected:
        raise ValueError("No refinement targets to back up.")
    snapshot = curator_backup.snapshot_skills(reason=f"pre-refinement {candidate_id}".rstrip())
    if snapshot is None:
        raise RuntimeError("Refinement requires a Curator snapshot. Check curator.backup.enabled and disk space.")
    # Scan the compressed archive once even for a multi-skill batch. Never
    # extract links or assume a successful snapshot captured the staged bytes.
    try:
        with tarfile.open(snapshot / curator_backup._ARCHIVE_NAME, "r:gz") as archive:
            for member in archive:
                if member.name not in expected or not member.isfile():
                    continue
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Cannot read '{member.name}' from Curator snapshot.")
                with source:
                    digest = hashlib.sha256()
                    while chunk := source.read(65536):
                        digest.update(chunk)
                if digest.hexdigest() != expected.pop(member.name):
                    raise RuntimeError(f"Refinement base changed in Curator snapshot for '{member.name}'.")
    except (OSError, EOFError, tarfile.TarError) as exc:
        raise RuntimeError(f"Cannot verify Curator snapshot: {exc}") from exc
    if expected:
        raise RuntimeError(f"Curator snapshot did not cover: {', '.join(sorted(expected))}.")
    return snapshot
