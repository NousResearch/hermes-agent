"""All-or-nothing save of an approved ``/learn`` proposal.

``agent.learn.review_turn`` hands :func:`apply_all` the resolved targets of one approved proposal.
Under normal operation either every file ends up holding exactly the reviewed text or none changes:

1. **Gate.** Skill targets pass the same content checks ``skill_manage`` applies (user lock,
   frontmatter, size, description budget). When ``skills.write_approval`` is on, the save is refused
   whole: that gate stages skill writes for ``/skills approve`` and is not ours to skip.
2. **Prepare.** Each target is re-read as raw bytes and must still be the reviewed text, resolve to
   the reviewed location and hold the reviewed raw bytes (:func:`bind`); the new
   bytes (the reviewed ``after``, plus the file's own BOM if it had one, no newline translation) are
   written to a fsynced temp file beside it. A failure here (permissions, full disk) touches no target.
3. **Commit.** Just before each rename the target must still resolve to the same location and hold
   the bytes read in step 2; creates
   never clobber a file that appeared meanwhile. A failure rolls back every rename already done.
4. **Scan.** Skills then get the agent-created security scan; a block rolls everything back.
5. **History.** Captured before step 2, recorded once the recovery copies are gone: saved skills
   go to the skill ledger and usage records as a ``skill_manage``
   create/edit would (:func:`skill_md_path` resolves the same skill dirs it does).

:func:`bind` is the matching reader: strict UTF-8, BOM stripped, line endings kept, plus the
fully resolved path and a hash of the raw bytes, which the proposal stores and its digest covers.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from agent.learn.proposal import Current, ProposalError

_BOM = b"\xef\xbb\xbf"


def _read_bytes(path: Path) -> Optional[bytes]:
    """Raw bytes of a regular file, ``None`` when absent; links and non-files are refused."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ProposalError(f"{path} is not a regular file")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _decode(raw: bytes, path: Path) -> str:
    try:
        return raw.removeprefix(_BOM).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProposalError(f"{path} is not UTF-8 text") from exc


def _location(path: Path) -> str:
    """The file a write to *path* would reach: every symlinked parent resolved."""
    return os.path.realpath(path)


def _state(raw: Optional[bytes]) -> str:
    return "absent" if raw is None else "sha256:" + hashlib.sha256(raw).hexdigest()


def bind(path: Path) -> Current:
    """Current text exactly as it would be rewritten (only a leading BOM is set aside), bound to
    the resolved location and the raw bytes (BOM included) it was read from."""
    raw = _read_bytes(path)
    return Current(None if raw is None else _decode(raw, path), _location(path), _state(raw))


@dataclass
class Target:
    """One resolved write: ``skill`` names the skill dir for skill targets, else ``None``."""

    path: Path
    before: str
    after: str
    creates: bool
    location: str  # from :func:`bind` at review time
    state: str
    skill: Optional[str] = None
    _raw: Optional[bytes] = field(default=None, repr=False)
    _tmp: Optional[Path] = field(default=None, repr=False)
    _backup: Optional[Path] = field(default=None, repr=False)
    _made_dirs: list = field(default_factory=list, repr=False)
    _done: bool = field(default=False, repr=False)


def skill_md_path(name: str) -> Path:
    """The SKILL.md ``skill_manage`` would write for *name*: the existing skill wherever
    ``skill_view`` finds it (local tree or ``skills.external_dirs``), else a new one under
    ``skills.create_dir`` or the profile's skills dir."""
    from tools import skill_manager_tool as smt
    found = smt._find_skill(name)
    return (found["path"] if found else smt._resolve_skill_dir(name)) / "SKILL.md"


def _record_history(targets: list[Target], before: dict, session_id: Optional[str]) -> None:
    """Skill ledger (before/after blobs), prompt-cache refresh and usage records, exactly as a
    successful ``skill_manage`` create/edit leaves them; best-effort like there."""
    from tools import skill_manager_tool as smt
    for target in targets:
        if target.skill:
            smt._record_success("create" if target.creates else "edit", target.skill, {}, file_path=None,
                                absorbed_into=None, task_id=None, session_id=session_id,
                                ledger_before=before.get(target.skill))


def _capture_history(targets: list[Target]) -> dict:
    from tools import skill_ledger
    return {t.skill: skill_ledger.capture_before(None if t.creates else t.path.parent, skill=t.skill)
            for t in targets if t.skill}


def _skill_gate(target: Target) -> None:
    from approval import write_approval
    from tools import skill_manager_tool as smt
    from tools.skill_manager_guards import _locked_guard

    if write_approval.write_approval_enabled(write_approval.SKILLS):
        raise ProposalError("skills.write_approval is on, so skill changes go through /skills approve; "
                            "drop the skill lesson or turn the gate off")
    name, action = target.skill or "", "create" if target.creates else "edit"
    if locked := _locked_guard(name, action):
        raise ProposalError(locked.get("error") or f"skill {name!r} is locked")
    err = (smt._validate_name(name) or smt._validate_frontmatter(target.after)
           or smt._validate_content_size(target.after)
           or smt._description_budget_error(target.after, before=None if target.creates else target.before))
    if err:
        raise ProposalError(f"skill {name!r}: {err}")
    if target.creates and (found := smt._find_skill(name)):
        raise ProposalError(f"a skill named {name!r} already exists at {found['path']}")


def _prepare(target: Target) -> None:
    raw = _read_bytes(target.path)
    current = None if raw is None else _decode(raw, target.path)
    if ((current is not None) if target.creates else (current != target.before)) or (
            (_location(target.path), _state(raw)) != (target.location, target.state)):
        raise ProposalError(f"target changed since the proposal was made: {target.path}")
    target._raw = raw
    missing = [p for p in [target.path.parent, *target.path.parent.parents] if not p.exists()]
    for directory in reversed(missing):
        directory.mkdir()
        target._made_dirs.append(directory)
    if target.skill and target.creates:
        from tools.skill_manager_tool import _empty_skill_directory
        if not _empty_skill_directory(target.path.parent):
            raise ProposalError(f"skill directory must be empty and not redirected: {target.path.parent}")
    bom = _BOM if raw is not None and raw.startswith(_BOM) else b""
    mode = (target.path.stat().st_mode & 0o7777) if raw is not None else 0o644
    fd, name = tempfile.mkstemp(prefix=".learn_", dir=target.path.parent)
    target._tmp = Path(name)
    with os.fdopen(fd, "wb") as f:
        f.write(bom + target.after.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.chmod(name, mode)
    if raw is not None:
        fd, backup = tempfile.mkstemp(prefix=".learn_original_", dir=target.path.parent)
        target._backup = Path(backup)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(backup, mode)


def _commit(target: Target) -> None:
    if _location(target.path) != target.location or _read_bytes(target.path) != target._raw:
        raise ProposalError(f"target changed while saving: {target.path}")
    tmp = target._tmp
    assert tmp is not None, "commit before prepare"
    if target.creates:
        os.link(tmp, target.path)  # fails if the file appeared meanwhile: never clobber
        target._done = True
        tmp.unlink()
    else:
        os.replace(tmp, target.path)
    target._tmp, target._done = None, True


class IncompleteRestore(ProposalError):
    """A failed save left one or more targets requiring manual inspection."""


def _discard_backup(target: Target) -> None:
    if target._backup is not None:
        with suppress(OSError):
            target._backup.unlink(missing_ok=True)


def _undo(target: Target) -> None:
    if target._tmp is not None:
        with suppress(OSError):
            target._tmp.unlink()
    if target._done:
        bom = _BOM if (target._raw or b"").startswith(_BOM) else b""
        current = _read_bytes(target.path)
        if current != target._raw:
            if current != bom + target.after.encode("utf-8"):
                raise ProposalError(f"changed during rollback: {target.path}")
            if target._backup is None:
                target.path.unlink()
            else:
                os.replace(target._backup, target.path)
    _discard_backup(target)
    for directory in reversed(target._made_dirs):
        with suppress(OSError):  # rmdir only: anything else put there meanwhile stays
            directory.rmdir()


def _scan(targets: list[Target]) -> None:
    from tools import skill_manager_tool as smt
    for target in targets:
        if target.skill and (err := smt._security_scan_skill(target.path.parent)):
            raise ProposalError(err)


def apply_all(targets: list[Target], session_id: Optional[str] = None) -> None:
    """Write every target or none (see module docstring); raises :class:`ProposalError`."""
    skills = sorted({t.skill for t in targets if t.skill})
    for target in targets:
        if target.skill:
            _skill_gate(target)
    with ExitStack() as locks:
        try:
            if skills:
                from tools.skill_manager_tool import _skill_mutation_locks
                locks.enter_context(_skill_mutation_locks(skills))
            history = _capture_history(targets)  # before any temp file exists beside a skill
            for target in targets:
                _prepare(target)
            for target in targets:
                _commit(target)
            _scan(targets)
        except BaseException as exc:
            failures = []
            for target in reversed(targets):
                try:
                    _undo(target)
                except (OSError, ProposalError) as error:
                    backup = f"; original: {target._backup}" if target._backup else " (new file)"
                    failures.append(f"{target.path}: {error}{backup}")
            if failures:
                raise IncompleteRestore(f"{exc}. Check these files:\n" + "\n".join(failures)) from exc
            if isinstance(exc, ProposalError):
                raise
            if isinstance(exc, OSError):
                raise ProposalError(f"could not write {getattr(exc, 'filename', None) or 'a target'}: "
                                    f"{exc.strerror or exc}") from exc
            raise
        for target in targets:
            _discard_backup(target)
        _record_history(targets, history, session_id)  # best-effort, after the recovery copies are gone
