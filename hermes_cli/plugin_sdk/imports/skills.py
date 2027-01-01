"""List a profile's skills, and install one a plugin staged in its own data folder."""

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .target import SkillPreview, Target, outcome

if TYPE_CHECKING:
    from tools.skills_hub import HubLockFile
    from tools.skills_hub_models import SkillBundle

_SOURCE, _TRUST = "import", "community"


class _Refused(Exception):
    """Hermes does not take this skill; the message says why."""


def installed_skills(target: Target) -> list[dict[str, Any]]:
    from agent.skill_utils import iter_skill_index_files
    from hermes_cli.home_layout import HomeLayout

    root = HomeLayout.for_home(target.source).skills_dir
    rows = []
    for skill_md in iter_skill_index_files(root, "SKILL.md") if root.is_dir() else ():
        category, folder = os.path.split(skill_md.parent.relative_to(root))
        if folder and not any(part.startswith(".") for part in (*Path(category).parts, folder)):
            rows.append({"category": Path(category).as_posix() if category else "", "folder": folder,
                         "files": _digests(skill_md.parent)})
    return rows


def _digests(folder: Path) -> dict[str, str]:
    found = {}
    for path in _walk(folder):
        if path.is_file():
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                digest = ""
            found[path.relative_to(folder).as_posix()] = digest
    return found


def _fail(error: OSError) -> None:
    raise error


def _walk(folder: Path) -> Iterator[Path]:
    """Everything below *folder*, links included but never followed."""
    for parent, folders, files in os.walk(folder, onerror=_fail):
        yield from (Path(parent, name) for name in (*folders, *files))


def install_skill(target: Target, data_dir: Path, category: str, folder: str, staged: str, replace: bool,
                  category_note: str) -> dict[str, str]:
    """*data_dir* is the calling plugin's own folder in its own profile: the only place a skill is taken from."""
    from hermes_cli.skill_catalog.provenance import CatalogError
    from tools.skill_revocation import SkillRevoked
    from tools.skills_hub_install import hub_install_lock

    try:
        bundle = _read_bundle(_staged_folder(Path(staged), data_dir), folder)
        with ExitStack() as stack:
            if not target.dry_run:
                try:  # as `hermes skills install`: a filesystem without locks installs unlocked
                    stack.enter_context(hub_install_lock())
                except TimeoutError:
                    raise
                except OSError:
                    pass
            return _install(target, bundle, category, replace, _checked_note(category_note))
    except (_Refused, SkillRevoked, CatalogError) as refusal:
        return outcome("refused", str(refusal))


def _staged_folder(staged: Path, data_dir: Path) -> Path:
    from tools.skills_hub_install import _is_path_redirect

    path = staged if staged.is_absolute() else data_dir / staged
    root = next((base for base in (data_dir, data_dir.resolve()) if path.is_relative_to(base)), None)
    if root is None or path == root or os.pardir in path.parts:
        raise _Refused("The staged skill must be a folder inside the plugin's own data folder")
    step = root
    for part in path.relative_to(root).parts:
        step /= part
        if _is_path_redirect(step):
            raise _Refused(f"The staged skill is reached through a link: {step.name}")
    if not path.is_dir():
        raise _Refused("The staged skill folder does not exist")
    return path


def _read_bundle(source: Path, folder: str) -> "SkillBundle":
    """Read every file once, so what is checked is what is installed."""
    from tools.skills_hub_install import _is_path_redirect
    from tools.skills_hub_models import SkillBundle

    files: dict[str, str | bytes] = {}
    executables = set()
    for path in _walk(source):
        name = path.relative_to(source).as_posix()
        mode = path.lstat().st_mode
        if _is_path_redirect(path) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise _Refused(f"The staged skill holds a link or special file: {name}")
        if stat.S_ISREG(mode):
            files[name] = path.read_bytes()
            if mode & 0o111:
                executables.add(name)
    if "SKILL.md" not in files:
        raise _Refused("The staged skill has no SKILL.md")
    return SkillBundle(name=folder, files=files, source=_SOURCE, identifier=folder, trust_level=_TRUST,
                       executables=frozenset(executables))


def _checked_note(note: str) -> str:
    """The category description as one line. It reaches the system prompt, so it is scanned like a memory."""
    from tools.memory_tool_store import _scan_memory_content

    line = " ".join(note.split())
    if line and (refused := _scan_memory_content(line)):
        raise _Refused(f"The category description was refused: {refused}")
    return line


def _destination(category: str, folder: str) -> Path:
    from hermes_cli.skill_catalog import provenance
    from tools.skills_hub_install import _check_install_target, resolve_install_dir

    if any(part.startswith(".") for part in (*category.replace("\\", "/").split("/"), folder)):
        raise _Refused("A skill folder or category cannot start with a dot")
    try:
        destination = resolve_install_dir(folder, category)
        _check_install_target(destination)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc
    provenance.refuse(destination)
    return destination


def _install(target: Target, bundle: "SkillBundle", category: str, replace: bool, note: str) -> dict[str, str]:
    from tools import skill_revocation
    from tools.skills_hub import HubLockFile, _skills_dir
    from tools.skills_hub_install import _without_catalog_markers, bundle_content_hash
    from tools.skills_hub_models import _is_bytecode_path

    destination = _destination(category, bundle.name)
    bundle.files = _without_catalog_markers(bundle.files)
    place = destination.relative_to(_skills_dir().resolve())
    if any(place in earlier.parents or earlier in place.parents for earlier in target.previewed_skills):
        raise _Refused("A skill folder cannot also be a category")  # `_destination` sees only what is on disk
    files = {name: _sha256(data) for name, data in bundle.files.items()}
    previewed = target.previewed_skills.get(place)
    present = previewed is not None or destination.exists()
    if present:
        installed = previewed.files if previewed else {
            name: digest for name, digest in _digests(destination).items() if not _is_bytecode_path(name)}
        if installed == files:
            return outcome("unchanged")
        lock = HubLockFile()
        if damage := lock.damage():
            raise RuntimeError(damage)
        if _hub_installed(lock, destination, _skills_dir().resolve()):
            return outcome("conflict", "The Skills Hub installed the skill in this folder")
        if not replace:
            return outcome("conflict", "Another skill is already in this folder")
    if not target.dry_run:
        skill_revocation.refresh()
    skill_revocation.refuse_install(bundle.identifier, bundle.source, bundle.metadata, bundle_content_hash(bundle))
    with _unpacked(bundle, place) as (staged_root, folder):
        if taken := _taken_name(target, staged_root, destination):
            return outcome("conflict", taken)
        if target.dry_run:
            caution = _scan(folder)[1]
            target.previewed_skills[place] = SkillPreview(files, {
                md.relative_to(staged_root): md.read_bytes() for md in folder.rglob("SKILL.md") if md.is_file()})
            return outcome("replaced" if present else "added", caution)
    backup, caution = _put(target, bundle, destination, present)
    _describe(destination.parent, _skills_dir().resolve(), note)
    return outcome("replaced" if present else "added", caution, backup)


@contextmanager
def _unpacked(bundle: "SkillBundle", place: Path) -> Iterator[tuple[Path, Path]]:
    """*bundle* at *place* below a throwaway skills folder, to check it as it would be installed: that skills
    folder and the skill's own."""
    from tools.skills_hub_models import _validate_bundle_rel_path

    with tempfile.TemporaryDirectory(prefix="hermes-import-") as scratch:
        folder = Path(scratch, place)
        for name, data in bundle.files.items():
            try:
                path = folder.joinpath(*_validate_bundle_rel_path(name).split("/"))
            except ValueError as exc:
                raise _Refused(str(exc)) from exc
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        yield Path(scratch), folder


def _taken_name(target: Target, staged_root: Path, destination: Path) -> str:
    """Why a name of a skill in *staged_root* would be ambiguous in the profile, or ``""``. A name is whatever
    `skill_view` finds the skill by, and only a tie it would refuse counts. A dry run counts the skills it has
    accepted, in place of what is on disk in their folders."""
    from agent.skill_utils import TIER_LOCAL, iter_skill_index_files, pick_skill_candidate, skill_candidate_rank
    from tools.skill_revocation import load_refusal
    from tools.skills_tool import (
        _collect_skill_candidates, _declared_skill_name, _skills_dir, skill_lookup_path_error,
    )

    def tied(found: list[tuple[Path, Path]]) -> bool:
        return len(found) > 1 and pick_skill_candidate(
            [(TIER_LOCAL, "", skill_candidate_rank(md, base), md) for base, md in found])[0] is None

    def within(md: Path, folders: list[Path]) -> bool:
        return any(_same_folder(parent, folder) for parent in md.resolve().parents for folder in folders)

    def where(base: Path, md: Path) -> str:
        return md.relative_to(base).as_posix().removesuffix("/SKILL.md")

    root = _skills_dir()
    place = destination.relative_to(root.resolve())
    replaced = [root.resolve() / earlier for earlier in target.previewed_skills]
    names = dict.fromkeys(name for md in iter_skill_index_files(staged_root, "SKILL.md") for name in (
        md.parent.name, _declared_skill_name(md), md.parent.relative_to(staged_root).as_posix())
        if isinstance(name, str))
    with tempfile.TemporaryDirectory(prefix="hermes-import-") as scratch:
        accepted = Path(scratch)
        for preview in target.previewed_skills.values():
            for path, content in preview.manifests.items():
                (accepted / path).parent.mkdir(parents=True, exist_ok=True)
                (accepted / path).write_bytes(content)
        for name in names:
            if not name or skill_lookup_path_error(name):  # nothing the lookup accepts
                continue
            incoming = [(staged_root, md) for _, md in _collect_skill_candidates(name, None, [staged_root])]
            on_disk = _collect_skill_candidates(name, None, [root]) if root.is_dir() else ()
            now = [(root, md) for folder, md in on_disk
                   if not within(md, replaced) and not load_refusal(md, folder, root.parent)]
            now += [(accepted, md) for _, md in _collect_skill_candidates(name, None, [accepted])]
            others = [(base, md) for base, md in now if not (
                md.is_relative_to(accepted / place) if base == accepted else within(md, [destination]))]
            if not tied([*others, *incoming]):  # a shallower copy in the profile can settle a tie within the skill
                continue
            if tied(incoming):
                return f"The skill itself uses the name {name!r} more than once: " + ", ".join(
                    sorted(where(*found) for found in incoming))
            if len(others) == len(now) or not tied(now):  # else the skill being replaced shares it already
                return f"Another skill already uses the name {name!r}: {where(*others[0])}"
    return ""


def _hub_installed(lock: "HubLockFile", folder: Path, root: Path) -> bool:
    """Whether any record of the Skills Hub is for *folder*, whatever its key or the spelling of its path."""
    paths = [entry.get("install_path") for entry in lock.list_installed()]
    return any(isinstance(path, str) and path and (
        path == folder.relative_to(root).as_posix() or _same_folder(root / path, folder)) for path in paths)


def _same_folder(one: Path, other: Path) -> bool:
    try:
        return os.path.samefile(one, other)
    except (OSError, ValueError):
        return False


def _put(target: Target, bundle: "SkillBundle", destination: Path, present: bool) -> tuple[str, str]:
    """Quarantine, scan and move *bundle* into place; returns the path of the copy of what it replaced and
    the scan's note."""
    from hermes_cli.skill_catalog import provenance
    from tools.skill_usage import skill_file_lock
    from tools.skills_hub import append_audit_log
    from tools.skills_hub_install import (
        _check_install_target, _replace_install_dir, discard_quarantine, quarantine_bundle,
    )

    try:
        quarantined = quarantine_bundle(bundle)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc
    try:
        verdict, note = _scan(quarantined)
        backup = target.keep_copy(target.home / "skills" / destination.relative_to(
            (target.home / "skills").resolve())) if present else ""
        try:
            with skill_file_lock(provenance.lock_path()):  # the replacement takes it again, for its own checks
                provenance.refuse(destination)
                _check_install_target(destination)
                with _set_aside(destination, backup) if present else nullcontext():
                    _replace_install_dir(quarantined, destination)
        except ValueError as exc:
            raise _Refused(str(exc)) from exc
    finally:
        discard_quarantine(quarantined)
    append_audit_log("INSTALL", bundle.name, _SOURCE, _TRUST, verdict)
    return backup, note


@contextmanager
def _set_aside(folder: Path, backup: str) -> Iterator[None]:
    """Hold *folder* in a sibling that skill scans skip until the block has put a new one in its place, and
    move it back when the block fails."""
    from agent.skill_utils import DIST_SWAP_DIR

    holder = folder.parent / DIST_SWAP_DIR
    holder.mkdir(exist_ok=True)
    slot = Path(tempfile.mkdtemp(dir=holder))
    try:
        os.rename(folder, slot / folder.name)
        try:
            yield
        except BaseException:
            try:
                if folder.exists():
                    shutil.rmtree(folder)
                os.rename(slot / folder.name, folder)
            except OSError as exc:
                raise RuntimeError(f"The skill could not be replaced, and the earlier one could not be put back: {exc}. "
                                   f"A copy of it is at {backup}") from exc
            raise
        shutil.rmtree(slot, ignore_errors=True)
    finally:
        for emptied in (slot, holder):  # an earlier skill that is still in there stays
            with suppress(OSError):
                emptied.rmdir()


def _scan(folder: Path) -> tuple[str, str]:
    """The scan verdict, and what to tell the user about it. The skill is the user's own, so a ``caution``
    installs with its findings reported; ``dangerous`` is refused, as it is for a forced community install."""
    from tools.skills_guard import scan_skill, should_allow_install

    result = scan_skill(folder, source=_SOURCE, trust_level=_TRUST)
    serious = [f for f in result.findings if f.severity in ("critical", "high")]
    found = "; ".join(dict.fromkeys(f"{f.description} ({f.file})" for f in serious[:3]))
    note = f"Security scan verdict {result.verdict}: {found}" if serious else ""
    if not should_allow_install(result, force=True)[0]:
        raise _Refused(note)
    return result.verdict, note


def _describe(category: Path, root: Path, note: str) -> None:
    from utils import atomic_write_text

    path = category / "DESCRIPTION.md"
    if note and category != root and not path.exists():
        atomic_write_text(path, f"---\ndescription: {json.dumps(note, ensure_ascii=False)}\n---\n")


def _sha256(data: str | bytes) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()
