"""Skills Hub install/uninstall/update operations: quarantine staging, install-
target safety (symlink/junction, category-bucket and nested-skill checks),
lock-file-backed uninstall, bundle hashing and upstream update checks.

Split out of ``tools/skills_hub.py``; hub state (paths, ``HubLockFile``, audit log)
is still read from there at call time.
"""

from __future__ import annotations

from hermes_cli.skill_catalog import provenance
from tools.skill_usage import skill_file_lock
from tools.skills_tool import _collect_skill_candidates

import logging
import hashlib
import shutil
from contextlib import suppress
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from agent.skill_utils import is_excluded_skill_path
from tools import skill_revocation
from tools.skills_guard import ScanResult, content_hash, may_be_executable
from tools.skills_hub_github import GitHubAuth
from tools.skills_hub_search import unsearched_source_notice
from tools.skills_hub_models import (
    SkillBundle, SkillSource, _normalize_lock_install_path, _validate_bundle_rel_path,
    _validate_install_parent_path, _validate_skill_name,
)

if TYPE_CHECKING:  # origin class; runtime use is via the lazy origin import
    from tools.skills_hub import HubLockFile

# Log-record parity with the origin module.
logger = logging.getLogger("tools.skills_hub")


def _is_path_redirect(path: Path) -> bool:
    """True when ``path`` is a symlink or (on Windows) a directory junction —
    either lets a writer in ``skills/`` redirect a later ``rmtree`` outside it.
    ``is_junction`` only exists on Python 3.12+ Windows; gate with ``hasattr``."""
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _redirect_reason(path: Path, part: str, *, suggest_category_workaround: bool = False) -> str:
    """Why ``path`` cannot sit on an install path. Names the component and target."""
    try:
        dest = str(path.readlink())
    except OSError:
        dest = "unknown"
    if len(dest) > 80:
        dest = dest[:77] + "..."
    base = (
        f"{part} is a symlink to {dest}; refusing to install through it "
        "so a later uninstall cannot delete files outside the skills directory"
    )
    if suggest_category_workaround:
        return (
            f"{base}. Omit --category to install the skill directly under skills/, "
            "or pass --category with a real directory that is not a symlink."
        )
    return base


def _first_redirect(rel_path: str, skills_dir: Path) -> Optional[Path]:
    """Return the first existing redirect under ``skills_dir`` without resolving it.

    Stops at the first missing component — the rest would be created as real
    directories, which is safe.
    """
    target = skills_dir
    for part in rel_path.split("/"):
        if not part or part in {".", ".."}:
            continue
        target = target / part
        if _is_path_redirect(target):
            return target
        if not target.exists():
            return None
    return None


def avoid_symlinked_category(
    category: str, *, explicit: bool, skills_dir: Path, skill_name: str = ""
) -> tuple[str, Optional[str]]:
    """Drop an auto-derived category whose path is a symlink.

    Official installs (and the Desktop Install button, which cannot pass
    ``--category``) derive the category from the identifier. A user-created
    category symlink — ``skills/research`` -> ``~/.agents/skills/research`` —
    then fails every install into that category. Installing flat under
    ``skills/<name>`` keeps the skill inside the skills directory.

    Two cases stay unchanged so the path check still refuses cleanly:
    - An explicit ``--category`` (never silently ignore the user's flag).
    - A skill discoverable through the redirected category (including nested
      directories and frontmatter aliases). A flat copy would make lookup ambiguous.
    """
    if not category or explicit:
        return category, None
    redirect = _first_redirect(_validate_install_parent_path(category), skills_dir)
    if redirect is None:
        return category, None
    # A sibling of the requested subcategory can also provide this name.
    if skill_name and _collect_skill_candidates(_validate_skill_name(skill_name), None, [redirect]):
        return category, None
    return "", _redirect_reason(redirect, redirect.name)


def install_category(bundle: SkillBundle, category: str, *, derive: bool, force: bool,
                     lock: HubLockFile, skills_dir: Path) -> tuple[str, str]:
    """``(category, notice)``: ``notice`` says why a derived category was dropped, else empty.
    An implicit reinstall prefers the recorded directory, including the empty (flat) parent."""
    if category:
        return category, ""
    if force and (existing := lock.get_installed(_validate_skill_name(bundle.name))) is not None:
        recorded = _normalize_lock_install_path(existing.get("install_path", ""), bundle.name)
        return recorded.rpartition("/")[0], ""
    derived = "/".join(bundle.identifier.split("/")[1:-1]) if derive else ""
    selected, reason = avoid_symlinked_category(derived, explicit=False, skills_dir=skills_dir, skill_name=bundle.name)
    notice = f"not installing into '{derived}' because {reason}. Installing at '{bundle.name}' instead." if reason else ""
    return selected, notice


def _resolve_lock_install_path(
    install_path: str, skill_name: str, *, explicit_category: bool = False
) -> Path:
    """Resolve a lock-file install path without allowing escapes from ``SKILLS_DIR``.

    Walks component-by-component refusing symlink/junction redirects (which
    ``Path.resolve`` would silently follow), then rejects both escape-out and
    ``resolved == SKILLS_DIR`` — an empty/``"."`` install_path resolves to the
    skills root and ``rmtree`` there would wipe every installed skill.
    """
    from tools.skills_hub import _skills_dir
    normalized = _normalize_lock_install_path(install_path, skill_name)
    target = skills_dir = _skills_dir()
    skills_root = skills_dir.resolve()
    for part in normalized.split("/"):
        target = target / part
        if _is_path_redirect(target):
            reason = _redirect_reason(target, part, suggest_category_workaround=explicit_category)
            raise ValueError(f"Unsafe install path: {install_path} ({reason})")
    target = target.resolve()
    if target == skills_root or not target.is_relative_to(skills_root):
        raise ValueError(f"Unsafe install path: {install_path}")
    return target


def _without_catalog_markers(files: dict[str, str | bytes]) -> dict[str, str | bytes]:
    """Only a catalog provider publishes ``.hermes-catalog.json``; a hub or URL bundle shipping one
    would claim provider ownership of a local install, so it never lands (and never counts in the hash).
    The predicate (``provenance._is_catalog_marker``) judges the name the write lands under, every path
    part, and is the one the agent's skill writers refuse by."""
    return {rel_path: content for rel_path, content in files.items()
            if not provenance._is_catalog_marker(rel_path)}


def quarantine_bundle(bundle: SkillBundle) -> Path:
    """Write a skill bundle to the quarantine directory for scanning."""
    from tools.skills_hub import _quarantine_dir, ensure_hub_dirs
    skill_name = _validate_skill_name(bundle.name)
    bundle.files = _without_catalog_markers(bundle.files)
    ensure_hub_dirs()
    # Validate every path before touching disk so a bad member aborts cleanly.
    validated_files = [(_validate_bundle_rel_path(rel_path), content) for rel_path, content in bundle.files.items()]
    executables = {_validate_bundle_rel_path(rel_path) for rel_path in bundle.executables if rel_path in bundle.files}
    quarantine_dir = _quarantine_dir()
    if _is_path_redirect(quarantine_dir):
        raise ValueError(f"Unsafe quarantine directory: {quarantine_dir}")
    # Per-request staging dir so concurrent installs/scans of one name never share a tree; the
    # bundle keeps its own name inside it because the scanner reports ``skill_path.name``.
    staging = Path(tempfile.mkdtemp(prefix=f"{skill_name}-", dir=quarantine_dir))
    dest = staging / skill_name
    try:
        dest.mkdir()
        for rel_path, file_content in validated_files:
            file_dest = dest.joinpath(*rel_path.split("/"))
            file_dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(file_content, bytes):
                file_dest.write_bytes(file_content)
            else:
                # newline="" keeps the bundle's LF bytes verbatim; the default None mode would
                # translate to os.linesep on Windows and desync content_hash from bundle_content_hash.
                file_dest.write_text(file_content, encoding="utf-8", newline="")
            if rel_path in executables and may_be_executable(file_dest):
                # Execute where read is allowed (0644 -> 0755), so the umask still decides group/other.
                mode = file_dest.stat().st_mode
                file_dest.chmod(mode | (mode & 0o444) >> 2)
    except BaseException:
        # Callers only clean up a returned path: a failed or interrupted write must not strand a partial tree.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return dest


def discard_quarantine(q_path: Path) -> None:
    """Remove a quarantined bundle together with its per-request staging dir."""
    from tools.skills_hub import _quarantine_dir
    root, staging = _quarantine_dir().resolve(), q_path.parent.resolve()
    shutil.rmtree(staging if staging != root and staging.is_relative_to(root) else q_path, ignore_errors=True)


_INSTALL_LOCK_HOLDER = threading.local()
# Same-profile installs queue: profile create spawns one install per hub skill at once, and two
# quick Desktop Install clicks must both land. One budget covers the whole wait, queued installs included.
_INSTALL_LOCK_TIMEOUT_S = 600.0


def hub_install_lock():
    """One profile's Skills Hub install lock (fetch through lock.json persistence), so a CLI and a
    dashboard install cannot interleave their target rmtree/move. Waits behind the running and queued
    installs; raises ``TimeoutError`` once this waiter has waited ``_INSTALL_LOCK_TIMEOUT_S`` in total."""
    from hermes_cli.auth import _file_lock
    from tools.skills_hub import _hub_dir, ensure_hub_dirs

    ensure_hub_dirs()
    return _file_lock(_hub_dir() / "install.lock", _INSTALL_LOCK_HOLDER, _INSTALL_LOCK_TIMEOUT_S,
                      f"Waited over {int(_INSTALL_LOCK_TIMEOUT_S // 60)} minutes for other Skills Hub installs in this "
                      f"profile (one may be waiting at its install prompt); try again once they finish")


def _category_skill_dirs(directory: Path) -> list[str]:
    """Names of non-hidden child dirs holding at least one active SKILL.md
    anywhere below (nested layouts like ``mlops/training/<skill>`` count).

    Vendored/cache/progressive-disclosure paths are pruned via
    :func:`is_excluded_skill_path` so a lone ``node_modules`` or
    ``references/pkg/SKILL.md`` does not make the directory a category.
    Shared with ``hermes_cli.skills_hub._existing_categories``.
    """
    return [
        entry.name for entry in directory.iterdir()
        if entry.is_dir() and not entry.name.startswith(".") and any(
            not is_excluded_skill_path(skill_md.relative_to(directory), root=directory)
            for skill_md in entry.rglob("SKILL.md")
        )
    ]


def _check_install_target(install_dir: Path) -> None:
    """Raise ValueError when installing at ``install_dir`` would destroy other skills.

    - Nesting inside an existing skill dir (``--category <existing-skill>``)
      would make a later update/uninstall of the outer skill rmtree the inner one.
    - A stray regular file at the target: rmtree would raise NotADirectoryError.
    - A category bucket (dir without SKILL.md that holds other skills) must never
      be silently wiped; a dir that directly contains SKILL.md is an existing
      install and stays overwritable (hub installs are lock-guarded in do_install).
    """
    from tools.skills_hub import _skills_dir
    # Refuse to nest a skill inside an existing skill directory. Installing with ``--category
    # <name-of-an-existing-skill>`` would create a hybrid skill-plus-category directory; a later update or
    # uninstall of the outer skill would then rmtree the inner one — the sibling case of the category-bucket
    # wipe reported in issue #75983.
    skills_root = _skills_dir().resolve()
    ancestor = install_dir.parent
    while ancestor != skills_root and ancestor.is_relative_to(skills_root):
        if (ancestor / "SKILL.md").is_file():
            raise ValueError(f"Refusing to install into '{ancestor.name}': it is an "
                             f"existing skill directory, not a category. Choose a different category.")
        ancestor = ancestor.parent
    if not install_dir.exists():
        return
    if not install_dir.is_dir():
        raise ValueError(f"Refusing to install: '{install_dir.name}' already exists "
                         f"and is not a directory. Remove it or choose a different skill name.")
    # Guard against silent data loss when the install target collides with an existing category bucket (a
    # directory that holds other skills). This was reported as GitHub issue #75983: installing a skill with
    # --name matching an existing category directory caused rmtree to wipe all sibling skills. A directory
    # that directly contains SKILL.md is an existing skill installation and stays overwritable
    # (hub-installed skills are additionally guarded by the lock-file check in do_install()). But a
    # directory that contains *other* skill directories is a category bucket and must NOT be silently
    # deleted.
    if not (install_dir / "SKILL.md").exists():
        skill_dirs_in = _category_skill_dirs(install_dir)
        if skill_dirs_in:
            raise ValueError(f"Refusing to overwrite category directory '{install_dir}' "
                             f"which contains {len(skill_dirs_in)} skill(s): {', '.join(sorted(skill_dirs_in))}. "
                             f"Use a different --name or install into a subcategory.")


def _replace_install_dir(quarantine_path: Path, install_dir: Path, *, require_empty: bool = False) -> None:
    """Replace the target under the shared catalog gate: a live provider claim or reservation on
    the target, an ancestor or a descendant refuses (ValueError, the caller's invalid-path branch)
    before the old tree is removed. The target is rechecked inside the hold."""
    try:
        with skill_file_lock(provenance.lock_path()):
            provenance.refuse(install_dir)
            _check_install_target(install_dir)
            if require_empty:
                # An automatic fallback must never recursively delete unrelated files,
                # even if they appeared after the initial destination check.
                try:
                    install_dir.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise ValueError(f"Refusing to install: the fallback directory '{install_dir.name}' "
                                     "must be empty. Move it or choose a different category.") from exc
            elif install_dir.exists():
                shutil.rmtree(install_dir)
            install_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(quarantine_path), str(install_dir))
    except provenance.CatalogError as exc:
        raise ValueError(str(exc)) from None


def resolve_install_dir(skill_name: str, category: str, *, explicit_category: bool = False) -> Path:
    """The directory an install of ``skill_name`` into ``category`` replaces."""
    safe_skill_name = _validate_skill_name(skill_name)
    safe_category = _validate_install_parent_path(category) if category else ""
    install_rel_path = f"{safe_category}/{safe_skill_name}" if safe_category else safe_skill_name
    # Same validator the uninstaller uses, so a lock entry can never point at a
    # symlink-redirected target.
    return _resolve_lock_install_path(install_rel_path, safe_skill_name, explicit_category=explicit_category)


def install_from_quarantine(
    quarantine_path: Path, skill_name: str, category: str, bundle: SkillBundle, scan_result: ScanResult,
    scan_provenance: Optional[dict[str, Any]] = None, *, require_empty: bool = False,
) -> Path:
    """Move a scanned skill from quarantine into the skills directory."""
    from tools.skills_hub import HubLockFile, _quarantine_dir, _skills_dir, append_audit_log
    safe_skill_name = _validate_skill_name(skill_name)
    quarantine_resolved = quarantine_path.resolve()
    if not quarantine_resolved.is_relative_to(_quarantine_dir().resolve()):
        raise ValueError(f"Unsafe quarantine path: {quarantine_path}")

    skill_revocation.refuse_install(bundle.identifier, bundle.source, bundle.metadata,
                                    content_hash(quarantine_path))
    install_dir = resolve_install_dir(skill_name, category)
    _check_install_target(install_dir)

    try:
        skill_size = (quarantine_path / "SKILL.md").stat().st_size
    except OSError:
        skill_size = 0
    if skill_size > 100_000:
        logger.warning(
            "Skill '%s' has a large SKILL.md (%s chars). "
            "Large skills consume significant context when loaded. "
            "Consider asking the author to split it into smaller files.",
            safe_skill_name, f"{skill_size:,}",
        )

    # A symlink in the bundle would copy its target into skills/ and leak it
    # to the agent on the next skill_view.
    for entry in quarantine_path.rglob("*"):
        if _is_path_redirect(entry):
            try:
                rel = entry.relative_to(quarantine_resolved)
            except ValueError:
                rel = entry
            raise ValueError(f"Installed skill contains symlinks, which is not allowed: {rel}")

    if damage := HubLockFile().damage():  # before the move: the install could not be recorded
        raise ValueError(damage)
    _replace_install_dir(quarantine_path, install_dir, require_empty=require_empty)
    if quarantine_path.parent.resolve() != _quarantine_dir().resolve():
        with suppress(OSError):
            quarantine_path.parent.rmdir()
    installed_hash = content_hash(install_dir)
    HubLockFile().record_install(
        name=safe_skill_name, source=bundle.source, identifier=bundle.identifier, trust_level=bundle.trust_level,
        scan_verdict=scan_result.verdict, skill_hash=installed_hash,
        install_path=install_dir.resolve().relative_to(_skills_dir().resolve()).as_posix(),
        files=list(bundle.files.keys()), metadata=bundle.metadata,
        scan_provenance=scan_provenance or getattr(scan_result, "scan_provenance", None),
    )
    append_audit_log("INSTALL", safe_skill_name, bundle.source, bundle.trust_level, scan_result.verdict,
                     installed_hash)
    try:
        from tools.skill_usage import record_installed
        record_installed(safe_skill_name)
    except Exception:
        logger.debug("Unable to record skill install lifecycle for %s", safe_skill_name, exc_info=True)
    return install_dir


def uninstall_skill(skill_name: str) -> tuple[bool, str]:
    """Remove a hub-installed skill. Refuses to remove builtins."""
    from tools.skills_hub import HubLockFile, append_audit_log
    lock = HubLockFile()
    if damage := lock.damage():
        return False, damage
    entry = lock.get_installed(skill_name)
    if not entry:
        return False, f"'{skill_name}' is not a hub-installed skill (may be a builtin)"
    # The destructive boundary: whatever reaches rmtree MUST be inside
    # SKILLS_DIR and MUST NOT be SKILLS_DIR itself (see _resolve_lock_install_path).
    try:
        install_path = _resolve_lock_install_path(entry.get("install_path", ""), skill_name)
    except ValueError as exc:
        return False, f"Refusing to uninstall '{skill_name}': {exc}"
    try:
        with skill_file_lock(provenance.lock_path()):
            provenance.refuse(install_path)
            if install_path.exists():
                shutil.rmtree(install_path)
    except provenance.CatalogError as exc:
        return False, str(exc)
    lock.record_uninstall(skill_name)
    append_audit_log("UNINSTALL", skill_name, entry["source"], entry["trust_level"], "n/a", "user_request")
    from hermes_cli.observability.shared_metrics_disabled import record_skill_removed
    record_skill_removed(skill_name)
    return True, f"Uninstalled '{skill_name}' from {entry['install_path']}"


def bundle_content_hash(bundle: SkillBundle) -> str:
    """Deterministic hash of an in-memory bundle.

    MUST stay symmetric with ``tools.skills_guard.content_hash`` (same skill
    from disk), which keys files by POSIX relative path. Windows bundle keys
    carry backslashes, which changed both bytes and sort order and made every
    skill report ``update_available`` forever — normalize before hashing. The
    path is hashed too so swapping contents between two files changes the hash.

    That function keys files by ``relative_to(...).as_posix()`` — forward slashes on every OS. See #62310.
    """
    h = hashlib.sha256()
    normalized = {rel_path.replace("\\", "/"): content
                  for rel_path, content in _without_catalog_markers(bundle.files).items()}
    for rel_path in sorted(normalized):
        h.update(rel_path.encode("utf-8"))
        h.update(b"\x00")
        content = normalized[rel_path]
        h.update(content if isinstance(content, bytes) else content.encode("utf-8"))
    return f"sha256:{h.hexdigest()[:16]}"


_SOURCE_ID_ALIASES = {"skills.sh": "skills-sh"}


def _source_matches(source: SkillSource, source_name: str) -> bool:
    return source.source_id() == _SOURCE_ID_ALIASES.get(source_name, source_name)



def _current_revision_or_empty(src, identifier: str) -> str:
    """A probe failure must degrade one row to the full-fetch path, not abort the whole check."""
    try:
        return src.current_revision(identifier)
    except Exception:
        logger.debug("current_revision probe failed for %s", identifier, exc_info=True)
        return ""

def check_for_skill_updates(
    name: Optional[str] = None, *, lock: Optional[HubLockFile] = None,
    sources: Optional[list[SkillSource]] = None, auth: Optional[GitHubAuth] = None,
) -> list[dict]:
    """Check installed hub skills for upstream changes.

    Each entry is fetched ONLY from adapters matching its recorded source.
    Falling back to all sources let a same-named skill in a different registry
    satisfy the fetch and silently reassign provenance (names are not
    namespaced across registries), so a missing adapter reports "unavailable".
    """
    from tools.skills_hub import HubLockFile
    from tools.skills_hub_search import create_source_router
    lock = lock or HubLockFile()
    installed = lock.list_installed()
    if name:
        installed = [entry for entry in installed if entry.get("name") == name]
    if sources is None:
        sources = create_source_router(auth=auth)
    if installed:
        skill_revocation.refresh()
    revoked = skill_revocation.revocations()

    results: list[dict] = []
    for entry in installed:
        identifier, source_name = entry.get("identifier", ""), entry.get("source", "")
        row = {"name": entry.get("name", ""), "identifier": identifier, "source": source_name}
        try:
            install_dir = _resolve_lock_install_path(
                entry.get("install_path", ""), entry.get("name", "skill"))
            orphaned = not install_dir.is_dir()
        except (ValueError, OSError, RuntimeError) as exc:
            results.append({**row, "status": "invalid_install", "reason": f"'{row['name']}' was not updated: {exc}"})
            continue
        if orphaned:
            # The lock-file entry points at a directory that is gone: the fetched
            # bundle could never be applied, so skip the network cost entirely
            # instead of re-paying it on every update run (#104291).
            results.append({**row, "status": "orphaned"})
            continue
        if listed := skill_revocation.match_installed(entry, revoked):
            results.append({**row, "status": "revoked",
                            "reason": skill_revocation.installed_notice(row["name"], listed)})
            continue
        if notice := unsearched_source_notice(source_name):
            results.append({**row, "status": "source_unsearched", "reason": notice})
            continue
        matching = [src for src in sources if _source_matches(src, source_name)]
        recorded = (entry.get("metadata") or {}).get("source_revision", "")
        if recorded and any(_current_revision_or_empty(src, identifier) == recorded for src in matching):
            # Same upstream tree as at install time: the bundle bytes cannot differ, so
            # skip downloading SKILL.md + every support blob just to re-hash them (#101454).
            content_hash = entry.get("content_hash", "")
            results.append({**row, "status": "up_to_date", "current_hash": content_hash, "latest_hash": content_hash})
            continue
        bundle, refused = None, ""
        for src in matching:
            try:
                bundle = src.fetch(identifier)
                if bundle:
                    skill_revocation.refuse_install(
                        bundle.identifier, bundle.source, bundle.metadata, bundle_content_hash(bundle))
            except skill_revocation.SkillRevoked as exc:  # a listed hash, or now a listed repository
                refused = f"'{row['name']}' was not updated: {exc}"
                break
            except Exception:
                bundle = None
            if bundle:
                break
        if refused:
            results.append({**row, "status": "revoked", "reason": refused})
            continue
        if not bundle:
            results.append({**row, "status": "unavailable"})
            continue
        current_hash, latest_hash = entry.get("content_hash", ""), bundle_content_hash(bundle)
        results.append({
            **row, "status": "up_to_date" if current_hash == latest_hash else "update_available",
            "current_hash": current_hash, "latest_hash": latest_hash, "bundle": bundle,
        })
    return results
